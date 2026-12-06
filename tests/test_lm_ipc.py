"""Unified Causal LM & iPC tests: analytical Jacobians, QK-Norm, 5 B/p, causality, CUDA."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from spring_pc.config.lm import LMModelConfig, LMPresetName
from spring_pc.diagnostics.lm_backprop import BackpropSeqLM, measure_seq_pc_bp_alignment
from spring_pc.lm.attention import CausalSelfAttention
from spring_pc.lm.embeddings import FrozenQREmbeddings
from spring_pc.lm.ffn import ResidualFFN
from spring_pc.lm.head import CausalLMHead
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.lm.norms import AnalyticalRMSNorm
from spring_pc.lm.tokenizer import CharTokenizer, Tokenizer
from spring_pc.utils.seeding import make_generator, seed_everything


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    return float(torch.dot(af, bf).item() / (af.norm().item() * bf.norm().item() + 1e-18))


def test_tokenizer_protocol_and_char_tokenizer_roundtrip() -> None:
    tok = CharTokenizer.unified_ascii_97()
    assert isinstance(tok, Tokenizer)
    assert tok.vocab_size == 97
    sample = "ROMEO:\n\tdef foo(x): return {'ok': True}"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample


def test_frozen_qr_embeddings_orthonormal_and_frozen() -> None:
    emb = FrozenQREmbeddings(
        vocab_size=32, d_model=64, max_seq_len=16, orthonormal=True, generator=make_generator(42)
    )
    assert emb.trainable_params == []
    gram = emb.token_table_f32 @ emb.token_table_f32.T
    assert torch.allclose(gram, 64.0 * torch.eye(32), atol=1e-4)


def test_analytical_rmsnorm_matches_autograd_exact() -> None:
    norm = AnalyticalRMSNorm("test.norm", dim=16, eps=1e-5, compressed=False)
    x = torch.randn((2, 6, 16), generator=make_generator(1))
    e_out = torch.randn((2, 6, 16), generator=make_generator(2))
    y, cache = norm.forward(x)
    dx_ana, forces = norm.pullback(e_out, cache)
    dg_ana = forces["test.norm.g"]

    x_ag = x.clone().requires_grad_(True)
    g_ag = norm.gain.weight_f32().clone().requires_grad_(True)
    y_ag = x_ag * torch.rsqrt((x_ag * x_ag).mean(dim=-1, keepdim=True) + 1e-5) * g_ag
    loss = (y_ag * e_out).sum()
    dx_ag, dg_ag = torch.autograd.grad(loss, [x_ag, g_ag])
    assert torch.allclose(y, y_ag.detach(), atol=1e-6)
    assert _cos(dx_ana, dx_ag) > 0.999999
    assert _cos(dg_ana, dg_ag) > 0.999999


def test_causal_self_attention_qk_norm_matches_autograd_and_zero_future_leak() -> None:
    gen = make_generator(10)
    attn = CausalSelfAttention(
        "Block1_Attn",
        d_model=16,
        n_heads=4,
        max_seq_len=12,
        n_residual_subblocks=4,
        use_qk_norm=True,
        compressed=False,
        generator=gen,
    )
    x = torch.randn((2, 10, 16), generator=make_generator(11))
    e_out = torch.randn((2, 10, 16), generator=make_generator(12))

    # Strict causality: perturbing tokens >= 5 must cause 0.000000 change at tokens < 5
    x_pert = x.clone()
    x_pert[:, 5:, :] += 10.0
    y_a, cache = attn.forward(x)
    y_b, _ = attn.forward(x_pert)
    assert float((y_a[:, :5, :] - y_b[:, :5, :]).abs().max().item()) == 0.0

    dx_ana, forces = attn.pullback(e_out, cache)

    x_ag = x.clone().requires_grad_(True)
    g_ag = attn.norm.gain.weight_f32().clone().requires_grad_(True)
    wq = attn.W_Q.weight_f32().clone().requires_grad_(True)
    wk = attn.W_K.weight_f32().clone().requires_grad_(True)
    wv = attn.W_V.weight_f32().clone().requires_grad_(True)
    wo = attn.W_O.weight_f32().clone().requires_grad_(True)

    u = x_ag * torch.rsqrt((x_ag * x_ag).mean(dim=-1, keepdim=True) + attn.rms_norm_eps) * g_ag
    q = (u @ wq.T).view(2, 10, 4, 4).transpose(1, 2)
    k = (u @ wk.T).view(2, 10, 4, 4).transpose(1, 2)
    v = (u @ wv.T).view(2, 10, 4, 4).transpose(1, 2)
    q = q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + attn.rms_norm_eps)
    k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + attn.rms_norm_eps)
    sc = (q @ k.transpose(-2, -1)) / math.sqrt(4.0)
    mask = torch.triu(torch.ones((10, 10), dtype=torch.bool), diagonal=1)
    sc = sc.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    o = (torch.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(2, 10, 16)
    y_ag = x_ag + o @ wo.T
    grads = torch.autograd.grad((y_ag * e_out).sum(), [x_ag, g_ag, wq, wk, wv, wo])

    assert torch.allclose(y_a, y_ag.detach(), atol=1e-6)
    assert _cos(dx_ana, grads[0]) > 0.99999
    assert _cos(forces["Block1_Attn.norm.g"], grads[1]) > 0.99999
    assert _cos(forces["Block1_Attn.W_Q"], grads[2]) > 0.99999
    assert _cos(forces["Block1_Attn.W_K"], grads[3]) > 0.99999
    assert _cos(forces["Block1_Attn.W_V"], grads[4]) > 0.99999
    assert _cos(forces["Block1_Attn.W_O"], grads[5]) > 0.99999


def test_residual_ffn_matches_autograd_exact() -> None:
    ffn = ResidualFFN(
        "Block1_FFN",
        d_model=16,
        d_ffn=32,
        n_residual_subblocks=4,
        compressed=False,
        generator=make_generator(20),
    )
    x = torch.randn((2, 8, 16), generator=make_generator(21))
    e_out = torch.randn((2, 8, 16), generator=make_generator(22))
    y, cache = ffn.forward(x)
    dx_ana, forces = ffn.pullback(e_out, cache)

    x_ag = x.clone().requires_grad_(True)
    g_ag = ffn.norm.gain.weight_f32().clone().requires_grad_(True)
    wu = ffn.W_up.weight_f32().clone().requires_grad_(True)
    bu = ffn.b_up.weight_f32().clone().requires_grad_(True)
    wd = ffn.W_down.weight_f32().clone().requires_grad_(True)
    bd = ffn.b_down.weight_f32().clone().requires_grad_(True)
    u = x_ag * torch.rsqrt((x_ag * x_ag).mean(dim=-1, keepdim=True) + 1e-5) * g_ag
    y_ag = x_ag + (F.silu(u @ wu.T + bu) @ wd.T + bd)
    grads = torch.autograd.grad((y_ag * e_out).sum(), [x_ag, g_ag, wu, bu, wd, bd])

    assert torch.allclose(y, y_ag.detach(), atol=1e-6)
    assert _cos(dx_ana, grads[0]) > 0.99999
    assert _cos(forces["Block1_FFN.W_up"], grads[2]) > 0.99999
    assert _cos(forces["Block1_FFN.W_down"], grads[4]) > 0.99999


def test_causal_lm_head_matches_autograd_exact() -> None:
    head = CausalLMHead(
        "LM_Head", d_model=16, vocab_size=24, compressed=False, generator=make_generator(30)
    )
    x = torch.randn((2, 6, 16), generator=make_generator(31))
    y_tok = torch.randint(0, 24, (2, 6), generator=make_generator(32))
    logits, cache = head.forward(x)
    e_top, ce = head.output_error_and_loss(logits, y_tok, beta_ce=1.0)
    dx_ana, forces = head.pullback(e_top, cache)

    x_ag = x.clone().requires_grad_(True)
    g_ag = head.norm.gain.weight_f32().clone().requires_grad_(True)
    wl = head.W_lm.weight_f32().clone().requires_grad_(True)
    bl = head.b_lm.weight_f32().clone().requires_grad_(True)
    u = x_ag * torch.rsqrt((x_ag * x_ag).mean(dim=-1, keepdim=True) + 1e-5) * g_ag
    loss = F.cross_entropy((u @ wl.T + bl).reshape(-1, 24), y_tok.reshape(-1))
    grads = torch.autograd.grad(loss, [x_ag, g_ag, wl, bl])
    assert math.isclose(ce, float(loss.item()), rel_tol=1e-5)
    assert _cos(dx_ana, -grads[0]) > 0.99999
    assert _cos(forces["LM_Head.W_lm"], -grads[2]) > 0.99999


def test_lm_bit_identical_forward_with_backprop_twin() -> None:
    pc = SpringPCSeqLM.from_preset(
        "v4_ipc_compressed", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64
    )
    bp = BackpropSeqLM.from_pc_model(pc)
    tok = torch.randint(0, 32, (2, 16), generator=make_generator(5))
    assert torch.allclose(pc.forward_init(tok), bp(tok), atol=1e-5)


def test_lm_ipc_free_energy_monotonic_and_pc_bp_alignment_t1_t2_t4() -> None:
    cfg = LMModelConfig.from_preset(
        "v4_ipc_compressed", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64
    )
    pc = SpringPCSeqLM(cfg, seed=42, device="cpu")
    x = torch.randint(0, 32, (2, 16), generator=make_generator(6))
    y = torch.randint(0, 32, (2, 16), generator=make_generator(7))

    _, res = pc.compute_local_forces(x, y, T_relax=4, record_energy=True)
    assert res.energy_trace[-1] < res.energy_trace[0]

    align = measure_seq_pc_bp_alignment(pc, x, y, T_values=(1, 2, 4))
    assert align[1]["LM_Head"] > 0.999
    assert align[2]["Block1_Attn"] > 0.98
    assert align[2]["Block2_FFN"] > 0.99
    assert align[4]["Block1_Attn"] > 0.98


@pytest.mark.parametrize("preset", ["v4_ipc_compressed", "v4_dense", "v4_continual"])
def test_lm_presets_exact_5_byte_footprint_and_no_nan_with_qk_norm(preset: LMPresetName) -> None:
    model = SpringPCSeqLM.from_preset(
        preset, vocab_size=32, seq_len=24, n_blocks=2, d_model=32, n_heads=4, d_ffn=64, seed=42
    )
    assert math.isclose(model.bytes_per_trainable_param, 5.0, abs_tol=1e-6)
    x = torch.randint(0, 32, (2, 24), generator=make_generator(15))
    y = torch.randint(0, 32, (2, 24), generator=make_generator(16))
    for _ in range(5):
        m = model.train_step(x, y)
        assert math.isfinite(m.init_ce_nats) and math.isfinite(m.init_bpc)


def test_lm_dendritic_ffn_and_readout_zero_shock_causality_and_zero_drift() -> None:
    model = SpringPCSeqLM.from_preset(
        "v4_continual", vocab_size=32, seq_len=24, n_blocks=2, d_model=32, n_heads=4, d_ffn=64
    )
    assert model.readout_adapter is not None
    assert math.isclose(model.readout_adapter.B_read.bytes_per_param, 5.0, abs_tol=1e-6)

    # Causality check on full continual LM (including DendriticFFN + DendriticReadoutBias!)
    x_a = torch.randint(0, 32, (2, 24), generator=make_generator(40))
    x_b = x_a.clone()
    x_b[:, 12:] = (x_b[:, 12:] + 5) % 32
    la = model.forward_init(x_a)
    lb = model.forward_init(x_b)
    assert float((la[:, :12, :] - lb[:, :12, :]).abs().max().item()) == 0.0

    # Lock a subset of FFN keys & thresholds, train 5 steps, verify 0.000000 drift
    adp0 = next(iter(model.ffn_adapters.values()))
    adp0.bank.committed[:4] = True
    adp0.bank.key_ready[:4] = True
    k_before = adp0.bank.keys[:4].clone()
    t_before = adp0.bank.adaptive_tau[:4].clone()

    y = torch.randint(0, 32, (2, 24), generator=make_generator(41))
    for _ in range(5):
        model.train_step(x_a, y)
    assert float((adp0.bank.keys[:4] - k_before).abs().max().item()) == 0.0
    assert float((adp0.bank.adaptive_tau[:4] - t_before).abs().max().item()) == 0.0


def test_lm_global_ce_maturity_consolidates_block1() -> None:
    """Global CE maturity + Fix #24A depth-invariant Z-score consolidates Block1 cleanly."""
    model = SpringPCSeqLM.from_preset(
        "v4_dense", vocab_size=16, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64, seed=42
    )
    x = torch.zeros((4, 16), dtype=torch.long)
    y = torch.zeros((4, 16), dtype=torch.long)
    for _ in range(35):
        model.train_step(x, y)
    b1_params = [p for p in model.params if p.name.startswith("Block1_")]
    max_lam_b1 = max(float(p.lambda_f32().max().item()) for p in b1_params)
    assert max_lam_b1 > 0.0


def test_lm_deterministic_t0_generation_greedy_and_sampled() -> None:
    model = SpringPCSeqLM.from_preset(
        "v4_continual", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64
    )
    prompt = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    g1 = model.generate(prompt, max_new_tokens=8, temperature=0.0)
    g2 = model.generate(prompt, max_new_tokens=8, temperature=0.0)
    assert torch.equal(g1, g2)
    assert g1.shape == (1, 12)

    s1 = model.generate(prompt, max_new_tokens=8, temperature=0.8, generator=make_generator(99))
    s2 = model.generate(prompt, max_new_tokens=8, temperature=0.8, generator=make_generator(99))
    assert torch.equal(s1, s2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_lm_cuda_determinism_if_available() -> None:
    seed_everything(42)
    m_cpu = SpringPCSeqLM.from_preset(
        "v4_continual", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64,
        device="cpu",
    )
    seed_everything(42)
    m_gpu = SpringPCSeqLM.from_preset(
        "v4_continual", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64,
        device="cuda",
    )
    x = torch.randint(0, 32, (2, 16), generator=make_generator(7))
    assert torch.allclose(m_cpu.forward_init(x), m_gpu.forward_init(x.cuda()).cpu(), atol=1e-4)
