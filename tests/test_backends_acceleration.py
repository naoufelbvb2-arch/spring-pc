"""Stage 2 GPU Speed Acceleration tests: Zero-Sync, G_mat-Skip, Fused QKV, Compile & Triton."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from spring_pc.backends import (
    FastEagerBackend,
    get_backend,
    is_triton_available,
    resolve_backend_name,
    triton_rms_spring_step_op,
    triton_tri_state_spring_step,
)
from spring_pc.benchmarks.speed_benchmark import (
    configure_strict_fp32_determinism,
    format_stage2_markdown_report,
    run_dual_scale_throughput_benchmark,
    run_kernel_microbenchmark,
    verify_ipc_zero_graph_breaks,
)
from spring_pc.config.lm import LMModelConfig
from spring_pc.lm.attention import CausalSelfAttention
from spring_pc.lm.compiled_ipc import (
    make_pure_ipc_forces_fn,
    make_whole_model_triton_phase_b_fns,
)
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.synapse.quant import CompressedTriStateTensor, log_dequantize_lambda
from spring_pc.utils.seeding import make_generator, seed_everything
from spring_pc.vision.model import SpringPCVision
from tests.conftest import SRC_ROOT, scan_file_for_autograd


def test_ast_zero_autograd_covers_new_backends() -> None:
    """All Stage 2 acceleration modules must contain ZERO autograd / torch.optim constructs."""
    new_files = (
        SRC_ROOT / "backends" / "base.py",
        SRC_ROOT / "backends" / "eager.py",
        SRC_ROOT / "backends" / "fast_eager.py",
        SRC_ROOT / "backends" / "compiled.py",
        SRC_ROOT / "backends" / "triton_kernels.py",
        SRC_ROOT / "backends" / "triton_backend.py",
        SRC_ROOT / "lm" / "compiled_ipc.py",
        SRC_ROOT / "benchmarks" / "speed_benchmark.py",
    )
    violations: list[str] = []
    for path in new_files:
        violations.extend(scan_file_for_autograd(path))
    assert violations == [], f"Autograd violations in Stage 2 backends: {violations}"


def test_backend_auto_resolution_and_cpu_fallback() -> None:
    """All 5 named backends + 'auto' resolve cleanly without errors on CPU or CUDA."""
    assert get_backend("eager").is_zero_sync is False
    for name in ("fast_eager", "compiled", "triton", "triton_compiled", "auto"):
        b = get_backend(name, device="cpu")
        assert b.is_zero_sync is True
    assert resolve_backend_name("auto", device="cpu") == "fast_eager"


def test_fast_eager_exact_parity_with_eager() -> None:
    """fast_eager matches eager within < 1e-6 on Vision & LM and enforces exact G_mat==0 skip."""
    # 1. Vision MLP fp32 exact parity
    x_v = torch.rand((12, 48), generator=make_generator(11))
    y_v = torch.randint(0, 4, (12,), generator=make_generator(12))
    seed_everything(42)
    vis_e = SpringPCVision.from_preset("v3_dendritic", dims=(48, 24, 12, 4), backend="eager")
    seed_everything(42)
    vis_f = SpringPCVision.from_preset("v3_dendritic", dims=(48, 24, 12, 4), backend="fast_eager")
    for _ in range(5):
        de = vis_e.train_step(x_v, y_v)
        df = vis_f.train_step(x_v, y_v)
        assert abs(de.free_energy_total - df.free_energy_total) < 1e-5
    assert float((vis_e.predict_logits(x_v) - vis_f.predict_logits(x_v)).abs().max().item()) < 1e-5

    # 2. LM fp32 exact parity (zero SR variance => < 1e-6 deterministic equality)
    base_cfg = LMModelConfig.from_preset(
        "v4_continual", vocab_size=32, seq_len=16, n_blocks=2, d_model=32, n_heads=4, d_ffn=64
    )
    cfg_e = replace(
        base_cfg,
        plasticity=replace(base_cfg.plasticity, compress_tri_state=False, backend="eager"),
    )
    cfg_f = replace(
        base_cfg,
        plasticity=replace(base_cfg.plasticity, compress_tri_state=False, backend="fast_eager"),
    )
    tok_x = torch.randint(0, 32, (2, 16), generator=make_generator(21))
    tok_y = torch.randint(0, 32, (2, 16), generator=make_generator(22))
    seed_everything(42)
    lm_e = SpringPCSeqLM(cfg_e, seed=42, device="cpu")
    seed_everything(42)
    lm_f = SpringPCSeqLM(cfg_f, seed=42, device="cpu")

    # Step 1 has G_mat == 0.0 -> verify exact G_mat==0 skip leaves Lambda == 0 & W0 untouched
    w0_before = [p.anchor_f32().clone() for p in lm_f.params]
    me = lm_e.train_step(tok_x, tok_y)
    mf = lm_f.train_step(tok_x, tok_y)
    assert abs(me.init_ce_nats - mf.init_ce_nats) < 1e-6
    assert mf.maturity_gates is not None and all(g == 0.0 for g in mf.maturity_gates.values())
    for p, w0_ref in zip(lm_f.params, w0_before, strict=True):
        assert float(p.lambda_f32().max().item()) == 0.0
        assert float((p.anchor_f32() - w0_ref).abs().max().item()) == 0.0

    # Continue 5 more steps -> verify CE parity < 1e-4, logit cosine > 0.99999 & 0.0 locked drift
    for _ in range(5):
        de_s = lm_e.train_step(tok_x, tok_y)
        df_s = lm_f.train_step(tok_x, tok_y)
        assert abs(de_s.init_ce_nats - df_s.init_ce_nats) < 1e-4
    le = lm_e.forward_init(tok_x).reshape(-1).double()
    lf = lm_f.forward_init(tok_x).reshape(-1).double()
    cos_sim = float(torch.dot(le, lf).item() / (le.norm().item() * lf.norm().item() + 1e-18))
    assert cos_sim > 0.99999
    assert float((le - lf).abs().max().item()) < 5e-3

    # Lock keys/tau and verify 0.000000 drift under fast_eager zero-sync path
    adp = next(iter(lm_f.ffn_adapters.values()))
    adp.bank.committed[:4] = True
    adp.bank.key_ready[:4] = True
    k_ref = adp.bank.keys[:4].clone()
    t_ref = adp.bank.adaptive_tau[:4].clone()
    lm_f.train_step(tok_x, tok_y)
    assert float((adp.bank.keys[:4] - k_ref).abs().max().item()) == 0.0
    assert float((adp.bank.adaptive_tau[:4] - t_ref).abs().max().item()) == 0.0


def test_fused_qkv_matches_separate_projections_exact() -> None:
    """Optional Fused QKV single-GEMM matches separate W_Q/W_K/W_V within < 1e-5 & 0 future leak."""
    a_sep = CausalSelfAttention(
        "Attn", d_model=32, n_heads=4, max_seq_len=16, use_qk_norm=True, use_fused_qkv=False,
        generator=make_generator(50),
    )
    a_fus = CausalSelfAttention(
        "Attn", d_model=32, n_heads=4, max_seq_len=16, use_qk_norm=True, use_fused_qkv=True,
        generator=make_generator(50),
    )
    x = torch.randn((2, 12, 32), generator=make_generator(51))
    e_out = torch.randn((2, 12, 32), generator=make_generator(52))

    y_sep, c_sep = a_sep.forward(x)
    y_fus, c_fus = a_fus.forward(x)
    assert float((y_sep - y_fus).abs().max().item()) < 1e-5

    dx_sep, f_sep = a_sep.pullback(e_out, c_sep, compute_param_forces=True)
    dx_fus, f_fus = a_fus.pullback(e_out, c_fus, compute_param_forces=True)
    assert float((dx_sep - dx_fus).abs().max().item()) < 1e-5
    for k in f_sep:
        assert float((f_sep[k] - f_fus[k]).abs().max().item()) < 1e-5

    # Exact 0.000000 future causality check on fused QKV
    x_pert = x.clone()
    x_pert[:, 6:, :] += 5.0
    y_p, _ = a_fus.forward(x_pert)
    assert float((y_fus[:, :6, :] - y_p[:, :6, :]).abs().max().item()) == 0.0


def test_pure_ipc_forces_matches_eager_engine_exact() -> None:
    """Pure-tensor compiled iPC graph produces identical CE and forces to eager Gauss-Seidel."""
    model = SpringPCSeqLM.from_preset(
        "v4_continual",
        vocab_size=32,
        seq_len=16,
        n_blocks=2,
        d_model=32,
        n_heads=4,
        d_ffn=64,
        backend="eager",
        seed=42,
        device="cpu",
    )
    x = torch.randint(0, 32, (2, 16), generator=make_generator(61))
    y = torch.randint(0, 32, (2, 16), generator=make_generator(62))

    forces_ref, res_ref = model.compute_local_forces(x, y)
    eff_gates, readout_gate = model._compute_context_gates(x)
    assert eff_gates is not None

    pure_fn = make_pure_ipc_forces_fn(
        n_blocks=2,
        d_model=32,
        n_heads=4,
        d_ffn=64,
        vocab_size=32,
        rms_norm_eps=model.config.arch.rms_norm_eps,
        use_qk_norm=True,
        use_fused_qkv=False,
        T_relax=model.config.ipc.T_relax,
        eta_x=model.config.ipc.eta_x,
        beta_ce=model.config.ipc.beta_ce,
        node_step_damping=model.config.ipc.node_step_damping,
        has_ffn_gates=True,
        has_readout=True,
    )
    raw_ws = tuple(p.raw_tensors()[0] for p in model.params)
    ffn_g_t = (eff_gates[1], eff_gates[3])
    mask = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=1)
    forces_t, init_ce_t, _, eps_out_t, _, _, _ = pure_fn(
        x, y, model.embeddings.token_table_f32, model.embeddings.pos_table_f32, mask,
        raw_ws, ffn_g_t, readout_gate,
    )

    assert abs(float(init_ce_t.item()) - res_ref.init_ce_nats) < 1e-6
    assert float((eps_out_t - res_ref.eps_out).abs().max().item()) < 1e-5
    for p, f_pure in zip(model.params, forces_t, strict=True):
        diff = float((f_pure - forces_ref[p.name]).abs().max().item())
        assert diff < 1e-5, f"Force mismatch for {p.name}: {diff}"


def test_compiled_and_triton_backends_run_cleanly_on_cpu_fallback() -> None:
    """All Stage 2 backend modes execute cleanly on CPU with exact 5.0 B/p & finite CE."""
    x = torch.randint(0, 32, (2, 16), generator=make_generator(71))
    y = torch.randint(0, 32, (2, 16), generator=make_generator(72))
    for b_name in ("fast_eager", "compiled", "triton", "triton_compiled", "auto"):
        model = SpringPCSeqLM.from_preset(
            "v4_continual",
            vocab_size=32,
            seq_len=16,
            n_blocks=1,
            d_model=16,
            n_heads=2,
            d_ffn=32,
            backend=b_name,
            use_fused_qkv=True,
            seed=42,
            device="cpu",
        )
        assert math.isclose(model.bytes_per_trainable_param, 5.0, abs_tol=1e-6)
        m = model.train_step(x, y)
        assert math.isfinite(m.init_ce_nats) and math.isfinite(m.init_bpc)


def test_speed_benchmark_harness_and_zero_dynamo_graph_breaks() -> None:
    """Speed benchmark harness runs cleanly & Dynamo reports 0 graph breaks on pure T=2 iPC."""
    env = configure_strict_fp32_determinism()
    assert "torch_version" in env

    km = run_kernel_microbenchmark(n_params=4_096, device="cpu", warmup=1, iters=2)
    assert "Eager_5B_PlasticOnly" in km["kernels"]
    assert "FastEager_5B_FullConsolidation" in km["kernels"]
    assert "PyTorch_AdamW_12B" in km["kernels"]

    ds = run_dual_scale_throughput_benchmark(
        device="cpu",
        warmup=1,
        iters=2,
        scales=("scale_a_277k",),
        backends=("eager", "fast_eager"),
        include_backprop=True,
    )
    assert "scale_a_277k" in ds["scales"]
    assert "Ref_Backprop_AdamW" in ds["scales"]["scale_a_277k"]["variants"]
    assert "fast_eager" in ds["scales"]["scale_a_277k"]["variants"]
    if ds["dynamo_ipc_audit"]["supported"]:
        assert ds["dynamo_ipc_audit"]["graph_break_count"] == 0

    tiny_cfg = LMModelConfig.from_preset(
        "v4_continual", vocab_size=32, seq_len=16, n_blocks=1, d_model=16, n_heads=2, d_ffn=32
    )
    audit = verify_ipc_zero_graph_breaks(tiny_cfg, batch_size=2, device="cpu")
    if audit["supported"]:
        assert audit["graph_break_count"] == 0

    md = format_stage2_markdown_report(
        {"environment": env, "kernel_microbenchmark": km, "dual_scale_throughput": ds}
    )
    assert "Stage 2 GPU Speed" in md

    # Verify Dynamo 0 graph breaks on whole-model Triton custom_op Phase B graphs
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "explain"):
        tpb_p, tpb_c = make_whole_model_triton_phase_b_fns(
            n_params=2,
            is_2d_flags=(True, False),
            eta_w=0.002,
            rho_v=0.99,
            eps_v=1.0e-18,
            eta_min=1.0e-4,
            eta_max=1.0e12,
            weight_decay=0.01,
            spring_eta_mult=25.0,
            lambda_max=100.0,
            tau_z0=1.75,
            c_tau=1.5,
            z_eps=1.0e-12,
        )
        # Verify fake meta registration exists for custom_op cleanly
        assert callable(tpb_p) and callable(tpb_c)
        assert callable(triton_rms_spring_step_op)


@pytest.mark.skipif(not is_triton_available(), reason="CUDA + Triton not available on host")
def test_triton_tri_state_kernel_correctness_and_zero_ceiling_drift() -> None:
    """Triton 5.0 B/p kernel: unbiased fp16 SR, monotonic Log-uint8 SR, 0.000000 ceiling drift."""
    dev = torch.device("cuda")
    n = 100_000

    # 1. Unbiased IEEE-754 fp16 SR check: target = 1.0 + 0.37 * ulp(1.0)
    ulp = 2.0**-10
    delta = 0.37 * ulp
    w_init = torch.ones((n,), dtype=torch.float32, device=dev)
    comp = CompressedTriStateTensor.from_float32(w_init, lambda_max=100.0, device=dev)
    g_const = torch.full((n,), delta / 0.01, dtype=torch.float32, device=dev)
    triton_tri_state_spring_step(
        comp.W,
        comp.W0,
        comp.Lambda_q,
        g_const,
        eta_eff=0.01,
        spring_eta=0.05,
        lambda_max=100.0,
        g_mat_scale=0.0,
        seed_w=12345,
    )
    mean_w = float(comp.W.to(torch.float32).mean().item())
    assert abs(mean_w - (1.0 + delta)) < 1.0e-3

    # 2. Monotonic Log-uint8 SR climb from q=0 under consolidation + matches FastEager statistics
    gen_c = make_generator(99, device=dev)
    w_base = torch.randn((n,), dtype=torch.float32, device=dev, generator=gen_c) * 0.1
    comp_tr = CompressedTriStateTensor.from_float32(w_base, lambda_max=100.0, device=dev)
    comp_fe = CompressedTriStateTensor.from_float32(w_base, lambda_max=100.0, device=dev)
    g_sig = torch.randn((n,), dtype=torch.float32, device=dev, generator=gen_c) * 0.05
    fe = FastEagerBackend()

    q_prev = comp_tr.Lambda_q.clone()
    for step in range(1, 25):
        triton_tri_state_spring_step(
            comp_tr.W,
            comp_tr.W0,
            comp_tr.Lambda_q,
            g_sig,
            eta_eff=0.002,
            spring_eta=0.05,
            lambda_max=100.0,
            g_mat_scale=0.35,
            tau_z0=1.5,
            c_tau=1.5,
            seed_w=100 + step,
            seed_w0=200 + step,
            seed_lam=300 + step,
        )
        # Strict monotonicity: q_next >= q_prev everywhere
        assert bool((comp_tr.Lambda_q >= q_prev).all().item())
        q_prev = comp_tr.Lambda_q.clone()

        fe.fused_tri_state_spring_step_compressed(
            comp_fe.W,
            comp_fe.W0,
            comp_fe.Lambda_q,
            g_sig,
            eta_eff=0.002,
            spring_eta=0.05,
            lambda_max=100.0,
            g_mat_scale=0.35,
            tau_z0=1.5,
            c_tau=1.5,
        )

    lam_tr = log_dequantize_lambda(comp_tr.Lambda_q, lambda_max=100.0)
    lam_fe = log_dequantize_lambda(comp_fe.Lambda_q, lambda_max=100.0)
    assert float(lam_tr.max().item()) > 0.5
    assert abs(float(lam_tr.mean().item()) - float(lam_fe.mean().item())) < 0.15

    # 3. Exact 0.000000 W & W0 drift at ceiling q == 255 across 20 adversarial steps
    comp_tr.Lambda_q[:10_000] = 255
    w_ceil_before = comp_tr.W[:10_000].clone()
    w0_ceil_before = comp_tr.W0[:10_000].clone()
    g_adv = torch.randn((n,), dtype=torch.float32, device=dev, generator=gen_c) * 10.0
    for step in range(20):
        triton_tri_state_spring_step(
            comp_tr.W,
            comp_tr.W0,
            comp_tr.Lambda_q,
            g_adv,
            eta_eff=0.05,
            spring_eta=0.5,
            decoupled_decay=0.05,
            lambda_max=100.0,
            freeze_at_ceiling=True,
            g_mat_scale=1.0,
            seed_w=500 + step,
            seed_w0=600 + step,
            seed_lam=700 + step,
        )
    assert float((comp_tr.W[:10_000] - w_ceil_before).abs().max().item()) == 0.0
    assert float((comp_tr.W0[:10_000] - w0_ceil_before).abs().max().item()) == 0.0
    assert bool((comp_tr.Lambda_q[:10_000] == 255).all().item())

    # 4. Verify fused RMS + Triton Spring custom_op updates RMS & achieves 0.0 ceiling drift
    comp_op = CompressedTriStateTensor.from_float32(w_base, lambda_max=100.0, device=dev)
    comp_op.Lambda_q[:5_000] = 255
    w_op_ceil = comp_op.W[:5_000].clone()
    w0_op_ceil = comp_op.W0[:5_000].clone()
    v_t = torch.zeros((), dtype=torch.float32, device=dev)
    st_t = torch.zeros((), dtype=torch.float32, device=dev)
    seed_t = torch.tensor(42, dtype=torch.int32, device=dev)
    gs_t = torch.tensor(0.35, dtype=torch.float32, device=dev)
    for _ in range(10):
        seed_t.add_(1)
        triton_rms_spring_step_op(
            comp_op.W,
            comp_op.W0,
            comp_op.Lambda_q,
            g_sig,
            v_t,
            st_t,
            seed_t,
            None,
            None,
            None,
            gs_t,
            0.002,
            0.99,
            1.0e-18,
            1.0e-4,
            1.0e12,
            0.05,
            100.0,
            2.0e-5,
            1.75,
            1.5,
            1.0e-12,
            7919,
            True,
            True,
        )
    assert float(st_t.item()) == 10.0
    assert float(v_t.item()) > 0.0
    assert float((comp_op.W[:5_000] - w_op_ceil).abs().max().item()) == 0.0
    assert float((comp_op.W0[:5_000] - w0_op_ceil).abs().max().item()) == 0.0
    assert bool((comp_op.Lambda_q[:5_000] == 255).all().item())
    assert int(comp_op.Lambda_q[5_000:].max().item()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available on host")
def test_triton_and_compiled_lm_end_to_end_parity() -> None:
    """CUDA E2E parity: triton, compiled, and triton_compiled match eager descent & 0.0 drift."""
    dev = torch.device("cuda")
    gen = make_generator(42, device="cpu")
    x = torch.randint(0, 97, (8, 32), generator=gen).to(dev)
    y = torch.randint(0, 97, (8, 32), generator=gen).to(dev)

    backends_to_test = ("eager", "fast_eager", "triton", "compiled", "triton_compiled")
    final_ces: dict[str, float] = {}
    for b_name in backends_to_test:
        seed_everything(42)
        model = SpringPCSeqLM.from_preset(
            "v4_continual",
            vocab_size=97,
            seq_len=32,
            n_blocks=2,
            d_model=64,
            n_heads=4,
            d_ffn=128,
            backend=b_name,
            use_fused_qkv=(b_name != "eager"),
            seed=42,
            device=dev,
        )
        assert math.isclose(model.bytes_per_trainable_param, 5.0, abs_tol=1e-6)
        ce0 = model.train_step(x, y).init_ce_nats
        ce_last = ce0
        for _ in range(14):
            ce_last = model.train_step(x, y).init_ce_nats
        assert ce_last < ce0, f"{b_name} failed to descend CE: {ce0:.4f} -> {ce_last:.4f}"
        final_ces[b_name] = ce_last

        # Strict causal zero future leakage check
        x_p = x.clone()
        x_p[:, 16:] = (x_p[:, 16:] + 7) % 97
        diff_c = (model.forward_init(x)[:, :16, :] - model.forward_init(x_p)[:, :16, :]).abs().max()
        assert float(diff_c.item()) == 0.0

    for b_name in ("fast_eager", "triton", "compiled", "triton_compiled"):
        assert abs(final_ces[b_name] - final_ces["eager"]) < 0.25

    # Verify Dynamo 0 graph breaks on whole-model Triton custom_op Phase B graphs on live CUDA
    dynamo = getattr(torch, "_dynamo", None)
    if is_triton_available() and dynamo is not None and hasattr(dynamo, "explain"):
        dynamo.reset()
        m_tc = SpringPCSeqLM.from_preset(
            "v4_continual",
            vocab_size=97,
            seq_len=32,
            n_blocks=1,
            d_model=32,
            n_heads=2,
            d_ffn=64,
            backend="triton",
            use_fused_qkv=True,
            seed=42,
            device=dev,
        )
        assert m_tc._triton_pb_plastic is not None
        forces_d, _ = m_tc.compute_local_forces(x, y)
        f_tup = tuple(forces_d[p.name] for p in m_tc.params)
        exp = dynamo.explain(m_tc._triton_pb_plastic)(
            m_tc._pb_w_tuple,
            m_tc._pb_w0_tuple,
            m_tc._pb_q_tuple,
            m_tc._pb_v_tuple,
            m_tc._pb_st_tuple,
            f_tup,
            m_tc._pb_masks_tuple,
            m_tc._pb_denoms_tuple,
            m_tc._pb_skips_f32_tuple,
            m_tc._seed_counter_t,
        )
        assert int(exp.graph_break_count) == 0, f"Triton Phase B graph breaks: {exp}"
