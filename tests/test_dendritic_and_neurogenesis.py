"""Unified Dendritic & Neurogenesis tests: GateBank, Controller, Imprinting, Context, TopK."""

from __future__ import annotations

import torch

from spring_pc.dendritic.context import CausalBigramContextSignature
from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.imprinting import FFNImprint, MLPSomaticImprint, ReadoutBiasImprint
from spring_pc.dendritic.neurogenesis import BlackoutNeurogenesisController
from spring_pc.dendritic.rigidity import compute_conservative_rigidity, compute_layer_occupancy
from spring_pc.dendritic.topk import FrozenMaskTopKHook
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import make_generator


def test_dendritic_gate_bank_orthogonal_suppression() -> None:
    """Committed prototype strongly suppresses orthogonal inputs while passing matched inputs."""
    bank = DendriticGateBank(n_units=4, key_dim=8, gamma_d=12.0, tau_d=0.25, tau_lock=0.45)
    proto = torch.zeros((4, 8))
    proto[:, 0] = 1.0
    bank.keys.copy_(proto)
    bank.key_ready.fill_(True)
    bank.committed.fill_(True)
    rig = torch.ones((4,))

    u_match = torch.zeros((2, 8))
    u_match[:, 0] = 1.0
    u_ortho = torch.zeros((2, 8))
    u_ortho[:, 1] = 1.0

    g_match, _ = bank.compute_gate(u_match, rig)
    g_ortho, _ = bank.compute_gate(u_ortho, rig)
    assert float(g_match.min().item()) > 0.99
    assert float(g_ortho.max().item()) < 0.06


def test_dendritic_gate_bank_early_commit_latch_and_zero_locked_drift() -> None:
    """Once rigid (rig >= tau_lock), key latches permanently with exact 0.000000 drift."""
    bank = DendriticGateBank(
        n_units=4,
        key_dim=8,
        gamma_d=12.0,
        tau_d=0.25,
        tau_lock=0.22,
        adaptive_threshold=False,
    )
    u = torch.randn((4, 8), generator=make_generator(1))
    u = u / u.norm(dim=-1, keepdim=True)
    rig_init = torch.tensor([0.30, 0.30, 0.05, 0.05])
    bank.update_ema_and_keys(u, None, torch.ones((4, 4)), rig_init)
    assert bool(bank.committed[0].item()) and bool(bank.committed[1].item())
    assert not bool(bank.committed[2].item())

    k_locked_before = bank.keys[:2].clone()
    u_adv = -u
    bank.update_ema_and_keys(u_adv, None, torch.ones((4, 4)) * 10.0, torch.zeros((4,)))
    assert float((bank.keys[:2] - k_locked_before).abs().max().item()) == 0.0


def test_dendritic_gate_bank_commit_only_adaptive_tau_and_zero_tau_drift() -> None:
    """Adaptive tau stays at tau_min until committed, then locks forever with 0.000000 drift."""
    bank = DendriticGateBank(
        n_units=4,
        key_dim=8,
        gamma_d=12.0,
        tau_d=0.25,
        tau_lock=0.22,
        adaptive_threshold=True,
        tau_margin=1.75,
        tau_min=0.25,
        tau_max=0.90,
        tau_min_steps=5,
    )
    u = torch.zeros((4, 8))
    u[:, 0] = 1.0
    sim = torch.full((4, 4), 0.85)
    # Run 10 uncommitted steps -> adaptive_tau must remain frozen at tau_min=0.25
    for _ in range(10):
        bank.update_ema_and_keys(u, sim, torch.ones((4, 4)), torch.zeros((4,)))
    assert torch.allclose(bank.adaptive_tau, torch.full((4,), 0.25), atol=1e-6)

    # Commit units 0..1 -> adaptive_tau immediately adapts and locks permanently
    bank.update_ema_and_keys(u, sim, torch.ones((4, 4)), torch.tensor([0.5, 0.5, 0.0, 0.0]))
    assert bool(bank.committed[0].item())
    assert float(bank.adaptive_tau[0].item()) > 0.50
    tau_before = bank.adaptive_tau[:2].clone()

    for _ in range(10):
        bank.update_ema_and_keys(u, torch.zeros((4, 4)), torch.ones((4, 4)), torch.ones((4,)))
    assert float((bank.adaptive_tau[:2] - tau_before).abs().max().item()) == 0.0


def test_conservative_active_rf_top_k_rigidity_and_occupancy() -> None:
    lam_w = torch.zeros((4, 16))
    lam_w[:2, :4] = 80.0
    rig_all, _ = compute_conservative_rigidity(lam_w, None, lambda_max=100.0, top_k_in=None)
    rig_rf, _ = compute_conservative_rigidity(lam_w, None, lambda_max=100.0, top_k_in=4)
    assert float(rig_rf[0].item()) > float(rig_all[0].item()) * 1.95
    occ = compute_layer_occupancy(rig_rf, awake_mask=torch.ones((4,)))
    assert abs(occ - 0.40) < 1e-5


def test_blackout_neurogenesis_guards_1_2a_2b_3_and_specialized_occupancy() -> None:
    bank = DendriticGateBank(n_units=8, key_dim=4, tau_lock=0.22)
    ctrl = BlackoutNeurogenesisController(
        module_name="TestMod",
        capacity=8,
        key_dim=4,
        n_init=4,
        k_wake=2,
        bank=bank,
        blackout_k_min=2.0,
        T_probe_blackout=3,
        T_cool=5,
        occ_threshold=0.50,
    )
    # Guard 2b: uncommitted units -> specialized_occ = 0 < 0.50 => blocked
    for step in range(1, 6):
        trig, spec_occ = ctrl.check_trigger(
            step=step, active_count=0.1, raw_occupancy=0.8, e_fast=1.0
        )
        assert not trig and spec_occ == 0.0

    # Commit 3 of 4 awake units => spec_occ = 0.75 >= 0.50; Guard 3 blocks during upstream blackout
    bank.committed[:3] = True
    for step in range(6, 10):
        trig, _ = ctrl.check_trigger(
            step=step, active_count=0.1, raw_occupancy=0.8, e_fast=1.0, upstream_blackout=True
        )
        assert not trig

    # Clear upstream blackout -> triggers on exact 3rd consecutive probe step
    results = [
        ctrl.check_trigger(step=10 + i, active_count=0.1, raw_occupancy=0.8, e_fast=1.0)[0]
        for i in range(3)
    ]
    assert results == [False, False, True]
    ctrl.awake_mask[[4, 5]] = 1.0
    ev = ctrl.record_wave(
        step=12, newborn_indices=[4, 5], active_count=0.1, specialized_occupancy=0.75
    )
    assert ev.awake_after == 6
    # Guard 1: cooldown blocks next T_cool steps
    trig_cool, _ = ctrl.check_trigger(step=13, active_count=0.0, raw_occupancy=0.9, e_fast=1.0)
    assert not trig_cool


def test_mlp_somatic_imprint_exact_zero_shock() -> None:
    """MLPSomaticImprint sets W_out[:, newborn] = 0 so downstream logits suffer 0.000000 shock."""
    gen = make_generator(42)
    W_in = TriStateParam("L0.W", torch.randn((8, 6), generator=gen) * 0.1)
    b_in = TriStateParam("L0.b", torch.zeros((8,)))
    W_out = TriStateParam("L1.W", torch.randn((4, 8), generator=gen) * 0.1)
    m_l = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    W_in.zero_slice(dim=0, indices=torch.tensor([4, 5, 6, 7]))
    W_out.zero_slice(dim=1, indices=torch.tensor([4, 5, 6, 7]))
    bank = DendriticGateBank(8, 6)

    x = torch.randn((5, 6), generator=gen)
    out_before = (
        torch.nn.functional.silu(x @ W_in.weight_f32().T + b_in.weight_f32())
        @ W_out.weight_f32().T
    )
    imp = MLPSomaticImprint(sigma_jit=0.05, target_mu=1.0, zero_mean=True)
    awakened, _ = imp.imprint(
        W_in=W_in,
        b_in=b_in,
        W_out=W_out,
        bank=bank,
        newborn_indices=[4, 5],
        h_prev=x,
        epsilon_l=torch.randn((5, 8), generator=gen),
        m_l=m_l,
        m_prev=torch.ones((6,)),
        u_hat=x / (x.norm(dim=-1, keepdim=True) + 1e-8),
        generator=gen,
    )
    assert awakened == [4, 5]
    assert float(W_out.weight_f32()[:, [4, 5]].abs().max().item()) == 0.0
    out_after = (
        torch.nn.functional.silu(x @ W_in.weight_f32().T + b_in.weight_f32())
        @ W_out.weight_f32().T
    )
    assert float((out_after - out_before).abs().max().item()) == 0.0


def test_ffn_imprint_exact_zero_shock_and_newborn_floor_zero() -> None:
    """FFNImprint zeros W_down[:, newborn] (0.000000 shock) and latches bank.imprinted=True."""
    gen = make_generator(55)
    W_up = TriStateParam("FFN.W_up", torch.randn((8, 6), generator=gen) * 0.1, compressed=True)
    b_up = TriStateParam("FFN.b_up", torch.zeros((8,)), compressed=True)
    W_down = TriStateParam("FFN.W_down", torch.randn((6, 8), generator=gen) * 0.1, compressed=True)
    W_up.zero_slice(dim=0, indices=torch.tensor([4, 5, 6, 7]))
    W_down.zero_slice(dim=1, indices=torch.tensor([4, 5, 6, 7]))
    bank = DendriticGateBank(8, 6, tau_d=0.25)
    m = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    act_ema = torch.zeros((8,))

    u = torch.randn((2, 4, 6), generator=gen)
    u_ctx = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
    y_before = (
        torch.nn.functional.silu(u @ W_up.weight_f32().T + b_up.weight_f32())
        @ W_down.weight_f32().T
    )
    imp = FFNImprint()
    awakened = imp.imprint(
        W_up=W_up,
        b_up=b_up,
        W_down=W_down,
        bank=bank,
        awake_mask=m,
        act_ema=act_ema,
        newborns=torch.tensor([4, 5], dtype=torch.long),
        ctx_pool=u_ctx.reshape(-1, 6),
        u_in_pool=u.reshape(-1, 6),
        err_pool=torch.ones((8,)),
        generator=gen,
    )
    assert awakened == [4, 5]
    assert bool(bank.imprinted[4].item()) and bool(bank.imprinted[5].item())
    assert float(W_down.weight_f32()[:, [4, 5]].abs().max().item()) == 0.0
    y_after = (
        torch.nn.functional.silu(u @ W_up.weight_f32().T + b_up.weight_f32())
        @ W_down.weight_f32().T
    )
    assert float((y_after - y_before).abs().max().item()) == 0.0


def test_readout_bias_imprint_exact_zero_shock_and_newborn_floor_zero() -> None:
    gen = make_generator(77)
    B_read = TriStateParam("Read.B", torch.zeros((8, 12)), compressed=True)
    bank = DendriticGateBank(8, 6, tau_d=0.25)
    m = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    act_ema = torch.zeros((8,))
    u_ctx = torch.randn((16, 6), generator=gen)
    u_ctx = u_ctx / (u_ctx.norm(dim=-1, keepdim=True) + 1e-8)
    imp = ReadoutBiasImprint()
    awakened = imp.imprint(
        B_read=B_read,
        bank=bank,
        awake_mask=m,
        act_ema=act_ema,
        newborns=torch.tensor([4, 5], dtype=torch.long),
        ctx_pool=u_ctx,
        err_pool=torch.ones((16,)),
        generator=gen,
    )
    assert awakened == [4, 5]
    assert bool(bank.imprinted[4].item()) and bool(bank.imprinted[5].item())
    assert float(B_read.weight_f32()[[4, 5], :].abs().max().item()) == 0.0


def test_causal_bigram_context_signature_exact_zero_future_leak() -> None:
    """Modifying tokens at t >= k must produce EXACT 0.000000 change in u_ctx[:, :k, :]."""
    ctx = CausalBigramContextSignature(d_model=16, d_ctx=32, alpha_c=0.05, seed=42)
    e_tok = torch.randn((20, 16), generator=make_generator(11))
    toks_a = torch.randint(0, 20, (2, 16), generator=make_generator(12))
    toks_b = toks_a.clone()
    toks_b[:, 8:] = (toks_b[:, 8:] + 7) % 20
    ua = ctx.compute(toks_a, e_tok)
    ub = ctx.compute(toks_b, e_tok)
    assert float((ua[:, :8, :] - ub[:, :8, :]).abs().max().item()) == 0.0
    assert float((ua[:, 8:, :] - ub[:, 8:, :]).abs().max().item()) > 1e-4


def test_frozen_mask_topk_hook_support_and_freeze() -> None:
    hook = FrozenMaskTopKHook(dims=(16, 8, 6, 4), k_active=(3, 2))
    z0 = torch.randn((5, 8), generator=make_generator(2))
    m0 = hook.compute_batch_mask(0, z0)
    assert torch.all(m0.sum(dim=-1) == 3.0)
    cached = hook.get_batch_mask(0)
    assert cached is not None and torch.equal(cached, m0)
    hook.clear_batch_masks()
    assert hook.get_batch_mask(0) is None
