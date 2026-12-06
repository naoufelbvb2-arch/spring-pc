"""Unified Synapse tests: TriStateParam (12B & 5B), fp16 SR, Log-uint8 Fix #23, RMS."""

from __future__ import annotations

import math

import torch

from spring_pc.synapse.quant import (
    CompressedTriStateTensor,
    log_dequantize_lambda,
    log_quantize_lambda_stochastic,
    stochastic_round_fp16,
)
from spring_pc.synapse.rms import LayerwiseRMS, RMSState
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import make_generator
from spring_pc.vision.model import SpringPCVision


def test_compressed_tri_state_exact_5_bytes_per_param() -> None:
    gen = make_generator(42)
    w = torch.randn((128, 256), generator=gen) * 0.05
    comp = CompressedTriStateTensor.from_float32(w, lambda_max=100.0)
    assert comp.numel == 128 * 256
    assert comp.resident_bytes == 5 * comp.numel
    assert math.isclose(comp.bytes_per_param, 5.0, abs_tol=1e-9)


def test_tri_state_param_12b_and_5b_unified_api() -> None:
    gen = make_generator(7)
    w = torch.randn((32, 64), generator=gen) * 0.05
    p12 = TriStateParam("dense.W", w, compressed=False, lambda_max=100.0)
    p5 = TriStateParam("comp.W", w, compressed=True, lambda_max=100.0)
    assert math.isclose(p12.bytes_per_param, 12.0, abs_tol=1e-9)
    assert math.isclose(p5.bytes_per_param, 5.0, abs_tol=1e-9)
    assert torch.allclose(p12.weight_f32(), p5.weight_f32(), atol=5e-4)
    assert torch.allclose(p12.lambda_f32(), torch.zeros_like(w), atol=0.0)
    assert torch.allclose(p5.lambda_f32(), torch.zeros_like(w), atol=0.0)


def test_fp16_stochastic_rounding_unbiased_mean() -> None:
    """IEEE-754 unbiased fp16 SR must match exact sub-ULP expectation."""
    gen = make_generator(123)
    base = 1.0
    ulp = 2.0**-10  # fp16 ULP at [1.0, 2.0)
    target_val = base + 0.37 * ulp
    x = torch.full((40_000,), target_val, dtype=torch.float32)
    q = stochastic_round_fp16(x, generator=gen).to(torch.float32)
    sample_mean = float(q.mean().item())
    assert abs(sample_mean - target_val) < 0.03 * ulp


def test_log_uint8_monotonic_sr_fix23_substep_and_zero_ceiling_drift() -> None:
    """Fix #23: tiny sub-bin d_lambda accumulates via monotonic SR; locked ceiling has 0 drift."""
    gen = make_generator(99)
    lam_q = torch.zeros((4096,), dtype=torch.uint8)
    for _ in range(50):
        lam_cur = log_dequantize_lambda(lam_q, lambda_max=100.0)
        lam_q = log_quantize_lambda_stochastic(
            lam_cur + 0.002, lambda_max=100.0, q_floor=lam_q, generator=gen
        )
    decoded = log_dequantize_lambda(lam_q, lambda_max=100.0)
    assert float(decoded.mean().item()) > 0.02
    assert float(decoded.max().item()) <= 100.0 + 1e-5

    # Ceiling lock: at uint8=255 (lambda_max), weights & anchors show exact 0.000000 drift
    w0 = torch.randn((32, 32), generator=gen) * 0.2
    p = TriStateParam("lock.W", w0, compressed=True, lambda_max=100.0, sr_generator=gen)
    p.apply_kalman_consolidation(torch.full_like(w0, 500.0), generator=gen)
    assert float(p.lambda_f32().min().item()) >= 100.0 - 1e-4
    w_before = p.weight_f32().clone()
    w0_before = p.anchor_f32().clone()
    for _ in range(10):
        p.apply_semi_implicit_step(
            torch.randn_like(w0) * 5.0,
            eta_eff=0.05,
            spring_eta=0.5,
            decoupled_decay=0.05,
            freeze_at_ceiling=True,
            generator=gen,
        )
        p.apply_kalman_consolidation(torch.full_like(w0, 10.0), generator=gen)
    assert float((p.weight_f32() - w_before).abs().max().item()) == 0.0
    assert float((p.anchor_f32() - w0_before).abs().max().item()) == 0.0


def test_semi_implicit_unconditional_stability_large_lambda() -> None:
    """Semi-implicit spring update never explodes even with Lambda=1e4 and large step."""
    w = torch.ones((16, 16), dtype=torch.float32)
    p = TriStateParam("stab.W", w, compressed=False, lambda_max=1e4)
    p.apply_kalman_consolidation(torch.full_like(w, 1e4))
    p.apply_semi_implicit_step(
        torch.full_like(w, 100.0), eta_eff=1.0, spring_eta=1.0, freeze_at_ceiling=False
    )
    assert torch.isfinite(p.weight_f32()).all()
    assert float((p.weight_f32() - w).abs().max().item()) < 0.02


def test_kalman_anchor_fusion_exact_formula_and_ceiling_freeze() -> None:
    p = TriStateParam("kal.W", torch.zeros((4, 4)), compressed=False, lambda_max=100.0)
    # Move W to 2.0 while W0=0.0, Lambda=0.0, then consolidate with dLambda=4.0 -> W0 becomes 2.0
    p.apply_semi_implicit_step(torch.full((4, 4), 2.0), eta_eff=1.0, freeze_at_ceiling=False)
    assert torch.allclose(p.weight_f32(), torch.full((4, 4), 2.0))
    p.apply_kalman_consolidation(torch.full((4, 4), 4.0))
    assert torch.allclose(p.anchor_f32(), torch.full((4, 4), 2.0), atol=1e-6)
    assert torch.allclose(p.lambda_f32(), torch.full((4, 4), 4.0), atol=1e-6)

    # Next shift W and add dLambda=4.0 -> Kalman mean = (4*2 + 4*W) / 8
    p.apply_semi_implicit_step(torch.full((4, 4), 10.0), eta_eff=1.0, freeze_at_ceiling=False)
    w_now = p.weight_f32().clone()
    p.apply_kalman_consolidation(torch.full((4, 4), 4.0))
    expected_w0 = (4.0 * 2.0 + 4.0 * w_now) / 8.0
    assert torch.allclose(p.anchor_f32(), expected_w0, atol=1e-5)


def test_layerwise_rms_bias_correction_and_active_dendritic_skip() -> None:
    rms = LayerwiseRMS(eta_w=0.01, rho_v=0.99, eps_v=1e-8, eta_min=1e-4, eta_max=1.0)
    st = RMSState()
    g = torch.full((8, 8), 2.0)
    eta1 = rms.step(st, g)
    # Exact bias correction: v_hat = 4.0 -> sqrt(4.0) = 2.0 -> eta = 0.01 / 2.0 = 0.005
    assert math.isclose(eta1, 0.005, rel_tol=1e-4)
    step_before = st.step
    v_before = st.v
    eta_skip = rms.step(st, torch.full((8, 8), 1000.0), skip_update=True)
    assert st.step == step_before
    assert st.v == v_before
    assert math.isclose(eta_skip, eta1, rel_tol=1e-6)


def test_vision_supports_5_byte_compressed_tri_state() -> None:
    """Unified TriStateParam allows SpringPCVision to run at exact 5.0 B/param."""
    vis = SpringPCVision.from_preset("v2_dense", dims=(32, 16, 4), compress_tri_state=True, seed=42)
    assert math.isclose(vis.bytes_per_param, 5.0, abs_tol=1e-6)
    x = torch.rand(8, 32)
    y = torch.randint(0, 4, (8,))
    diag = vis.train_step(x, y, record_energy=True)
    assert math.isfinite(diag.free_energy_total)


def test_tri_state_zero_slice_and_scale_sync_anchor() -> None:
    p = TriStateParam("sl.W", torch.ones((6, 4)), compressed=True, lambda_max=100.0)
    p.scale_and_sync_anchor(2.0)
    assert torch.allclose(p.weight_f32(), torch.full((6, 4), 2.0), atol=1e-3)
    assert torch.allclose(p.anchor_f32(), torch.full((6, 4), 2.0), atol=1e-3)
    p.zero_slice(dim=0, indices=torch.tensor([4, 5]))
    assert float(p.weight_f32()[4:].abs().max().item()) == 0.0
    assert float(p.anchor_f32()[4:].abs().max().item()) == 0.0
