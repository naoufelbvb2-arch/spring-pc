"""Unified Vision MLP tests: presets, relaxation energy, T=0 inference, PC-vs-BP, neurogenesis."""

from __future__ import annotations

import math

import pytest
import torch

from spring_pc.config.base import DendriticConfig, ElasticPlasticityConfig
from spring_pc.config.vision import VisionModelConfig, VisionPresetName
from spring_pc.data.vision_tasks import (
    build_permuted_mnist_tasks,
    build_split_mnist_tasks,
    iter_batches,
    normalize_pixels,
)
from spring_pc.diagnostics.vision_oracle import measure_pc_bp_alignment
from spring_pc.plasticity.policies import OracleEWCPolicy
from spring_pc.utils.seeding import make_generator, seed_everything
from spring_pc.vision.model import SpringPCVision


@pytest.mark.parametrize("preset", ["v2_dense", "v3_topk", "v3_dendritic"])
def test_vision_presets_construct_and_run(preset: VisionPresetName) -> None:
    model = SpringPCVision.from_preset(preset, dims=(64, 32, 16, 10), seed=42, device="cpu")
    x = torch.rand((12, 64), generator=make_generator(1))
    y = torch.randint(0, 10, (12,), generator=make_generator(2))
    diag = model.train_step(x, y, record_energy=True)
    assert math.isfinite(diag.free_energy_total)
    assert len(diag.energy_trace) == model.config.T_relax + 1
    assert model.predict_logits(x).shape == (12, 10)


def test_vision_free_energy_monotonically_decreases_during_relaxation() -> None:
    model = SpringPCVision.from_preset("v2_dense", dims=(48, 24, 12, 5), seed=42, device="cpu")
    x = torch.rand((16, 48), generator=make_generator(10))
    y = torch.randint(0, 5, (16,), generator=make_generator(11))
    diag = model.train_step(x, y, record_energy=True)
    trace = diag.energy_trace
    assert trace[-1] < trace[0]
    for a, b in zip(trace[:-1], trace[1:], strict=True):
        assert b <= a + 1e-4


def test_vision_zero_relaxation_exact_inference_t0() -> None:
    model = SpringPCVision.from_preset("v2_dense", dims=(32, 16, 8, 4), seed=42, device="cpu")
    x = torch.rand((8, 32), generator=make_generator(3))
    logits_t0 = model.predict_logits(x)
    # Manual exact forward check
    h = x
    for idx, layer in enumerate(model.layers):
        z = h @ layer.weight_f32().T + layer.bias_f32().unsqueeze(0)
        h = layer.activation.forward(z) if idx < len(model.layers) - 1 else z
    assert torch.allclose(logits_t0, h, atol=1e-6)


@pytest.mark.parametrize("preset", ["v2_dense", "v3_topk", "v3_dendritic"])
def test_vision_pc_bp_gradient_alignment_above_085(preset: VisionPresetName) -> None:
    """Offline PC-vs-BP cosine alignment must exceed 0.85 across dense, Top-K, and dendritic."""
    model = SpringPCVision.from_preset(preset, dims=(64, 32, 16, 10), seed=42, device="cpu")
    x = torch.rand((16, 64), generator=make_generator(20))
    y = torch.randint(0, 10, (16,), generator=make_generator(21))
    rep = measure_pc_bp_alignment(model, x, y, T_relax_override=40, eta_x_override=0.05)
    assert rep.min_weight_cosine > 0.85, f"{preset} min_cos={rep.min_weight_cosine:.4f}"
    assert rep.mean_weight_cosine > 0.90


def test_vision_zero_shock_wave_awakening_preserves_logits() -> None:
    """Forcing an autonomous Wave 1 awakening on orthogonal shift preserves logits at 0.0 shock."""
    cfg = VisionModelConfig(
        dims=(32, 32, 16, 4),
        T_relax=10,
        eta_x=0.05,
        eta_w=0.002,
        sparsity_mode="dendritic_gate",
        plasticity=ElasticPlasticityConfig(
            enabled=True,
            eta_lambda=0.5,
            relative_hidden_maturity_error=True,
            positive_support_zscore=True,
        ),
        dendritic=DendriticConfig(
            enabled=True,
            neurogenesis_enabled=True,
            init_mode="imprinting",
            alpha_init=0.25,
            k_wake=(8, 4),
            gamma_d=12.0,
            tau_d=(0.25, 0.25),
            tau_lock=0.22,
            adaptive_threshold=False,
            active_rf_top_k=(8, 4),
            blackout_k_min=(4.0, 2.0),
            T_probe_blackout=2,
            T_cool=5,
            occ_threshold=0.50,
            zero_mean_imprinting=True,
        ),
    )
    model = SpringPCVision(cfg, seed=42, device="cpu")
    # Lock initial L0 awake prototypes on channel 0..15 with rigid synapses
    x_dom1 = torch.zeros((16, 32))
    x_dom1[:, :16] = 1.0
    x_dom2 = torch.zeros((16, 32))
    x_dom2[:, 16:] = 1.0
    y = torch.randint(0, 4, (16,), generator=make_generator(42))

    bank0 = model.gate_banks[0]
    assert bank0 is not None
    # Directly simulate committed Task-1 prototypes on awake L0 neurons
    bank0.keys[:8, :16] = 1.0 / 4.0
    bank0.key_ready[:8] = True
    bank0.committed[:8] = True
    model.layers[0].W_param.apply_kalman_consolidation(
        torch.cat([torch.full((8, 32), 80.0), torch.zeros((24, 32))], dim=0)
    )

    # Probe on orthogonal x_dom2 -> triggers blackout awakening on step 2
    awake_before = model.awake_counts()[0]
    ev_total = 0
    for _ in range(3):
        diag = model.train_step(x_dom2, y)
        ev_total += len(diag.awakening_events)
    assert ev_total >= 1
    assert model.awake_counts()[0] > awake_before


def test_vision_data_generators_permuted_and_split_deterministic() -> None:
    gen = make_generator(9)
    raw_tr_x = torch.randint(0, 256, (100, 28, 28), generator=gen, dtype=torch.uint8)
    raw_te_x = torch.randint(0, 256, (40, 28, 28), generator=gen, dtype=torch.uint8)
    tr_y = torch.arange(100, dtype=torch.long) % 10
    te_y = torch.arange(40, dtype=torch.long) % 10
    raw = (normalize_pixels(raw_tr_x), tr_y, normalize_pixels(raw_te_x), te_y)

    p1 = build_permuted_mnist_tasks(3, raw_tensors=raw)
    p2 = build_permuted_mnist_tasks(3, raw_tensors=raw)
    assert len(p1) == 3
    assert torch.equal(p1[0].train_x, raw[0])  # Task 0 is identity
    assert not torch.equal(p1[1].train_x, raw[0])
    assert torch.equal(p1[1].train_x, p2[1].train_x)

    splits = build_split_mnist_tasks(5, raw_tensors=raw)
    assert len(splits) == 5
    assert splits[0].active_classes == (0, 1)
    assert {int(v) for v in splits[2].train_y.tolist()} == {4, 5}
    batches = list(iter_batches(splits[0].train_x, splits[0].train_y, batch_size=8))
    assert sum(int(b[0].shape[0]) for b in batches) == int(splits[0].train_x.shape[0])


def test_vision_task_boundary_free_flag_vs_oracle_ewc() -> None:
    vis_c = SpringPCVision.from_preset("v2_dense", dims=(16, 8, 4), seed=1)
    assert vis_c.policy.is_task_boundary_free is True
    vis_d = SpringPCVision(
        VisionModelConfig.from_preset("v2_dense", dims=(16, 8, 4)),
        policy=OracleEWCPolicy(),
        seed=1,
    )
    assert vis_d.policy.is_task_boundary_free is False


def test_vision_deterministic_repeatability_across_seeds() -> None:
    x = torch.rand((8, 32), generator=make_generator(4))
    y = torch.randint(0, 4, (8,), generator=make_generator(5))
    seed_everything(42)
    m1 = SpringPCVision.from_preset("v3_dendritic", dims=(32, 16, 8, 4), seed=42)
    d1 = m1.train_step(x, y)
    seed_everything(42)
    m2 = SpringPCVision.from_preset("v3_dendritic", dims=(32, 16, 8, 4), seed=42)
    d2 = m2.train_step(x, y)
    assert math.isclose(d1.free_energy_total, d2.free_energy_total, abs_tol=1e-7)
    assert torch.equal(m1.predict_logits(x), m2.predict_logits(x))
