"""Unified Plasticity tests: Maturity Gate, Z-Score Brake, Importance, Kalman & OracleEWC."""

from __future__ import annotations

import math

import torch

from spring_pc.ablations.importance import (
    HookeanWorkImportance,
    LocalFisherImportance,
    V1ParticipationImportance,
)
from spring_pc.plasticity.importance import LayerStepContext, LocalCurvatureImportance
from spring_pc.plasticity.maturity import DecayingPeakMaturityGate, MaturityGateState
from spring_pc.plasticity.policies import (
    AdaptiveKalmanPolicy,
    BaselinePolicy,
    MatchedBudgetUniformPolicy,
    OracleEWCPolicy,
)
from spring_pc.plasticity.zscore import NoiseFloorZScoreBrake
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.vision.model import SpringPCVision


def test_maturity_gate_cold_start_shock_and_asymptote() -> None:
    gate = DecayingPeakMaturityGate(lambda_f=0.05, lambda_p=0.0005, tau_m=0.70)
    st = MaturityGateState()
    g1 = gate.update_from_energy(st, 2.0)
    assert g1 == 0.0  # cold start: e_fast == e_peak -> ratio 1.0 > tau_m

    # Smooth learning drops error -> maturity gate opens cleanly
    g_low = 0.0
    for _ in range(100):
        g_low = gate.update_from_energy(st, 0.2)
    assert g_low > 0.70

    # Sustained domain shift shock -> e_fast rises past tau_m * e_peak and slams gate shut
    g_shock = 1.0
    for _ in range(30):
        g_shock = gate.update_from_energy(st, 3.5)
    assert g_shock == 0.0


def test_maturity_gate_upward_only_newborn_reset_and_hard_reset() -> None:
    st = MaturityGateState(e_fast=0.5, e_peak=2.0, initialized=True)
    DecayingPeakMaturityGate.reset_for_newborns(st, current_error=3.0, hard_reset=False)
    assert st.e_peak == 3.0 and st.e_fast == 3.0

    # Lower current_error must NOT lower e_peak (upward-only prevents false re-lock!)
    DecayingPeakMaturityGate.reset_for_newborns(st, current_error=1.0, hard_reset=False)
    assert st.e_peak == 3.0

    DecayingPeakMaturityGate.reset_for_newborns(st, hard_reset=True)
    assert st.initialized is False and st.e_peak == 0.0


def test_zscore_brake_zero_variance_positive_support_and_capacity_brake() -> None:
    brake = NoiseFloorZScoreBrake(
        tau_z0=1.0, c_tau=1.5, kappa_floor=0.15, lambda_max=100.0, eta_lambda=0.5
    )
    const = torch.full((16, 16), 3.0)
    lam = torch.zeros_like(const)
    # Zero variance -> zero excess
    assert float(brake.compute_precision_increment(const, lam, 1.0).max().item()) == 0.0

    # Capacity brake raises threshold as Lambda fills
    imp = torch.linspace(0.0, 10.0, 64).reshape(8, 8)
    s_empty = brake.compute_precision_increment(imp, torch.zeros_like(imp), 1.0)
    s_full = brake.compute_precision_increment(imp, torch.full_like(imp, 80.0), 1.0)
    assert float(s_empty.sum().item()) > float(s_full.sum().item())


def test_zscore_brake_depth_invariant_max_norm_fix24a() -> None:
    """Fix #24A: 10000x smaller raw importance (Block1 vs LM_Head) yields identical score."""
    brake = NoiseFloorZScoreBrake(
        tau_z0=1.5,
        c_tau=1.5,
        kappa_floor=0.0,
        lambda_max=100.0,
        eta_lambda=0.5,
        positive_support=True,
        depth_invariant_max_norm=True,
        squash_tanh=False,
    )
    imp_hi = torch.linspace(0.0, 10.0, 64).reshape(8, 8)
    imp_lo = imp_hi * 1e-4
    lam = torch.zeros_like(imp_hi)
    s_hi = brake.compute_precision_increment(imp_hi, lam, 1.0)
    s_lo = brake.compute_precision_increment(imp_lo, lam, 1.0)
    assert torch.allclose(s_hi, s_lo, atol=1e-6)
    assert float(s_hi.max().item()) > 0.0


def test_local_curvature_importance_exact_gauss_newton_and_zero_weight_closure() -> None:
    strat = LocalCurvatureImportance()
    logits = torch.zeros((4, 3))
    h_prev = torch.full((4, 2), 2.0)
    ctx_out = LayerStepContext(
        layer_idx=1,
        is_output=True,
        beta_ce=1.0,
        h_prev=h_prev,
        x_l=logits,
        epsilon_l=torch.zeros_like(logits),
        g_W=torch.zeros((3, 2)),
        g_b=torch.zeros((3,)),
        delta_W=torch.zeros((3, 2)),
        delta_b=torch.zeros((3,)),
        eta_eff=0.01,
    )
    scores_out = strat.compute(ctx_out)
    # p = 1/3 => p(1-p) = 2/9; h_prev^2 = 4 => S_W = 8/9, S_b = 2/9
    assert torch.allclose(scores_out.S_b, torch.full((3,), 2.0 / 9.0), atol=1e-5)
    assert torch.allclose(scores_out.S_W, torch.full((3, 2), 8.0 / 9.0), atol=1e-5)

    # Zero-weight closure on hidden layer: if next_col_sq_norm == 0, importance == 0
    ctx_hid = LayerStepContext(
        layer_idx=0,
        is_output=False,
        beta_ce=1.0,
        h_prev=torch.ones((4, 5)),
        x_l=torch.ones((4, 3)),
        epsilon_l=torch.ones((4, 3)),
        g_W=torch.ones((3, 5)),
        g_b=torch.ones((3,)),
        delta_W=torch.ones((3, 5)),
        delta_b=torch.ones((3,)),
        eta_eff=0.01,
        phi_prime_l=torch.ones((4, 3)),
        next_col_sq_norm=torch.zeros((3,)),
    )
    scores_hid = strat.compute(ctx_hid)
    assert float(scores_hid.S_W.abs().max().item()) == 0.0
    assert float(scores_hid.S_b.abs().max().item()) == 0.0


def test_quarantined_importance_ablations_finite_nonnegative() -> None:
    ctx = LayerStepContext(
        layer_idx=0,
        is_output=False,
        beta_ce=1.0,
        h_prev=torch.randn((8, 6)),
        x_l=torch.randn((8, 4)),
        epsilon_l=torch.randn((8, 4)),
        g_W=torch.randn((4, 6)),
        g_b=torch.randn((4,)),
        delta_W=torch.randn((4, 6)) * 0.01,
        delta_b=torch.randn((4,)) * 0.01,
        eta_eff=0.01,
        phi_prime_l=torch.ones((8, 4)),
        next_col_sq_norm=torch.ones((4,)),
    )
    for strat in (
        HookeanWorkImportance(),
        LocalFisherImportance(),
        V1ParticipationImportance(),
    ):
        sc = strat.compute(ctx)
        assert sc.S_W.shape == (4, 6) and sc.S_b.shape == (4,)
        assert torch.isfinite(sc.S_W).all() and torch.isfinite(sc.S_b).all()
        assert float(sc.S_W.min().item()) >= 0.0 and float(sc.S_b.min().item()) >= 0.0


def test_baseline_and_matched_budget_uniform_policies() -> None:
    vis_a = SpringPCVision.from_preset("v2_dense", dims=(16, 8, 4), seed=42)
    vis_a.policy = BaselinePolicy()
    x = torch.rand(8, 16)
    y = torch.randint(0, 4, (8,))
    vis_a.train_step(x, y)
    for layer in vis_a.layers:
        assert float(layer.lambda_w_f32().max().item()) == 0.0

    pol_b = MatchedBudgetUniformPolicy(
        budget_schedule=[[(10.0, 5.0), (20.0, 10.0)]], lambda_max=100.0
    )
    vis_b = SpringPCVision.from_preset("v2_dense", dims=(16, 8, 4), seed=42)
    vis_b.policy = pol_b
    vis_b.on_epoch_end(0)
    assert math.isclose(float(vis_b.layers[0].lambda_w_f32().mean().item()), 10.0, rel_tol=1e-5)


def test_adaptive_kalman_policy_vision_step_and_lm_step() -> None:
    pol = AdaptiveKalmanPolicy(
        eta_lambda=0.55,
        lambda_max=100.0,
        tau_m=0.65,
        tau_z0=1.0,
        positive_support_zscore=True,
        depth_invariant_max_norm=True,
        squash_tanh=False,
        strict_peak_floor=True,
        group_names=["Block1_FFN", "LM_Head"],
        group_eta_mult={"LM_Head": 1.5},
    )
    p1 = TriStateParam("Block1_FFN.W_up", torch.randn((8, 8)) * 0.1, compressed=True)
    p2 = TriStateParam("LM_Head.W_lm", torch.randn((8, 8)) * 0.1, compressed=True)
    for step in range(40):
        ce = 4.0 if step == 0 else 0.5
        forces = {
            "Block1_FFN.W_up": torch.linspace(0.0, 0.01, 64).reshape(8, 8),
            "LM_Head.W_lm": torch.linspace(0.0, 1.0, 64).reshape(8, 8),
        }
        pol.on_param_step([p1, p2], forces, {"Block1_FFN": ce, "LM_Head": ce})
    assert float(p1.lambda_f32().max().item()) > 0.0
    assert float(p2.lambda_f32().max().item()) > 0.0


def test_oracle_ewc_vision_boundary_consolidation() -> None:
    vis = SpringPCVision.from_preset("v2_dense", dims=(16, 8, 4), seed=42)
    vis.policy = OracleEWCPolicy(ewc_lambda=5.0, lambda_max=100.0)
    assert vis.policy.is_task_boundary_free is False
    x = torch.rand(16, 16)
    y = torch.randint(0, 4, (16,))
    vis.train_step(x, y)
    assert float(vis.layers[0].lambda_w_f32().max().item()) == 0.0
    vis.on_task_end(lambda: [(x, y)])
    assert float(vis.layers[0].lambda_w_f32().max().item()) > 0.0


def test_oracle_ewc_lm_depth_invariant_block1_consolidation() -> None:
    """Fair full-depth OracleEWC uses 1e-30 max-norm floor so tiny Block1 Fisher consolidates."""
    oracle = OracleEWCPolicy(ewc_lambda=1.5, lambda_max=100.0, normalize=True)
    p_b1 = TriStateParam("Block1_FFN.W_up", torch.randn((8, 8)) * 0.1, compressed=True)
    f_b1 = torch.linspace(0.0, 1e-8, 64).reshape(8, 8)
    oracle.on_domain_end([p_b1], [{"Block1_FFN.W_up": f_b1}])
    assert float(p_b1.lambda_f32().max().item()) > 1.0
