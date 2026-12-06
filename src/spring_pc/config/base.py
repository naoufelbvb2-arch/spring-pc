"""Composable shared configuration dataclasses for Elastic Plasticity, Dendritic, and Readout."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from spring_pc.backends.base import BackendName
from spring_pc.dendritic.context import ContextMode
from spring_pc.plasticity.importance import ImportanceName


@dataclass(frozen=True)
class ElasticPlasticityConfig:
    """Shared Tri-State Bayesian Elastic consolidation parameters (Vision + LM)."""

    enabled: bool = True
    eta_lambda: float = 0.5
    lambda_max: float = 100.0
    lambda_f: float = 0.05
    lambda_p: float = 0.0005
    tau_m: float = 0.70
    tau_z0: float = 1.0
    c_tau: float = 1.5
    kappa_floor: float = 0.15
    eps: float = 1e-8
    strategy: ImportanceName = "local_curvature"
    rho_w: float = 0.99
    relative_hidden_maturity_error: bool = False
    positive_support_zscore: bool = False
    global_ce_maturity: bool = False
    lm_head_eta_lambda_mult: float = 1.0
    ewc_lambda: float = 20.0
    ewc_normalize: bool = True
    compress_tri_state: bool = False
    backend: BackendName = "eager"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DendriticConfig:
    """Composable Dendritic Cosine-Prototype Gating & Zero-Shock Neurogenesis parameters."""

    enabled: bool = False
    neurogenesis_enabled: bool = False
    init_mode: Literal["imprinting", "random"] = "imprinting"
    alpha_init: float = 0.25
    k_wake: int | tuple[int, ...] = 64
    gamma_d: float = 12.0
    tau_d: tuple[float, ...] = (0.18, 0.25)
    eta_p: float = 0.05
    tau_lock: float = 0.45
    adaptive_threshold: bool = True
    tau_margin: float = 1.75
    tau_min: float = 0.25
    tau_max: float = 0.90
    tau_ema_alpha: float = 0.05
    tau_min_steps: int = 15
    center_hidden_keys: bool = False
    gated_layers: tuple[int, ...] | None = None
    active_rf_top_k: tuple[int, ...] | int | None = None
    l0_active_input_fraction: float = 0.20
    blackout_k_min: float | tuple[float, ...] = 26.0
    T_probe_blackout: int = 5
    T_cool: int = 60
    occ_threshold: float = 0.50
    tau_occ: float = 0.25
    blackout_only: bool = True
    imprint_target_mu: float | None = 1.0
    sigma_jit: float = 0.05
    zero_mean_imprinting: bool = False
    # Causal-bigram context router parameters (used by Language models)
    d_ctx: int = 128
    ctx_alpha: float = 0.04
    ctx_mode: ContextMode = "bilinear_bigram"
    ctx_warmup_pos: int = 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReadoutConfig:
    """Context-Routed DendriticReadoutBias configuration (Fix #24B, 5.0 B/p; Phase 4 seam)."""

    enabled: bool = False
    n_slots: int = 16
    n_init: int = 4
    k_wake: int = 4
    tau_margin: float = 1.75
    blackout_k_min: float = 1.50
    active_rf_top_k: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
