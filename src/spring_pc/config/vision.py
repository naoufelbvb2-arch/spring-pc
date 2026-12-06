"""Composable Vision MLP model & experiment configuration dataclasses + presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from spring_pc.config.base import DendriticConfig, ElasticPlasticityConfig

VisionActivationType = Literal["silu", "tanh", "hspact", "sym_spact"]
InputNormType = Literal["zero_preserving", "standardize"]
WeightInitMode = Literal["kaiming_normal", "xavier_normal"]
VisionSparsityMode = Literal["none", "frozen_topk", "dendritic_gate", "hspact", "sym_spact"]
VisionBenchmarkName = Literal["permuted_mnist", "split_mnist", "split_fashion_mnist"]
VisionPresetName = Literal["v2_dense", "v3_topk", "v3_dendritic"]


@dataclass(frozen=True)
class VisionModelConfig:
    """Composable configuration for ``SpringPCVision`` (Phase 1 v2.0 + Phase 2 v3.0)."""

    dims: tuple[int, ...] = (784, 256, 128, 10)
    activation: VisionActivationType = "silu"
    input_norm: InputNormType = "zero_preserving"
    weight_init_mode: WeightInitMode = "kaiming_normal"
    T_relax: int = 15
    eta_x: float = 0.05
    beta_ce: float = 1.0
    eta_w: float = 0.002
    rho_v: float = 0.99
    eps_v: float = 1e-6
    eta_min: float | None = 0.0002
    eta_max: float | None = 100.0
    eta_min_ratio: float = 0.1
    eta_max_ratio: float = 5.0
    sparsity_mode: VisionSparsityMode = "none"
    topk_k_active: tuple[int, ...] = (64, 32)
    topk_layers: tuple[int, ...] | None = None
    plasticity: ElasticPlasticityConfig = field(default_factory=ElasticPlasticityConfig)
    dendritic: DendriticConfig = field(default_factory=DendriticConfig)

    @property
    def num_layers(self) -> int:
        return len(self.dims) - 1

    @property
    def resolved_eta_min(self) -> float:
        return self.eta_min if self.eta_min is not None else self.eta_min_ratio * self.eta_w

    @property
    def resolved_eta_max(self) -> float:
        return self.eta_max if self.eta_max is not None else self.eta_max_ratio * self.eta_w

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(
        cls,
        preset: VisionPresetName = "v3_dendritic",
        *,
        dims: tuple[int, ...] = (784, 256, 128, 10),
        compress_tri_state: bool = False,
        backend: str = "eager",
    ) -> VisionModelConfig:
        """Build a canonical Phase 1/2 Vision configuration by preset name."""
        from spring_pc.backends.base import BackendName

        b_name: BackendName = backend  # type: ignore[assignment]
        if preset == "v2_dense":
            return cls(
                dims=dims,
                sparsity_mode="none",
                plasticity=ElasticPlasticityConfig(
                    enabled=True,
                    eta_lambda=0.5,
                    lambda_max=100.0,
                    lambda_f=0.05,
                    lambda_p=0.0005,
                    tau_m=0.70,
                    tau_z0=1.0,
                    c_tau=1.5,
                    kappa_floor=0.15,
                    compress_tri_state=compress_tri_state,
                    backend=b_name,
                ),
            )
        if preset == "v3_topk":
            return cls(
                dims=dims,
                sparsity_mode="frozen_topk",
                topk_k_active=(64, 32),
                plasticity=ElasticPlasticityConfig(
                    enabled=True,
                    eta_lambda=0.5,
                    lambda_max=100.0,
                    relative_hidden_maturity_error=True,
                    positive_support_zscore=True,
                    compress_tri_state=compress_tri_state,
                    backend=b_name,
                ),
            )
        if preset == "v3_dendritic":
            return cls(
                dims=dims,
                sparsity_mode="dendritic_gate",
                plasticity=ElasticPlasticityConfig(
                    enabled=True,
                    eta_lambda=0.5,
                    lambda_max=100.0,
                    relative_hidden_maturity_error=True,
                    positive_support_zscore=True,
                    compress_tri_state=compress_tri_state,
                    backend=b_name,
                ),
                dendritic=DendriticConfig(
                    enabled=True,
                    neurogenesis_enabled=True,
                    init_mode="imprinting",
                    alpha_init=0.125,
                    k_wake=(24, 12),
                    gamma_d=8.0,
                    tau_d=(0.18, 0.25),
                    eta_p=0.05,
                    tau_lock=0.45,
                    adaptive_threshold=False,
                    active_rf_top_k=(157, 6),
                    blackout_k_min=(14.0, 9.0),
                    T_probe_blackout=5,
                    T_cool=235,
                    occ_threshold=0.50,
                    tau_occ=0.25,
                    blackout_only=True,
                    imprint_target_mu=1.0,
                    sigma_jit=0.05,
                    zero_mean_imprinting=True,
                ),
            )
        raise ValueError(f"Unknown Vision preset: {preset!r}")


@dataclass(frozen=True)
class VisionExperimentConfig:
    """Top-level canonical Vision continual benchmark YAML configuration."""

    name: str
    benchmark: VisionBenchmarkName = "permuted_mnist"
    num_tasks: int = 10
    epochs_per_task: int = 5
    batch_size: int = 128
    seeds: tuple[int, ...] = (42, 123, 456)
    variants: tuple[str, ...] = (
        "Model_A_Baseline",
        "P1_Dense_SpringPC",
        "Model_D_OracleEWC",
        "P2_TopK_Fix12",
        "P2_Dendritic_Full_32",
    )
    strategies: tuple[str, ...] = ()
    device: str = "auto"
    data_dir: str = "data"
    output_dir: str = "outputs/vision_benchmark"
    eval_masked_heads: bool = False
    model: VisionModelConfig = field(default_factory=VisionModelConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_floats(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, str):
            try:
                if any(c in v for c in ("e", "E")) and not v.isalpha():
                    out[k] = float(v)
                    continue
            except ValueError:
                pass
        out[k] = v
    return out


def load_vision_experiment_config(path: str | Path) -> VisionExperimentConfig:
    """Load a canonical Vision benchmark YAML into composable dataclasses."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model_raw = _coerce_floats(dict(raw.pop("model", {})))
    plast_raw = _coerce_floats(dict(model_raw.pop("plasticity", {})))
    dend_raw = _coerce_floats(dict(model_raw.pop("dendritic", {})))

    if "dims" in model_raw:
        model_raw["dims"] = tuple(int(d) for d in model_raw["dims"])
    if "topk_k_active" in model_raw:
        model_raw["topk_k_active"] = tuple(int(k) for k in model_raw["topk_k_active"])
    if "topk_layers" in model_raw and model_raw["topk_layers"] is not None:
        model_raw["topk_layers"] = tuple(int(i) for i in model_raw["topk_layers"])
    if "tau_d" in dend_raw:
        dend_raw["tau_d"] = tuple(float(t) for t in dend_raw["tau_d"])
    if "gated_layers" in dend_raw and dend_raw["gated_layers"] is not None:
        dend_raw["gated_layers"] = tuple(int(i) for i in dend_raw["gated_layers"])
    if isinstance(dend_raw.get("active_rf_top_k"), list):
        dend_raw["active_rf_top_k"] = tuple(int(k) for k in dend_raw["active_rf_top_k"])
    if isinstance(dend_raw.get("k_wake"), list):
        dend_raw["k_wake"] = tuple(int(k) for k in dend_raw["k_wake"])
    if isinstance(dend_raw.get("blackout_k_min"), list):
        dend_raw["blackout_k_min"] = tuple(float(k) for k in dend_raw["blackout_k_min"])
    if "seeds" in raw:
        raw["seeds"] = tuple(int(s) for s in raw["seeds"])
    if "variants" in raw:
        raw["variants"] = tuple(str(v) for v in raw["variants"])
    if "strategies" in raw:
        raw["strategies"] = tuple(str(s) for s in raw["strategies"])

    model_cfg = VisionModelConfig(
        plasticity=ElasticPlasticityConfig(**plast_raw),
        dendritic=DendriticConfig(**dend_raw),
        **model_raw,
    )
    return VisionExperimentConfig(model=model_cfg, **raw)
