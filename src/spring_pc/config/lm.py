"""Composable Language Model (Spring-PC v4.0) config dataclasses, presets & YAML loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from spring_pc.config.base import DendriticConfig, ElasticPlasticityConfig, ReadoutConfig

LMPresetName = Literal["v4_ipc_compressed", "v4_dense", "v4_continual"]


@dataclass(frozen=True)
class TransformerArchConfig:
    """Causal Transformer structural geometry (Phase 4 BPE & depth scalable)."""

    vocab_size: int = 97
    seq_len: int = 64
    n_blocks: int = 2
    d_model: int = 128
    n_heads: int = 4
    d_ffn: int = 256
    rms_norm_eps: float = 1.0e-5
    use_qk_norm: bool = True
    use_fused_qkv: bool = False
    trainable_embeddings: bool = False
    orthonormal_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}")
        if self.seq_len < 1 or self.n_blocks < 1 or self.d_ffn < 1:
            raise ValueError("seq_len, n_blocks, and d_ffn must be >= 1")
        if self.d_model < 4 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be >= 4 and divisible by n_heads ({self.n_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class IPCEngineConfig:
    """Gauss-Seidel Top-Down iPC inference and Layerwise RMS optimizer parameters."""

    T_relax: int = 2
    eta_x: float = 0.02
    node_step_damping: bool = True
    beta_ce: float = 1.0
    eta_w: float = 0.002
    rho_v: float = 0.99
    eps_v: float = 1.0e-18
    eta_min: float = 1.0e-4
    eta_max: float = 1.0e12
    weight_decay: float = 0.01

    def __post_init__(self) -> None:
        if self.T_relax < 0:
            raise ValueError(f"T_relax must be >= 0, got {self.T_relax}")
        if self.eta_x <= 0.0 or self.beta_ce <= 0.0 or self.eta_w <= 0.0:
            raise ValueError("eta_x, beta_ce, and eta_w must be > 0")
        if not (0.0 < self.rho_v < 1.0):
            raise ValueError(f"rho_v must be in (0, 1), got {self.rho_v}")


@dataclass(frozen=True)
class LMModelConfig:
    """Composable configuration for ``SpringPCSeqLM`` (eliminates 61-field monolith)."""

    arch: TransformerArchConfig = field(default_factory=TransformerArchConfig)
    ipc: IPCEngineConfig = field(default_factory=IPCEngineConfig)
    plasticity: ElasticPlasticityConfig = field(
        default_factory=lambda: ElasticPlasticityConfig(
            enabled=False,
            eta_lambda=0.0,
            lambda_max=100.0,
            lambda_f=0.05,
            lambda_p=0.0001,
            tau_m=0.65,
            tau_z0=1.75,
            c_tau=1.5,
            kappa_floor=0.0,
            eps=1e-12,
            global_ce_maturity=True,
            lm_head_eta_lambda_mult=1.5,
            ewc_lambda=1.5,
            compress_tri_state=True,
        )
    )
    dendritic: DendriticConfig = field(
        default_factory=lambda: DendriticConfig(
            enabled=False,
            neurogenesis_enabled=False,
            alpha_init=0.25,
            k_wake=64,
            gamma_d=12.0,
            tau_min=0.25,
            tau_max=0.90,
            tau_margin=1.75,
            tau_ema_alpha=0.05,
            tau_min_steps=15,
            eta_p=0.05,
            tau_lock=0.22,
            active_rf_top_k=8,
            blackout_k_min=26.0,
            T_probe_blackout=5,
            T_cool=60,
            occ_threshold=0.50,
            imprint_target_mu=1.0,
            sigma_jit=0.05,
            d_ctx=128,
            ctx_alpha=0.04,
            ctx_mode="bilinear_bigram",
            ctx_warmup_pos=16,
        )
    )
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(
        cls,
        preset: LMPresetName = "v4_continual",
        *,
        vocab_size: int = 97,
        seq_len: int = 64,
        n_blocks: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        d_ffn: int = 256,
        backend: str = "eager",
        use_fused_qkv: bool = False,
    ) -> LMModelConfig:
        """Build a canonical frozen Phase 3 Milestone 2.1 / 3b model config by preset."""
        from spring_pc.backends.base import BackendName

        b_name: BackendName = backend  # type: ignore[assignment]
        arch = TransformerArchConfig(
            vocab_size=vocab_size,
            seq_len=seq_len,
            n_blocks=n_blocks,
            d_model=d_model,
            n_heads=n_heads,
            d_ffn=d_ffn,
            use_fused_qkv=use_fused_qkv,
        )
        ipc = IPCEngineConfig()
        if preset == "v4_ipc_compressed":
            return cls(
                arch=arch,
                ipc=ipc,
                plasticity=ElasticPlasticityConfig(
                    enabled=False,
                    eta_lambda=0.0,
                    lambda_max=100.0,
                    kappa_floor=0.0,
                    eps=1e-12,
                    compress_tri_state=True,
                    backend=b_name,
                ),
                dendritic=DendriticConfig(enabled=False),
                readout=ReadoutConfig(enabled=False),
            )
        if preset == "v4_dense":
            return cls(
                arch=arch,
                ipc=ipc,
                plasticity=ElasticPlasticityConfig(
                    enabled=True,
                    eta_lambda=0.55,
                    lambda_max=100.0,
                    lambda_f=0.05,
                    lambda_p=0.0001,
                    tau_m=0.65,
                    tau_z0=1.75,
                    c_tau=1.5,
                    kappa_floor=0.0,
                    eps=1e-12,
                    global_ce_maturity=True,
                    lm_head_eta_lambda_mult=1.5,
                    ewc_lambda=1.5,
                    compress_tri_state=True,
                    backend=b_name,
                ),
                dendritic=DendriticConfig(enabled=False),
                readout=ReadoutConfig(enabled=False),
            )
        if preset == "v4_continual":
            return cls(
                arch=arch,
                ipc=ipc,
                plasticity=ElasticPlasticityConfig(
                    enabled=True,
                    eta_lambda=0.55,
                    lambda_max=100.0,
                    lambda_f=0.05,
                    lambda_p=0.0001,
                    tau_m=0.65,
                    tau_z0=1.75,
                    c_tau=1.5,
                    kappa_floor=0.0,
                    eps=1e-12,
                    global_ce_maturity=True,
                    lm_head_eta_lambda_mult=1.5,
                    ewc_lambda=1.5,
                    compress_tri_state=True,
                    backend=b_name,
                ),
                dendritic=DendriticConfig(
                    enabled=True,
                    neurogenesis_enabled=True,
                    alpha_init=0.25,
                    k_wake=64,
                    gamma_d=12.0,
                    tau_min=0.25,
                    tau_max=0.90,
                    tau_margin=1.75,
                    tau_ema_alpha=0.05,
                    tau_min_steps=15,
                    eta_p=0.05,
                    tau_lock=0.22,
                    active_rf_top_k=8,
                    blackout_k_min=26.0,
                    T_probe_blackout=5,
                    T_cool=60,
                    occ_threshold=0.50,
                    imprint_target_mu=1.0,
                    sigma_jit=0.05,
                    d_ctx=128,
                    ctx_alpha=0.04,
                    ctx_mode="bilinear_bigram",
                    ctx_warmup_pos=16,
                ),
                readout=ReadoutConfig(
                    enabled=True,
                    n_slots=16,
                    n_init=4,
                    k_wake=4,
                    tau_margin=1.75,
                    blackout_k_min=1.50,
                    active_rf_top_k=8,
                ),
            )
        raise ValueError(f"Unknown LM preset: {preset!r}")


@dataclass(frozen=True)
class LMExperimentConfig:
    """Top-level configuration for Phase 3 single-domain (M2.1) & continual (M3b) LM runs."""

    name: str
    mode: Literal["single_domain", "continual_4dom"] = "continual_4dom"
    data_dir: str = "data/text"
    output_dir: str = "outputs/p3_m3b_continual_4dom"
    seeds: tuple[int, ...] = (42, 123, 456)
    device: str = "auto"
    batch_size: int = 16
    total_steps: int = 1500
    eval_every: int = 300
    eval_batches: int = 24
    val_fraction: float = 0.10
    prompt: str = "ROMEO:\n"
    gen_tokens: int = 160
    gen_temperature: float = 0.8
    bp_lr: float = 0.003
    bp_weight_decay: float = 0.01
    variants: tuple[str, ...] = (
        "Ref_Backprop_AdamW",
        "P3_Pure_iPC_Compressed",
        "P3_Spring_iPC_Dense",
        "P3_iPC_OracleEWC",
        "P3_Spring_iPC_DendriticFFN",
    )
    model: LMModelConfig = field(default_factory=LMModelConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_floats(d: dict[str, Any]) -> dict[str, Any]:
    """Automatically coerce YAML scientific-notation strings (e.g. '1e-5') to float."""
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


def load_lm_experiment_config(path: str | Path) -> LMExperimentConfig:
    """Load a nested Phase 3 LM YAML configuration into composable dataclasses."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model_raw = dict(raw.pop("model", {}))
    arch_raw = _coerce_floats(dict(model_raw.pop("arch", {})))
    ipc_raw = _coerce_floats(dict(model_raw.pop("ipc", {})))
    plast_raw = _coerce_floats(dict(model_raw.pop("plasticity", {})))
    dend_raw = _coerce_floats(dict(model_raw.pop("dendritic", {})))
    read_raw = _coerce_floats(dict(model_raw.pop("readout", {})))

    if "tau_d" in dend_raw:
        dend_raw["tau_d"] = tuple(float(t) for t in dend_raw["tau_d"])
    if isinstance(dend_raw.get("active_rf_top_k"), list):
        dend_raw["active_rf_top_k"] = tuple(int(k) for k in dend_raw["active_rf_top_k"])
    if "seeds" in raw:
        raw["seeds"] = tuple(int(s) for s in raw["seeds"])
    if "variants" in raw:
        raw["variants"] = tuple(str(v) for v in raw["variants"])

    model_cfg = LMModelConfig(
        arch=TransformerArchConfig(**arch_raw),
        ipc=IPCEngineConfig(**ipc_raw),
        plasticity=ElasticPlasticityConfig(**plast_raw),
        dendritic=DendriticConfig(**dend_raw),
        readout=ReadoutConfig(**read_raw),
    )
    return LMExperimentConfig(model=model_cfg, **raw)
