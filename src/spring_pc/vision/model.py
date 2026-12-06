"""SpringPCVision: Unified Phase 1 (v2.0) & Phase 2 (v3.0) Continual Vision MLP (zero autograd)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend, get_backend
from spring_pc.config.vision import VisionModelConfig, VisionPresetName
from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.imprinting import MLPSomaticImprint
from spring_pc.dendritic.neurogenesis import AwakeningEvent, BlackoutNeurogenesisController
from spring_pc.dendritic.rigidity import (
    compute_conservative_rigidity,
    compute_layer_occupancy,
    resolve_active_rf_top_k,
)
from spring_pc.dendritic.topk import FrozenMaskTopKHook
from spring_pc.plasticity.importance import LayerStepContext
from spring_pc.plasticity.maturity import DecayingPeakMaturityGate
from spring_pc.plasticity.policies import (
    AdaptiveKalmanPolicy,
    BaselinePolicy,
    VisionPlasticityPolicy,
)
from spring_pc.synapse.rms import LayerwiseRMS
from spring_pc.utils.seeding import make_generator, resolve_device
from spring_pc.vision.activations import ActivationFn, LinearActivation, build_activation
from spring_pc.vision.energy import compute_unified_free_energy
from spring_pc.vision.layer import SpringPCLayer
from spring_pc.vision.relaxation import RelaxationEngine


@dataclass
class VisionStepDiagnostics:
    """Per-step telemetry returned by ``SpringPCVision.train_step``."""

    free_energy_total: float
    energy_trace: list[float]
    maturity_gates: list[float]
    effective_etas: list[float]
    awakening_events: list[AwakeningEvent] = field(default_factory=list)
    awake_counts: list[int] = field(default_factory=list)


class SpringPCVision:
    """Zero-autograd Continual Vision MLP unifying Phase 1 (v2.0) and Phase 2 (v3.0).

    Supports both ``12.0 B/p`` fp32 (exact Phase 1/2 parity) and ``5.0 B/p`` compressed
    ``TriStateParam`` storage, ``FrozenMaskTopKHook`` (shared-feature regime), and
    ``DendriticGateBank`` + ``BlackoutNeurogenesisController`` + ``MLPSomaticImprint``
    (orthogonal domain-shift regime).
    """

    @torch.no_grad()
    def __init__(
        self,
        config: VisionModelConfig,
        *,
        policy: VisionPlasticityPolicy | None = None,
        seed: int = 42,
        device: torch.device | str = "auto",
        generator: torch.Generator | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(device)
        self.global_step: int = 0
        self._init_gen = generator if generator is not None else make_generator(seed, device="cpu")
        self._sr_gen = make_generator(seed + 99991, device="cpu")
        self._input_activation: ActivationFn = LinearActivation()
        self._frozen_weight_layers: set[int] = set()

        plast = config.plasticity
        dend = config.dendritic
        self.backend: SpringBackend = get_backend(plast.backend, device=self.device)
        if policy is not None:
            self.policy: VisionPlasticityPolicy = policy
        elif plast.enabled and plast.eta_lambda > 0.0:
            self.policy = AdaptiveKalmanPolicy(
                eta_lambda=plast.eta_lambda,
                lambda_max=plast.lambda_max,
                lambda_f=plast.lambda_f,
                lambda_p=plast.lambda_p,
                tau_m=plast.tau_m,
                tau_z0=plast.tau_z0,
                c_tau=plast.c_tau,
                kappa_floor=plast.kappa_floor,
                eps=plast.eps,
                strategy_name=plast.strategy,
                rho_w=plast.rho_w,
                relative_hidden_maturity_error=plast.relative_hidden_maturity_error,
                positive_support_zscore=plast.positive_support_zscore,
            )
        else:
            self.policy = BaselinePolicy()

        num_layers = config.num_layers
        num_hidden = max(0, num_layers - 1)

        # Resolve per-hidden-layer Active-RF Top-k_in
        if isinstance(dend.active_rf_top_k, tuple):
            self._top_k_in: list[int | None] = [
                int(dend.active_rf_top_k[i])
                if i < len(dend.active_rf_top_k)
                else int(dend.active_rf_top_k[-1])
                for i in range(num_hidden)
            ]
        elif isinstance(dend.active_rf_top_k, int):
            self._top_k_in = [int(dend.active_rf_top_k) for _ in range(num_hidden)]
        elif dend.enabled:
            self._top_k_in = list(
                resolve_active_rf_top_k(
                    config.dims,
                    config.topk_k_active,
                    l0_active_input_fraction=dend.l0_active_input_fraction,
                )
            )
        else:
            self._top_k_in = [None] * num_hidden

        # Optional Frozen-Mask Top-K (P2_TopK_Fix12)
        self.frozen_topk: FrozenMaskTopKHook | None = None
        if config.sparsity_mode == "frozen_topk" or config.topk_layers is not None:
            self.frozen_topk = FrozenMaskTopKHook(
                config.dims,
                config.topk_k_active,
                active_layers=config.topk_layers,
            )

        # Build unified DendriticGateBank & BlackoutNeurogenesisController per hidden layer
        gated_set = (
            frozenset(dend.gated_layers)
            if dend.gated_layers is not None
            else frozenset(range(num_hidden))
        )
        self.gate_banks: list[DendriticGateBank | None] = []
        self.neuro_controllers: list[BlackoutNeurogenesisController | None] = []
        for idx in range(num_hidden):
            d_in = int(config.dims[idx])
            d_out = int(config.dims[idx + 1])
            bank: DendriticGateBank | None = None
            if dend.enabled and idx in gated_set:
                tau_d_i = (
                    float(dend.tau_d[idx]) if idx < len(dend.tau_d) else float(dend.tau_d[-1])
                )
                bank = DendriticGateBank(
                    d_out,
                    d_in,
                    gamma_d=dend.gamma_d,
                    tau_d=tau_d_i,
                    eta_p=dend.eta_p,
                    tau_lock=dend.tau_lock,
                    adaptive_threshold=dend.adaptive_threshold,
                    tau_margin=dend.tau_margin,
                    tau_min=dend.tau_min,
                    tau_max=dend.tau_max,
                    tau_ema_alpha=dend.tau_ema_alpha,
                    tau_min_steps=dend.tau_min_steps,
                    device=self.device,
                )
            self.gate_banks.append(bank)

            ctrl: BlackoutNeurogenesisController | None = None
            if dend.neurogenesis_enabled:
                n_init = (
                    max(1, min(d_out, int(round(dend.alpha_init * d_out))))
                    if idx in gated_set
                    else d_out
                )
                kw = (
                    int(dend.k_wake[idx])
                    if isinstance(dend.k_wake, tuple) and idx < len(dend.k_wake)
                    else (
                        int(dend.k_wake[-1])
                        if isinstance(dend.k_wake, tuple)
                        else int(dend.k_wake)
                    )
                )
                kmin = (
                    float(dend.blackout_k_min[idx])
                    if isinstance(dend.blackout_k_min, tuple) and idx < len(dend.blackout_k_min)
                    else (
                        float(dend.blackout_k_min[-1])
                        if isinstance(dend.blackout_k_min, tuple)
                        else float(dend.blackout_k_min)
                    )
                )
                ctrl_bank = (
                    bank
                    if bank is not None
                    else DendriticGateBank(d_out, d_in, device=self.device)
                )
                ctrl = BlackoutNeurogenesisController(
                    module_name=f"L{idx}",
                    capacity=d_out,
                    key_dim=d_in,
                    n_init=n_init,
                    k_wake=kw,
                    bank=ctrl_bank,
                    blackout_k_min=kmin,
                    T_probe_blackout=dend.T_probe_blackout,
                    T_cool=dend.T_cool,
                    occ_threshold=dend.occ_threshold,
                    tau_occ=dend.tau_occ,
                    blackout_only=dend.blackout_only,
                    device=self.device,
                )
            self.neuro_controllers.append(ctrl)

        self._imprinter = MLPSomaticImprint(
            sigma_jit=dend.sigma_jit,
            target_mu=dend.imprint_target_mu,
            zero_mean=dend.zero_mean_imprinting,
        )

        # Build SpringPCLayers backed by unified TriStateParam
        self.layers: list[SpringPCLayer] = []
        base_act: ActivationFn | None = (
            build_activation(config.activation)
            if config.activation in ("linear", "silu", "tanh")
            else None
        )
        for idx in range(num_layers):
            is_output = idx == num_layers - 1
            if is_output:
                act: ActivationFn = LinearActivation()
            elif base_act is not None:
                act = base_act
            else:
                from spring_pc.ablations.activations import HSpActActivation, SymSpActActivation

                act = (
                    SymSpActActivation(config.dims[idx + 1], device=self.device)
                    if config.activation == "sym_spact"
                    else HSpActActivation(config.dims[idx + 1], device=self.device)
                )
            self.layers.append(
                SpringPCLayer(
                    layer_idx=idx,
                    in_dim=config.dims[idx],
                    out_dim=config.dims[idx + 1],
                    activation=act,
                    is_output=is_output,
                    weight_init_mode=config.weight_init_mode,
                    lambda_max=plast.lambda_max,
                    compressed=plast.compress_tri_state,
                    backend=plast.backend,
                    device=self.device,
                    generator=self._init_gen,
                    sr_generator=self._sr_gen,
                )
            )

        # Zero dormant rows/columns & apply exact sqrt(d_in / awake_in) fan-in rescale
        if dend.neurogenesis_enabled:
            self._initialize_dormant_weights()

        awake_masks: list[Tensor | None] = [
            ctrl.awake_mask if ctrl is not None else None for ctrl in self.neuro_controllers
        ]
        self.relaxation = RelaxationEngine(
            T_relax=config.T_relax,
            eta_x=config.eta_x,
            beta_ce=config.beta_ce,
            lambda_max=plast.lambda_max,
            frozen_topk=self.frozen_topk,
            gate_banks=self.gate_banks,
            awake_masks=awake_masks,
            top_k_in_per_layer=self._top_k_in,
            center_hidden_keys=dend.center_hidden_keys,
        )
        self.rms = LayerwiseRMS(
            eta_w=config.eta_w,
            rho_v=config.rho_v,
            eps_v=config.eps_v,
            eta_min=config.resolved_eta_min,
            eta_max=config.resolved_eta_max,
        )

    @classmethod
    def from_preset(
        cls,
        preset: VisionPresetName = "v3_dendritic",
        *,
        dims: tuple[int, ...] = (784, 256, 128, 10),
        compress_tri_state: bool = False,
        backend: str = "eager",
        seed: int = 42,
        device: torch.device | str = "auto",
    ) -> SpringPCVision:
        """Canonical Vision constructor (``v2_dense``, ``v3_topk``, ``v3_dendritic``)."""
        cfg = VisionModelConfig.from_preset(
            preset, dims=dims, compress_tri_state=compress_tri_state, backend=backend
        )
        return cls(cfg, seed=seed, device=device)

    @torch.no_grad()
    def _initialize_dormant_weights(self) -> None:
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            m_l = self._layer_awake_mask(idx)
            m_prev = self._layer_awake_mask(idx - 1) if idx > 0 else None
            active_in = float(m_prev.sum().item()) if m_prev is not None else float(layer.in_dim)
            if 0.0 < active_in < float(layer.in_dim):
                scale = (float(layer.in_dim) / active_in) ** 0.5
                layer.W_param.scale_and_sync_anchor(scale)
            if m_l is not None:
                dorm_out = torch.nonzero(m_l < 0.5, as_tuple=False).squeeze(1)
                layer.W_param.zero_slice(dim=0, indices=dorm_out)
                layer.b_param.zero_slice(dim=0, indices=dorm_out)
            if m_prev is not None:
                dorm_in = torch.nonzero(m_prev < 0.5, as_tuple=False).squeeze(1)
                layer.W_param.zero_slice(dim=1, indices=dorm_in)
            _ = num_layers

    def _layer_awake_mask(self, idx: int) -> Tensor | None:
        if idx < 0 or idx >= len(self.neuro_controllers):
            return None
        ctrl = self.neuro_controllers[idx]
        return ctrl.awake_mask if ctrl is not None else None

    def freeze_layer_weights(self, layer_idx: int) -> None:
        self._frozen_weight_layers.add(layer_idx)

    def total_parameter_count(self) -> int:
        return sum(layer.parameter_count() for layer in self.layers)

    @property
    def resident_bytes(self) -> int:
        return sum(layer.resident_bytes for layer in self.layers)

    @property
    def bytes_per_param(self) -> float:
        return float(self.resident_bytes) / float(max(1, self.total_parameter_count()))

    @property
    def bytes_per_trainable_param(self) -> float:
        return self.bytes_per_param

    @property
    def input_activation(self) -> ActivationFn:
        return self._input_activation

    def awake_counts(self) -> list[int]:
        return [
            ctrl.awake_count if ctrl is not None else self.layers[i].out_dim
            for i, ctrl in enumerate(self.neuro_controllers)
        ]

    @torch.no_grad()
    def predict_logits(self, x0: Tensor) -> Tensor:
        """Zero-Relaxation Exact Inference returning raw logits ``[B, d_L]``."""
        xs, _, _, _ = self.relaxation.forward_init(
            x0.to(device=self.device), self.layers, self._input_activation
        )
        return xs[-1]

    @torch.no_grad()
    def train_step(
        self,
        x0: Tensor,
        targets: Tensor,
        *,
        record_energy: bool = False,
    ) -> VisionStepDiagnostics:
        """Execute one strictly local Phase A + Phase B (+ dendritic neurogenesis) step."""
        self.global_step += 1
        x_dev = x0.to(device=self.device)
        y_dev = targets.to(device=self.device)
        relax_res = self.relaxation.relax(
            x_dev, y_dev, self.layers, self._input_activation, record_energy=record_energy
        )

        num_layers = len(self.layers)
        use_active_dend_rms = any(b is not None for b in self.gate_banks)
        eff_dend_acts: list[float | None] = []
        if use_active_dend_rms:
            for h_idx in range(num_layers - 1):
                if self.gate_banks[h_idx] is None:
                    eff_dend_acts.append(None)
                else:
                    d_h = self.relaxation.batch_gates.get(h_idx)
                    eff_dend_acts.append(
                        float((d_h > 1e-3).float().mean(dim=0).sum().item())
                        if d_h is not None
                        else float(self.layers[h_idx].out_dim)
                    )

        g_Ws: list[Tensor] = []
        g_bs: list[Tensor] = []
        delta_Ws: list[Tensor] = []
        delta_bs: list[Tensor] = []
        effective_etas: list[float] = []

        # Phase B1 & B2: Hebbian forces, Active-Dendritic RMS, masked Semi-Implicit update
        for idx, layer in enumerate(self.layers):
            m_l = self._layer_awake_mask(idx)
            m_prev = self._layer_awake_mask(idx - 1) if idx > 0 else None
            syn_mask: Tensor | None = None
            if m_l is not None or m_prev is not None:
                ml_eff = (
                    m_l
                    if m_l is not None
                    else torch.ones((layer.out_dim,), dtype=torch.float32, device=self.device)
                )
                mp_eff = (
                    m_prev
                    if m_prev is not None
                    else torch.ones((layer.in_dim,), dtype=torch.float32, device=self.device)
                )
                syn_mask = ml_eff.unsqueeze(1) * mp_eff.unsqueeze(0)

            g_W, g_b = layer.hebbian_force(relax_res.epsilons[idx], relax_res.hs[idx])
            if idx in self._frozen_weight_layers:
                eta_eff = 0.0
                delta_W = torch.zeros_like(g_W)
                delta_b = torch.zeros_like(g_b)
            else:
                active_denom: float | None = None
                skip_rms = False
                if use_active_dend_rms:
                    in_eff = eff_dend_acts[idx - 1] if idx > 0 else None
                    out_eff = eff_dend_acts[idx] if idx < num_layers - 1 else None
                    if in_eff is not None or out_eff is not None:
                        in_act = float(layer.in_dim) if in_eff is None else float(in_eff)
                        out_act = float(layer.out_dim) if out_eff is None else float(out_eff)
                        skip_rms = (out_eff is not None and out_eff < 1.0) or (
                            in_eff is not None and in_eff < 1.0
                        )
                        active_denom = out_act * in_act
                eta_eff = self.rms.step(
                    layer.rms_state,
                    g_W,
                    synapse_mask=syn_mask,
                    active_denom=active_denom,
                    skip_update=skip_rms,
                )
                delta_W, delta_b = layer.apply_semi_implicit_step(
                    g_W,
                    g_b,
                    eta_eff,
                    synapse_mask=syn_mask,
                    bias_mask=m_l,
                    generator=self._sr_gen,
                )
            g_Ws.append(g_W)
            g_bs.append(g_b)
            delta_Ws.append(delta_W)
            delta_bs.append(delta_b)
            effective_etas.append(eta_eff)

        # Phase B3: Local Bayesian Elastic consolidation
        contexts: list[LayerStepContext] = []
        for idx, layer in enumerate(self.layers):
            is_output = idx == num_layers - 1
            m_l = self._layer_awake_mask(idx)
            m_prev = self._layer_awake_mask(idx - 1) if idx > 0 else None
            m_next = self._layer_awake_mask(idx + 1) if idx + 1 < num_layers else None
            x_l = relax_res.xs[idx + 1]
            if is_output:
                phi_p: Tensor | None = None
                next_col_sq: Tensor | None = None
            else:
                phi_p = layer.activation_deriv(x_l)
                d_l = self.relaxation.batch_gates.get(idx)
                if d_l is not None:
                    phi_p = phi_p * d_l
                elif self.frozen_topk is not None and self.frozen_topk.is_layer_active(idx):
                    km = self.frozen_topk.get_batch_mask(idx)
                    if km is not None:
                        phi_p = phi_p * km
                elif m_l is not None:
                    phi_p = phi_p * m_l.unsqueeze(0)
                next_col_sq = self.layers[idx + 1].column_squared_norms(active_row_mask=m_next)
            contexts.append(
                LayerStepContext(
                    layer_idx=idx,
                    is_output=is_output,
                    beta_ce=self.config.beta_ce,
                    h_prev=relax_res.hs[idx],
                    x_l=x_l,
                    epsilon_l=relax_res.epsilons[idx],
                    g_W=g_Ws[idx],
                    g_b=g_bs[idx],
                    delta_W=delta_Ws[idx],
                    delta_b=delta_bs[idx],
                    eta_eff=effective_etas[idx],
                    phi_prime_l=phi_p,
                    next_col_sq_norm=next_col_sq,
                    active_mask=m_l,
                    prev_active_mask=m_prev,
                    mu_l=relax_res.mus[idx],
                )
            )

        gates = self.policy.on_step(self.layers, contexts)

        # Phase B4 & B5: Dendritic key updates + Blackout Neurogenesis Cascade
        events: list[AwakeningEvent] = []
        lmax = self.config.plasticity.lambda_max
        for idx in range(num_layers - 1):
            layer = self.layers[idx]
            m_l = self._layer_awake_mask(idx)
            m_prev = self._layer_awake_mask(idx - 1) if idx > 0 else None
            rig, _ = compute_conservative_rigidity(
                layer.lambda_w_f32(),
                layer.lambda_b_f32(),
                lmax,
                awake_mask=m_l,
                prev_awake_mask=m_prev,
                top_k_in=self._top_k_in[idx],
            )
            bank = self.gate_banks[idx]
            if bank is not None:
                u_hat = self.relaxation.batch_u_hat.get(idx)
                if u_hat is not None:
                    zero_c = (idx == 0) or self.config.dendritic.center_hidden_keys
                    bank.update_ema_and_keys(
                        u_hat,
                        self.relaxation.batch_sim.get(idx),
                        relax_res.hs[idx + 1].clamp(min=0.0),
                        rig,
                        awake_mask=m_l,
                        zero_center=zero_c,
                        key_mask=None if idx == 0 else m_prev,
                    )
                else:
                    bank.latch_committed(rig, awake_mask=m_l)

            ctrl = self.neuro_controllers[idx]
            if ctrl is not None:
                ctrl.update_activity_ema(relax_res.hs[idx + 1].abs().mean(dim=0))
                raw_occ = compute_layer_occupancy(rig, awake_mask=m_l)
                act_cnt = self.relaxation.last_active_counts.get(idx, float(ctrl.awake_count))
                # Upstream blackout guard for L1+
                upstream_blackout = False
                if idx > 0 and self.neuro_controllers[idx - 1] is not None:
                    prev_ctrl = self.neuro_controllers[idx - 1]
                    assert prev_ctrl is not None
                    prev_act = self.relaxation.last_active_counts.get(
                        idx - 1, float(prev_ctrl.awake_count)
                    )
                    upstream_blackout = prev_act < prev_ctrl.blackout_k_min

                should_wake, spec_occ = ctrl.check_trigger(
                    step=self.global_step,
                    active_count=act_cnt,
                    raw_occupancy=raw_occ,
                    e_fast=layer.maturity_state.e_fast,
                    upstream_blackout=upstream_blackout,
                )
                if should_wake:
                    dorm = ctrl.dormant_indices
                    k_req = min(ctrl.k_wake, int(dorm.numel()))
                    nb_list = [int(v) for v in dorm[:k_req].tolist()]
                    mp_eff = (
                        m_prev
                        if m_prev is not None
                        else torch.ones((layer.in_dim,), dtype=torch.float32, device=self.device)
                    )
                    if self.config.dendritic.init_mode == "random":
                        awakened, div_cos = self._imprinter.imprint_random(
                            W_in=layer.W_param,
                            b_in=layer.b_param,
                            W_out=self.layers[idx + 1].W_param,
                            newborn_indices=nb_list,
                            m_l=ctrl.awake_mask,
                            m_prev=mp_eff,
                            generator=self._init_gen,
                        )
                    else:
                        awakened, div_cos = self._imprinter.imprint(
                            W_in=layer.W_param,
                            b_in=layer.b_param,
                            W_out=self.layers[idx + 1].W_param,
                            bank=bank,
                            newborn_indices=nb_list,
                            h_prev=relax_res.hs[idx],
                            epsilon_l=relax_res.epsilons[idx],
                            m_l=ctrl.awake_mask,
                            m_prev=mp_eff,
                            u_hat=self.relaxation.batch_u_hat_imprint.get(idx),
                            layer_idx=idx,
                            center_hidden_keys=self.config.dendritic.center_hidden_keys,
                            generator=self._init_gen,
                        )
                    if awakened:
                        # Adjacent maturity reset so newborn layer & downstream learn before locking
                        DecayingPeakMaturityGate.reset_for_newborns(
                            layer.maturity_state, hard_reset=True
                        )
                        DecayingPeakMaturityGate.reset_for_newborns(
                            self.layers[idx + 1].maturity_state, hard_reset=True
                        )
                        events.append(
                            ctrl.record_wave(
                                step=self.global_step,
                                newborn_indices=awakened,
                                active_count=act_cnt,
                                specialized_occupancy=spec_occ,
                                diversity_mean_cos=div_cos,
                            )
                        )

        f_total = compute_unified_free_energy(
            self.layers, relax_res.epsilons, relax_res.xs[-1], y_dev, self.config.beta_ce
        )
        return VisionStepDiagnostics(
            free_energy_total=f_total,
            energy_trace=relax_res.energy_trace,
            maturity_gates=gates,
            effective_etas=effective_etas,
            awakening_events=events,
            awake_counts=self.awake_counts(),
        )

    @torch.no_grad()
    def on_epoch_end(self, epoch_idx: int) -> None:
        self.policy.on_epoch_end(self.layers, epoch_idx)

    @torch.no_grad()
    def on_task_end(
        self,
        eval_batches_fn: Callable[[], Iterable[tuple[Tensor, Tensor]]] | None = None,
    ) -> None:
        """Forward explicit task boundary hook ONLY to non-boundary-free policies (OracleEWC)."""
        if self.policy.is_task_boundary_free or eval_batches_fn is None:
            return

        def _ctx_iter() -> Iterable[list[LayerStepContext]]:
            for bx, by in eval_batches_fn():
                x_dev = bx.to(device=self.device)
                y_dev = by.to(device=self.device)
                res = self.relaxation.relax(x_dev, y_dev, self.layers, self._input_activation)
                ctxs: list[LayerStepContext] = []
                n_l = len(self.layers)
                for idx, layer in enumerate(self.layers):
                    is_out = idx == n_l - 1
                    g_W, g_b = layer.hebbian_force(res.epsilons[idx], res.hs[idx])
                    phi_p = None if is_out else layer.activation_deriv(res.xs[idx + 1])
                    nc = None if is_out else self.layers[idx + 1].column_squared_norms()
                    ctxs.append(
                        LayerStepContext(
                            layer_idx=idx,
                            is_output=is_out,
                            beta_ce=self.config.beta_ce,
                            h_prev=res.hs[idx],
                            x_l=res.xs[idx + 1],
                            epsilon_l=res.epsilons[idx],
                            g_W=g_W,
                            g_b=g_b,
                            delta_W=torch.zeros_like(g_W),
                            delta_b=torch.zeros_like(g_b),
                            eta_eff=0.0,
                            phi_prime_l=phi_p,
                            next_col_sq_norm=nc,
                        )
                    )
                yield ctxs

        self.policy.on_task_end(self.layers, _ctx_iter)
