"""Analytical Causal LM Head & Context-Routed DendriticReadoutAdapter (5.0 B/p, Zero-Shock)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend
from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.imprinting import ReadoutBiasImprint
from spring_pc.dendritic.neurogenesis import AwakeningEvent, BlackoutNeurogenesisController
from spring_pc.dendritic.rigidity import compute_conservative_rigidity
from spring_pc.lm.norms import AnalyticalRMSNorm, RMSNormCache
from spring_pc.synapse.tri_state import TriStateParam, init_linear_weight
from spring_pc.utils.seeding import resolve_device


@dataclass
class LMHeadCache:
    """Transient local cache for exact analytical LM Head pullback."""

    u: Tensor
    norm_cache: RMSNormCache
    logits: Tensor
    readout_gate: Tensor | None = None
    readout_param_name: str | None = None


class CausalLMHead:
    """Pre-RMSNorm linear Causal LM head with analytical Cross-Entropy output error."""

    def __init__(
        self,
        name: str,
        d_model: int,
        vocab_size: int,
        *,
        rms_norm_eps: float = 1.0e-5,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        sr_generator: torch.Generator | None = None,
    ) -> None:
        dev = resolve_device(device)
        self.name = name
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.device = dev

        self.norm = AnalyticalRMSNorm(
            f"{name}.norm",
            d_model,
            eps=rms_norm_eps,
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            device=dev,
            sr_generator=sr_generator,
        )
        self.W_lm = TriStateParam(
            f"{name}.W_lm",
            init_linear_weight(vocab_size, d_model, device=dev, generator=generator),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.b_lm = TriStateParam(
            f"{name}.b_lm",
            torch.zeros((vocab_size,), dtype=torch.float32, device=dev),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )

    @property
    def params(self) -> list[TriStateParam]:
        return [*self.norm.params, self.W_lm, self.b_lm]

    @torch.no_grad()
    def forward(
        self,
        x_top: Tensor,
        *,
        readout_gate: Tensor | None = None,
        readout_bias_param: TriStateParam | None = None,
    ) -> tuple[Tensor, LMHeadCache]:
        x = x_top.to(dtype=torch.float32)
        u, norm_cache = self.norm.forward(x)
        logits = u @ self.W_lm.weight_f32().T + self.b_lm.weight_f32()
        r_name: str | None = None
        if readout_gate is not None and readout_bias_param is not None:
            logits = logits + (readout_gate @ readout_bias_param.weight_f32())
            r_name = readout_bias_param.name
        return logits, LMHeadCache(
            u=u,
            norm_cache=norm_cache,
            logits=logits,
            readout_gate=readout_gate,
            readout_param_name=r_name,
        )

    @torch.no_grad()
    def output_error_and_loss_tensor(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        beta_ce: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Zero-Sync output error and 0-D cross-entropy tensor (0 ``.item()`` GPU stalls)."""
        target_ids = targets.to(device=self.device, dtype=torch.long)
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        y_idx = target_ids.unsqueeze(-1)
        ce_tensor = -log_probs.gather(-1, y_idx).mean()

        eps_out = -probs
        eps_out.scatter_(-1, y_idx, 1.0 - probs.gather(-1, y_idx))
        if beta_ce != 1.0:
            eps_out = eps_out * beta_ce
        return eps_out, ce_tensor

    @torch.no_grad()
    def output_error_and_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        beta_ce: float = 1.0,
    ) -> tuple[Tensor, float]:
        """Return ``(eps_out, ce_nats)`` deterministically on CPU and CUDA."""
        eps_out, ce_t = self.output_error_and_loss_tensor(logits, targets, beta_ce=beta_ce)
        return eps_out, float(ce_t.item())

    @torch.no_grad()
    def pullback(
        self,
        eps_out: Tensor,
        cache: LMHeadCache,
        *,
        compute_param_forces: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        eps = eps_out.to(dtype=torch.float32)
        bsz, seq_len, _ = eps.shape
        inv_bs = 1.0 / float(max(1, bsz * seq_len))

        forces: dict[str, Tensor] = {}
        if compute_param_forces:
            eps_2d = eps.reshape(-1, self.vocab_size)
            forces[self.W_lm.name] = (eps_2d.T @ cache.u.reshape(-1, self.d_model)) * inv_bs
            forces[self.b_lm.name] = eps_2d.sum(dim=0) * inv_bs
            if cache.readout_gate is not None and cache.readout_param_name is not None:
                g_2d = cache.readout_gate.reshape(-1, cache.readout_gate.shape[-1])
                forces[cache.readout_param_name] = (g_2d.T @ eps_2d) * inv_bs

        d_x_top, norm_forces = self.norm.pullback(
            eps @ self.W_lm.weight_f32(),
            cache.norm_cache,
            compute_param_forces=compute_param_forces,
        )
        forces.update(norm_forces)
        return d_x_top, forces


class DendriticReadoutAdapter:
    """Thin composition of ``DendriticGateBank`` + ``BlackoutNeurogenesisController`` + ``B_read``.

    Replaces the 462-LOC standalone ``DendriticReadoutBias`` with ~110 lines delegating all
    gate, EMA, commit-latch, and neurogenesis logic to the unified ``dendritic/`` engine!
    """

    def __init__(
        self,
        vocab_size: int,
        d_ctx: int = 128,
        *,
        n_slots: int = 16,
        n_init: int = 4,
        k_wake: int = 4,
        gamma_d: float = 12.0,
        tau_min: float = 0.25,
        tau_max: float = 0.90,
        tau_margin: float = 1.75,
        tau_ema_alpha: float = 0.05,
        tau_min_steps: int = 15,
        eta_p: float = 0.05,
        tau_lock: float = 0.22,
        blackout_k_min: float = 1.50,
        T_probe_blackout: int = 5,
        T_cool: int = 60,
        occ_threshold: float = 0.50,
        ctx_warmup_pos: int = 16,
        active_rf_top_k: int = 8,
        sigma_jit: float = 0.05,
        lambda_max: float = 100.0,
        compressed: bool = True,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        sr_generator: torch.Generator | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_ctx = d_ctx
        self.n_init = n_init
        self.ctx_warmup_pos = ctx_warmup_pos
        self.active_rf_top_k = active_rf_top_k
        self.lambda_max = lambda_max
        self.device = resolve_device(device)

        self.B_read = TriStateParam(
            "LM_Head.dendritic_b",
            torch.zeros((n_slots, vocab_size), dtype=torch.float32, device=self.device),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.bank = DendriticGateBank(
            n_slots,
            d_ctx,
            gamma_d=gamma_d,
            tau_d=tau_min,
            eta_p=eta_p,
            tau_lock=tau_lock,
            adaptive_threshold=True,
            tau_margin=tau_margin,
            tau_min=tau_min,
            tau_max=tau_max,
            tau_ema_alpha=tau_ema_alpha,
            tau_min_steps=tau_min_steps,
            device=self.device,
        )
        self.controller = BlackoutNeurogenesisController(
            module_name="LM_Head_Readout",
            capacity=n_slots,
            key_dim=d_ctx,
            n_init=n_init,
            k_wake=k_wake,
            bank=self.bank,
            blackout_k_min=blackout_k_min,
            T_probe_blackout=T_probe_blackout,
            T_cool=T_cool,
            occ_threshold=occ_threshold,
            blackout_only=True,
            device=self.device,
        )
        self._imprinter = ReadoutBiasImprint(sigma_jit=sigma_jit)
        self._batch_u_ctx: Tensor | None = None
        self._batch_sim: Tensor | None = None
        self._batch_g_raw: Tensor | None = None
        self._cached_rigidity: Tensor | None = None
        self._initial_slots_ready: bool = False
        self.last_eff_active_rms: float = float(n_init)
        self.last_active_t16: float = float(n_init)
        self.last_eff_active_rms_t: Tensor = torch.tensor(
            float(n_init), dtype=torch.float32, device=self.device
        )
        self.last_active_t16_t: Tensor = torch.tensor(
            float(n_init), dtype=torch.float32, device=self.device
        )

    def invalidate_rigidity_cache(self) -> None:
        """Invalidate cached Active-RF rigidity after consolidation or neurogenesis."""
        self._cached_rigidity = None

    @torch.no_grad()
    def compute_rigidity(self, *, use_cache: bool = False) -> Tensor:
        if use_cache and self._cached_rigidity is not None:
            return self._cached_rigidity
        rig, _ = compute_conservative_rigidity(
            self.B_read.lambda_f32(),
            None,
            self.lambda_max,
            awake_mask=self.controller.awake_mask,
            top_k_in=self.active_rf_top_k,
            use_mean=True,
        )
        self._cached_rigidity = rig
        return rig

    @torch.no_grad()
    def compute_batch_gate(self, u_ctx: Tensor, *, zero_sync: bool = False) -> Tensor:
        rig = self.compute_rigidity(use_cache=zero_sync)
        g_raw, sim = self.bank.compute_gate(
            u_ctx, rig, awake_mask=self.controller.awake_mask, zero_sync=zero_sync
        )
        self._batch_u_ctx = u_ctx.to(device=self.device, dtype=torch.float32)
        self._batch_sim = sim
        self._batch_g_raw = g_raw
        eff_t = (g_raw > 1e-3).float().mean(dim=(0, 1)).sum()
        s_len = int(g_raw.shape[1])
        t0 = self.ctx_warmup_pos if s_len > self.ctx_warmup_pos else 0
        act_t = g_raw[:, t0:, :].sum(dim=-1).mean()
        self.last_eff_active_rms_t.copy_(eff_t)
        self.last_active_t16_t.copy_(act_t)
        if not zero_sync:
            self.last_eff_active_rms = float(eff_t.item())
            self.last_active_t16 = float(act_t.item())
        return g_raw / float(self.n_init)

    @torch.no_grad()
    def param_mask(self) -> Tensor:
        ones_v = torch.ones((self.vocab_size,), dtype=torch.float32, device=self.device)
        return self.controller.awake_mask.unsqueeze(1) * ones_v.unsqueeze(0)

    @torch.no_grad()
    def post_step_update(
        self,
        eps_out: Tensor,
        step: int,
        *,
        generator: torch.Generator | None = None,
        zero_sync: bool = False,
        rigidity_changed: bool = True,
    ) -> AwakeningEvent | None:
        if self._batch_u_ctx is None or self._batch_sim is None or self._batch_g_raw is None:
            return None
        u_ctx, sim, g_raw = self._batch_u_ctx, self._batch_sim, self._batch_g_raw
        s_len = int(u_ctx.shape[1])
        t0 = self.ctx_warmup_pos if s_len > self.ctx_warmup_pos else 0

        u_flat = u_ctx[:, t0:, :].reshape(-1, self.d_ctx)
        sim_flat = sim[:, t0:, :].reshape(-1, self.bank.n_units)
        g_flat = g_raw[:, t0:, :].reshape(-1, self.bank.n_units)
        err_flat = torch.linalg.vector_norm(
            eps_out[:, t0:, :].reshape(-1, self.vocab_size), dim=1
        )
        self.controller.update_activity_ema(g_flat.mean(dim=0))
        if rigidity_changed:
            self.invalidate_rigidity_cache()
        rig = self.compute_rigidity(use_cache=zero_sync)

        # Step-1 centroid-anchored diverse initialization of initial awake slots
        if not self._initial_slots_ready:
            uninit_awake = (self.controller.awake_mask > 0.5) & (~self.bank.key_ready)
            if bool(uninit_awake.any().item()):
                uninit_idx = torch.nonzero(uninit_awake, as_tuple=False).squeeze(1)
                self._imprinter.initialize_uninit_slots(
                    bank=self.bank,
                    uninit_idx=uninit_idx,
                    ctx_pool=u_flat,
                    err_pool=err_flat,
                    generator=generator,
                )
                self.bank.latch_committed(
                    rig, awake_mask=self.controller.awake_mask, zero_sync=zero_sync
                )
                self._initial_slots_ready = True
                return None
            self._initial_slots_ready = True

        w_flat = g_flat * (err_flat.unsqueeze(1) + 1e-3)
        self.bank.update_ema_and_keys(
            u_flat,
            sim_flat,
            w_flat,
            rig,
            awake_mask=self.controller.awake_mask,
            zero_center=True,
            allow_centroid_init=False,
            zero_sync=zero_sync,
        )

        if zero_sync and not self.controller.can_possibly_wake(step):
            return None
        act_t16 = float(self.last_active_t16_t.item()) if zero_sync else self.last_active_t16
        should_wake, spec_occ = self.controller.check_trigger(
            step=step, active_count=act_t16
        )
        if should_wake:
            dorm = self.controller.dormant_indices
            newborns = dorm[: min(self.controller.k_wake, int(dorm.numel()))]
            awakened = self._imprinter.imprint(
                B_read=self.B_read,
                bank=self.bank,
                awake_mask=self.controller.awake_mask,
                act_ema=self.controller.act_ema,
                newborns=newborns,
                ctx_pool=u_flat,
                err_pool=err_flat,
                generator=generator,
            )
            if awakened:
                self.invalidate_rigidity_cache()
                return self.controller.record_wave(
                    step=step,
                    newborn_indices=awakened,
                    active_count=act_t16,
                    specialized_occupancy=spec_occ,
                )
        return None


def ce_nats_to_bpc(ce_nats: float) -> float:
    """Convert mean cross-entropy in nats to bits-per-character (BPC = nats / ln 2)."""
    return ce_nats / math.log(2.0)


def ce_nats_to_ppl(ce_nats: float) -> float:
    """Convert mean cross-entropy in nats to perplexity (exp(nats)), safely clamped."""
    return math.exp(min(ce_nats, 50.0))
