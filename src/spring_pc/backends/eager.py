"""Reference eager PyTorch backend (bit-exact IEEE-754 parity with Spring-PC v2.0-v4.0)."""

from __future__ import annotations

import torch
from torch import Tensor

from spring_pc.plasticity.zscore import NoiseFloorZScoreBrake
from spring_pc.synapse.quant import (
    log_dequantize_lambda,
    log_quantize_lambda_stochastic,
    stochastic_round_fp16,
)


class EagerBackend:
    """Bit-exact eager PyTorch implementation of ``SpringBackend`` (zero autograd)."""

    @property
    def name(self) -> str:
        return "eager"

    @property
    def is_zero_sync(self) -> bool:
        return False

    @property
    def uses_compiled_ipc(self) -> bool:
        return False

    @torch.no_grad()
    def semi_implicit_fp32(
        self,
        W: Tensor,
        W0: Tensor,
        Lam: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = False,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Unconditionally stable semi-implicit elastic update in ``float32``."""
        eta_f = float(eta_eff.item()) if isinstance(eta_eff, Tensor) else float(eta_eff)
        g_f = g_W.to(device=W.device, dtype=W.dtype)
        # Residual form for Phase 1/2 Vision (exact bit-parity with Eq. 14-15)
        if not freeze_at_ceiling and decoupled_decay == 0.0 and spring_eta == eta_f:
            delta = (eta_f * (g_f - Lam * (W - W0))) / (1.0 + eta_f * Lam)
            if mask is not None:
                delta = delta * mask.to(device=W.device, dtype=W.dtype)
            W.add_(delta)
            return delta

        # Phase 3 dimensionless spring form with optional decoupled weight decay & ceiling freeze
        w_old = W.clone()
        denom = 1.0 + spring_eta * Lam
        w_base = w_old * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old
        w_new = (w_base + eta_f * g_f + spring_eta * Lam * W0) / denom
        frozen = (
            (Lam >= lambda_max - 1e-6)
            if freeze_at_ceiling
            else torch.zeros(W.shape, dtype=torch.bool, device=W.device)
        )
        if mask is not None:
            frozen = frozen | (mask.to(device=W.device) <= 0.5)
        W.copy_(torch.where(frozen, w_old, w_new))
        return W - w_old

    @torch.no_grad()
    def kalman_consolidate_fp32(
        self,
        W: Tensor,
        W0: Tensor,
        Lam: Tensor,
        delta_lambda: Tensor,
        *,
        lambda_max: float,
        mask: Tensor | None = None,
    ) -> None:
        """Ceiling-clamped exact Kalman anchor fusion with ``0.000000`` ceiling drift."""
        dl = delta_lambda.to(device=W.device, dtype=W.dtype).clamp(min=0.0)
        ceiling = Lam >= lambda_max - 1e-6
        active = (~ceiling) & (dl > 0.0)
        if mask is not None:
            active = active & (mask.to(device=W.device) > 0.5)
        if not bool(active.any().item()):
            return
        lam_old = Lam
        lam_new = (lam_old + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
        eff_dl = lam_new - lam_old
        denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
        alpha = torch.where(active & (lam_new > 0.0), eff_dl / denom, torch.zeros_like(lam_new))
        w0_new = (1.0 - alpha) * W0 + alpha * W
        W0.copy_(torch.where(active, w0_new, W0))
        Lam.copy_(torch.where(active, lam_new, Lam))

    @torch.no_grad()
    def semi_implicit_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = True,
        mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Transient ``fp32`` semi-implicit step -> unbiased IEEE-754 ``fp16`` SR (5.0 B/p)."""
        eta_f = float(eta_eff.item()) if isinstance(eta_eff, Tensor) else float(eta_eff)
        w_old_f32 = W_fp16.to(dtype=torch.float32)
        if eta_f <= 0.0 and decoupled_decay <= 0.0 and spring_eta <= 0.0:
            return torch.zeros_like(w_old_f32)

        w0_f32 = W0_fp16.to(dtype=torch.float32)
        lam_f32 = log_dequantize_lambda(Lambda_q, lambda_max=lambda_max)
        g_f32 = g_W.to(device=W_fp16.device, dtype=torch.float32)

        denom = 1.0 + spring_eta * lam_f32
        w_base = w_old_f32 * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old_f32
        w_cand_f32 = (w_base + eta_f * g_f32 + spring_eta * lam_f32 * w0_f32) / denom
        w_cand_fp16 = stochastic_round_fp16(w_cand_f32, generator=generator)

        frozen = (
            (Lambda_q == 255)
            if freeze_at_ceiling
            else torch.zeros(W_fp16.shape, dtype=torch.bool, device=W_fp16.device)
        )
        if mask is not None:
            frozen = frozen | (mask.to(device=W_fp16.device) <= 0.5)
        W_fp16.copy_(torch.where(frozen, W_fp16, w_cand_fp16))
        return W_fp16.to(dtype=torch.float32) - w_old_f32

    @torch.no_grad()
    def kalman_consolidate_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        delta_lambda: Tensor,
        *,
        lambda_max: float,
        mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        """Exact Kalman fusion + ``fp16`` SR + Fix #23 Monotonic ``Log-uint8`` SR (0.0 drift)."""
        dl = delta_lambda.to(device=W_fp16.device, dtype=torch.float32).clamp(min=0.0)
        ceiling = Lambda_q == 255
        active = (~ceiling) & (dl > 0.0)
        if mask is not None:
            active = active & (mask.to(device=W_fp16.device) > 0.5)
        if not bool(active.any().item()):
            return

        lam_old = log_dequantize_lambda(Lambda_q, lambda_max=lambda_max)
        lam_new = (lam_old + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
        eff_dl = lam_new - lam_old
        denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
        alpha = torch.where(active & (lam_new > 0.0), eff_dl / denom, torch.zeros_like(lam_new))

        w_f32 = W_fp16.to(dtype=torch.float32)
        w0_f32 = W0_fp16.to(dtype=torch.float32)
        w0_cand_fp16 = stochastic_round_fp16(
            (1.0 - alpha) * w0_f32 + alpha * w_f32,
            generator=generator,
        )
        W0_fp16.copy_(torch.where(active, w0_cand_fp16, W0_fp16))

        q_next = log_quantize_lambda_stochastic(
            lam_new,
            lambda_max=lambda_max,
            q_floor=Lambda_q,
            generator=generator,
        )
        Lambda_q.copy_(torch.where(active, q_next, Lambda_q))

    @torch.no_grad()
    def fused_tri_state_spring_step_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = True,
        g_mat_scale: float = 0.0,
        tau_z0: float = 1.75,
        c_tau: float = 1.5,
        z_eps: float = 1.0e-12,
        mask: Tensor | None = None,
        seed_w: int = 0,
        seed_w0: int = 1,
        seed_lam: int = 2,
        generator: torch.Generator | None = None,
    ) -> None:
        """Reference eager composition of semi-implicit stretch + optional Kalman consolidation."""
        _ = (seed_w, seed_w0, seed_lam)
        self.semi_implicit_compressed(
            W_fp16,
            W0_fp16,
            Lambda_q,
            g_W,
            eta_eff=eta_eff,
            spring_eta=spring_eta,
            lambda_max=lambda_max,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            mask=mask,
            generator=generator,
        )
        if g_mat_scale <= 0.0:
            return
        brake = NoiseFloorZScoreBrake(
            tau_z0=tau_z0,
            c_tau=c_tau,
            kappa_floor=0.0,
            lambda_max=lambda_max,
            eta_lambda=1.0,
            eps=z_eps,
            positive_support=True,
            depth_invariant_max_norm=True,
            squash_tanh=False,
        )
        lam_f32 = log_dequantize_lambda(Lambda_q, lambda_max=lambda_max)
        dl = brake.compute_precision_increment(
            g_W.to(device=W_fp16.device, dtype=torch.float32).abs(),
            lam_f32,
            g_mat_scale,
            active_mask=mask,
        )
        self.kalman_consolidate_compressed(
            W_fp16,
            W0_fp16,
            Lambda_q,
            dl,
            lambda_max=lambda_max,
            mask=mask,
            generator=generator,
        )

    @torch.no_grad()
    def rmsnorm_forward(
        self,
        x: Tensor,
        gain: Tensor | None,
        *,
        eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact analytical RMSNorm forward returning ``(y, x_hat, inv_rms)``."""
        x32 = x.to(dtype=torch.float32)
        inv_rms = torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + eps)
        x_hat = x32 * inv_rms
        y = x_hat * gain.to(device=x32.device, dtype=torch.float32) if gain is not None else x_hat
        return y, x_hat, inv_rms

    @torch.no_grad()
    def rmsnorm_pullback(
        self,
        delta_y: Tensor,
        x_hat: Tensor,
        inv_rms: Tensor,
        gain: Tensor | None,
        *,
        compute_gain_force: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Exact analytical RMSNorm pullback returning ``(delta_x, g_gain)``."""
        dy = delta_y.to(device=x_hat.device, dtype=torch.float32)
        if gain is not None:
            g32 = gain.to(device=x_hat.device, dtype=torch.float32)
            dy_g = dy * g32
        else:
            dy_g = dy
        dot_mean = (dy_g * x_hat).mean(dim=-1, keepdim=True)
        delta_x = inv_rms * (dy_g - x_hat * dot_mean)

        g_gain: Tensor | None = None
        if compute_gain_force and gain is not None:
            reduce_dims = tuple(range(dy.ndim - 1))
            count = float(max(1, dy.numel() // max(1, int(dy.shape[-1]))))
            g_gain = (dy * x_hat).sum(dim=reduce_dims) / count
        return delta_x, g_gain
