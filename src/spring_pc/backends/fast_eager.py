"""Level 1 Zero-Sync GPU Backend: zero per-tensor .item() stalls, on-device RNG & G_mat-Skip."""

from __future__ import annotations

import math

import torch
from torch import Tensor

_FP16_MAX: float = 65504.0


@torch.no_grad()
def _device_rand_like(ref: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Draw uniform ``[0, 1)`` directly on ``ref.device`` with ZERO CPU->GPU PCIe transfers."""
    if generator is not None and generator.device == ref.device:
        return torch.empty(ref.shape, dtype=torch.float32, device=ref.device).uniform_(
            0.0, 1.0, generator=generator
        )
    return torch.rand(ref.shape, dtype=torch.float32, device=ref.device)


@torch.no_grad()
def stochastic_round_fp16_nosync(
    x: Tensor, *, generator: torch.Generator | None = None
) -> Tensor:
    """Unbiased IEEE-754 ``float32 -> float16`` stochastic rounding with zero CPU sync/PCIe."""
    x32 = x.to(dtype=torch.float32).clamp(min=-_FP16_MAX, max=_FP16_MAX)
    y = x32.to(dtype=torch.float16)
    y32 = y.to(dtype=torch.float32)

    y_up = torch.nextafter(y, torch.full_like(y, float("inf")))
    y_dn = torch.nextafter(y, torch.full_like(y, float("-inf")))

    lo = torch.where(x32 < y32, y_dn, y)
    hi = torch.where(x32 > y32, y_up, y)

    lo32 = lo.to(dtype=torch.float32)
    hi32 = hi.to(dtype=torch.float32)
    span = hi32 - lo32
    p_hi = torch.where(span > 0.0, (x32 - lo32) / span.clamp(min=1.0e-30), torch.zeros_like(x32))
    u = _device_rand_like(x32, generator=generator)
    return torch.where(u < p_hi, hi, lo)


@torch.no_grad()
def log_dequantize_lambda_nosync(q: Tensor, lambda_max: float = 100.0) -> Tensor:
    """Branchless GPU decode of log-quantized ``uint8`` codes ``0..255`` -> ``float32``."""
    scale = math.log1p(lambda_max) / 255.0
    decoded = torch.expm1(q.to(dtype=torch.float32) * scale)
    decoded = torch.where(q == 0, torch.zeros_like(decoded), decoded)
    return torch.where(q == 255, torch.full_like(decoded, lambda_max), decoded)


@torch.no_grad()
def log_quantize_lambda_monotonic_sr_nosync(
    lam: Tensor,
    q_floor: Tensor,
    *,
    lambda_max: float = 100.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Branchless Fix #23 Monotonic Unbiased ``Log-uint8`` SR directly on ``lam.device``."""
    clamped = lam.to(dtype=torch.float32).clamp(min=0.0, max=lambda_max)
    inv_denom = 255.0 / math.log1p(lambda_max)
    q_cont = (torch.log1p(clamped) * inv_denom).clamp(min=0.0, max=255.0)
    q_low = torch.floor(q_cont)
    frac = (q_cont - q_low).clamp(min=0.0, max=1.0)
    u = _device_rand_like(q_cont, generator=generator)
    q_sr = (q_low.to(dtype=torch.int32) + (u < frac).to(dtype=torch.int32)).clamp(
        min=0, max=255
    ).to(dtype=torch.uint8)
    q_sr = torch.where(clamped <= 0.0, torch.zeros_like(q_sr), q_sr)
    q_sr = torch.where(clamped >= lambda_max, torch.full_like(q_sr, 255), q_sr)
    return torch.maximum(q_floor, q_sr)


@torch.no_grad()
def compute_zscore_delta_lambda_nosync(
    abs_g: Tensor,
    lam_f32: Tensor,
    *,
    g_mat_scale: float | Tensor,
    lambda_max: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
    mask: Tensor | None = None,
) -> Tensor:
    """Branchless zero-sync positive-support max-normalized Z-score + Capacity Brake (Fix #24A)."""
    if mask is not None:
        m_f = mask.to(device=abs_g.device, dtype=torch.float32)
        imp = abs_g * m_f
        pos_f = ((imp > 0.0) & (m_f > 0.5)).to(dtype=torch.float32)
        m_cnt = m_f.sum().clamp(min=1.0)
        fill_ratio = (lam_f32 * m_f).sum() / (m_cnt * lambda_max)
    else:
        m_f = None
        imp = abs_g
        pos_f = (imp > 0.0).to(dtype=torch.float32)
        fill_ratio = lam_f32.mean() / lambda_max

    tau_eff = tau_z0 + c_tau * fill_ratio
    max_val = imp.max()
    has_sig = (max_val > 1.0e-30).to(dtype=torch.float32)
    inv_max = has_sig / max_val.clamp(min=1.0e-30)

    imp_n = imp * inv_max
    n_pos = pos_f.sum().clamp(min=1.0)
    mu = (imp_n * pos_f).sum() / n_pos
    centered = (imp_n - mu) * pos_f
    var = (centered * centered).sum() / n_pos
    sigma = torch.sqrt(var + z_eps)

    z_all = (imp_n - mu) / (sigma + z_eps)
    excess = torch.relu(z_all - tau_eff) * has_sig
    if m_f is not None:
        excess = excess * m_f
    return excess * g_mat_scale


@torch.no_grad()
def compute_zscore_stats_tensor_nosync(
    g_W: Tensor,
    lam_f32: Tensor,
    *,
    lambda_max: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
    mask: Tensor | None = None,
) -> Tensor:
    """Compute packed 4-scalar GPU stats ``[inv_max_g, mu_pos, inv_sigma, tau_eff]`` (0 syncs)."""
    abs_g = g_W.to(dtype=torch.float32).abs()
    if mask is not None:
        m_f = mask.to(device=abs_g.device, dtype=torch.float32)
        imp = abs_g * m_f
        pos_f = ((imp > 0.0) & (m_f > 0.5)).to(dtype=torch.float32)
        m_cnt = m_f.sum().clamp(min=1.0)
        fill_ratio = (lam_f32 * m_f).sum() / (m_cnt * lambda_max)
    else:
        imp = abs_g
        pos_f = (imp > 0.0).to(dtype=torch.float32)
        fill_ratio = lam_f32.mean() / lambda_max

    tau_eff = tau_z0 + c_tau * fill_ratio
    max_val = imp.max()
    has_sig = (max_val > 1.0e-30).to(dtype=torch.float32)
    inv_max = has_sig / max_val.clamp(min=1.0e-30)

    imp_n = imp * inv_max
    n_pos = pos_f.sum().clamp(min=1.0)
    mu = (imp_n * pos_f).sum() / n_pos
    centered = (imp_n - mu) * pos_f
    var = (centered * centered).sum() / n_pos
    inv_sigma = has_sig / (torch.sqrt(var + z_eps) + z_eps)
    return torch.stack((inv_max, mu, inv_sigma, tau_eff))


class FastEagerBackend:
    """Zero-Sync branchless PyTorch backend eliminating all per-tensor GPU->CPU stalls."""

    @property
    def name(self) -> str:
        return "fast_eager"

    @property
    def is_zero_sync(self) -> bool:
        return True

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
        """Branchless zero-sync semi-implicit elastic update in ``float32``."""
        g_f = g_W.to(device=W.device, dtype=W.dtype)
        if (
            not freeze_at_ceiling
            and decoupled_decay == 0.0
            and not isinstance(eta_eff, Tensor)
            and spring_eta == eta_eff
        ):
            delta = (eta_eff * (g_f - Lam * (W - W0))) / (1.0 + eta_eff * Lam)
            if mask is not None:
                delta = delta * mask.to(device=W.device, dtype=W.dtype)
            W.add_(delta)
            return delta

        w_old = W.clone()
        denom = 1.0 + spring_eta * Lam
        w_base = w_old * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old
        w_new = (w_base + eta_eff * g_f + spring_eta * Lam * W0) / denom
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
        """Branchless zero-sync ceiling-clamped exact Kalman anchor fusion (0.0 ceiling drift)."""
        dl = delta_lambda.to(device=W.device, dtype=W.dtype).clamp(min=0.0)
        active = (Lam < lambda_max - 1e-6) & (dl > 0.0)
        if mask is not None:
            active = active & (mask.to(device=W.device) > 0.5)
        lam_new = (Lam + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
        eff_dl = lam_new - Lam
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
        """Zero-Sync semi-implicit stretch -> on-device unbiased IEEE-754 ``fp16`` SR."""
        w_old_f32 = W_fp16.to(dtype=torch.float32)
        w0_f32 = W0_fp16.to(dtype=torch.float32)
        lam_f32 = log_dequantize_lambda_nosync(Lambda_q, lambda_max=lambda_max)
        g_f32 = g_W.to(device=W_fp16.device, dtype=torch.float32)

        denom = 1.0 + spring_eta * lam_f32
        w_base = w_old_f32 * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old_f32
        w_cand_f32 = (w_base + eta_eff * g_f32 + spring_eta * lam_f32 * w0_f32) / denom
        w_cand_fp16 = stochastic_round_fp16_nosync(w_cand_f32, generator=generator)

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
        """Zero-Sync branchless Kalman fusion + on-device ``fp16`` & Monotonic ``Log-uint8`` SR."""
        dl = delta_lambda.to(device=W_fp16.device, dtype=torch.float32).clamp(min=0.0)
        active = (Lambda_q < 255) & (dl > 0.0)
        if mask is not None:
            active = active & (mask.to(device=W_fp16.device) > 0.5)

        lam_old = log_dequantize_lambda_nosync(Lambda_q, lambda_max=lambda_max)
        lam_new = (lam_old + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
        eff_dl = lam_new - lam_old
        denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
        alpha = torch.where(active & (lam_new > 0.0), eff_dl / denom, torch.zeros_like(lam_new))

        w_f32 = W_fp16.to(dtype=torch.float32)
        w0_f32 = W0_fp16.to(dtype=torch.float32)
        w0_cand_fp16 = stochastic_round_fp16_nosync(
            (1.0 - alpha) * w0_f32 + alpha * w_f32, generator=generator
        )
        W0_fp16.copy_(torch.where(active, w0_cand_fp16, W0_fp16))

        q_next = log_quantize_lambda_monotonic_sr_nosync(
            lam_new, Lambda_q, lambda_max=lambda_max, generator=generator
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
        """Zero-Sync combined semi-implicit stretch + exact ``G_mat == 0`` consolidation skip."""
        _ = (seed_w, seed_w0, seed_lam)
        w_old_f32 = W_fp16.to(dtype=torch.float32)
        w0_f32 = W0_fp16.to(dtype=torch.float32)
        lam_f32 = log_dequantize_lambda_nosync(Lambda_q, lambda_max=lambda_max)
        g_f32 = g_W.to(device=W_fp16.device, dtype=torch.float32)

        denom = 1.0 + spring_eta * lam_f32
        w_base = w_old_f32 * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old_f32
        w_cand_f32 = (w_base + eta_eff * g_f32 + spring_eta * lam_f32 * w0_f32) / denom
        w_cand_fp16 = stochastic_round_fp16_nosync(w_cand_f32, generator=generator)

        frozen = (
            (Lambda_q == 255)
            if freeze_at_ceiling
            else torch.zeros(W_fp16.shape, dtype=torch.bool, device=W_fp16.device)
        )
        if mask is not None:
            frozen = frozen | (mask.to(device=W_fp16.device) <= 0.5)
        W_fp16.copy_(torch.where(frozen, W_fp16, w_cand_fp16))

        # Exact G_mat == 0 skip: skips Z-score, Kalman W0 fusion, and Log-uint8 SR completely!
        if g_mat_scale <= 0.0:
            return

        dl = compute_zscore_delta_lambda_nosync(
            g_f32.abs(),
            lam_f32,
            g_mat_scale=g_mat_scale,
            lambda_max=lambda_max,
            tau_z0=tau_z0,
            c_tau=c_tau,
            z_eps=z_eps,
            mask=mask,
        )
        active = (Lambda_q < 255) & (dl > 0.0)
        if mask is not None:
            active = active & (mask.to(device=W_fp16.device) > 0.5)

        lam_new = (lam_f32 + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
        eff_dl = lam_new - lam_f32
        k_denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
        alpha = torch.where(active & (lam_new > 0.0), eff_dl / k_denom, torch.zeros_like(lam_new))

        w_new_f32 = W_fp16.to(dtype=torch.float32)
        w0_cand_fp16 = stochastic_round_fp16_nosync(
            (1.0 - alpha) * w0_f32 + alpha * w_new_f32, generator=generator
        )
        W0_fp16.copy_(torch.where(active, w0_cand_fp16, W0_fp16))

        q_next = log_quantize_lambda_monotonic_sr_nosync(
            lam_new, Lambda_q, lambda_max=lambda_max, generator=generator
        )
        Lambda_q.copy_(torch.where(active, q_next, Lambda_q))

    @torch.no_grad()
    def rmsnorm_forward(
        self,
        x: Tensor,
        gain: Tensor | None,
        *,
        eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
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
        dy = delta_y.to(device=x_hat.device, dtype=torch.float32)
        dy_g = dy * gain.to(device=x_hat.device, dtype=torch.float32) if gain is not None else dy
        dot_mean = (dy_g * x_hat).mean(dim=-1, keepdim=True)
        delta_x = inv_rms * (dy_g - x_hat * dot_mean)

        g_gain: Tensor | None = None
        if compute_gain_force and gain is not None:
            reduce_dims = tuple(range(dy.ndim - 1))
            count = float(max(1, dy.numel() // max(1, int(dy.shape[-1]))))
            g_gain = (dy * x_hat).sum(dim=reduce_dims) / count
        return delta_x, g_gain
