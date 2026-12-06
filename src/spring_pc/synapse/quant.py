"""Asymmetric 5.0 B/param tri-state compression (fp16 W/W0 SR + Log-uint8 Lambda Monotonic SR)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.utils.seeding import resolve_device, sample_uniform

_FP16_MAX: float = 65504.0


@torch.no_grad()
def log_quantize_lambda(lam: Tensor, lambda_max: float = 100.0) -> Tensor:
    """Encode non-negative precision ``Lambda`` into log-spaced ``uint8`` codes ``0..255``."""
    if lambda_max <= 0.0:
        raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
    clamped = lam.to(dtype=torch.float32).clamp(min=0.0, max=lambda_max)
    denom = math.log1p(lambda_max)
    scaled = 255.0 * torch.log1p(clamped) / denom
    codes = torch.round(scaled).clamp(min=0.0, max=255.0).to(dtype=torch.uint8)
    codes = torch.where(clamped <= 0.0, torch.zeros_like(codes), codes)
    codes = torch.where(clamped >= lambda_max, torch.full_like(codes, 255), codes)
    return codes


@torch.no_grad()
def log_quantize_lambda_stochastic(
    lam: Tensor,
    lambda_max: float = 100.0,
    *,
    q_floor: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Monotonic unbiased stochastic rounding into log-spaced ``uint8`` codes (Fix #23)."""
    if lambda_max <= 0.0:
        raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
    clamped = lam.to(dtype=torch.float32).clamp(min=0.0, max=lambda_max)
    denom = math.log1p(lambda_max)
    q_cont = (255.0 * torch.log1p(clamped) / denom).clamp(min=0.0, max=255.0)

    q_low_f = torch.floor(q_cont)
    frac = (q_cont - q_low_f).clamp(min=0.0, max=1.0)
    u = sample_uniform(
        q_cont.shape,
        low=0.0,
        high=1.0,
        dtype=torch.float32,
        device=q_cont.device,
        generator=generator,
    )
    inc = (u < frac).to(dtype=torch.int32)
    q_sr = (q_low_f.to(dtype=torch.int32) + inc).clamp(min=0, max=255).to(dtype=torch.uint8)
    q_sr = torch.where(clamped <= 0.0, torch.zeros_like(q_sr), q_sr)
    q_sr = torch.where(clamped >= lambda_max, torch.full_like(q_sr, 255), q_sr)
    if q_floor is not None:
        q_sr = torch.maximum(q_floor.to(device=q_sr.device, dtype=torch.uint8), q_sr)
    return q_sr


@torch.no_grad()
def log_dequantize_lambda(
    q: Tensor,
    lambda_max: float = 100.0,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Decode log-quantized ``uint8`` codes ``0..255`` back to floating-point ``Lambda``."""
    if lambda_max <= 0.0:
        raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
    if q.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 codes, got {q.dtype}")
    scale = math.log1p(lambda_max) / 255.0
    decoded = torch.expm1(q.to(dtype=dtype) * scale)
    decoded = torch.where(q == 0, torch.zeros_like(decoded), decoded)
    decoded = torch.where(q == 255, torch.full_like(decoded, lambda_max), decoded)
    return decoded


@torch.no_grad()
def stochastic_round_fp16(
    x: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Unbiased IEEE-754 ``float32 -> float16`` stochastic rounding (``E[SR(x)] == x``)."""
    x32 = x.to(dtype=torch.float32).clamp(min=-_FP16_MAX, max=_FP16_MAX)
    y = x32.to(dtype=torch.float16)
    y32 = y.to(dtype=torch.float32)

    pos_inf = torch.full_like(y, float("inf"))
    neg_inf = torch.full_like(y, float("-inf"))
    y_up = torch.nextafter(y, pos_inf)
    y_dn = torch.nextafter(y, neg_inf)

    gt = x32 > y32
    lt = x32 < y32
    lo = torch.where(lt, y_dn, y)
    hi = torch.where(gt, y_up, y)

    lo32 = lo.to(dtype=torch.float32)
    hi32 = hi.to(dtype=torch.float32)
    span = hi32 - lo32
    safe_span = torch.where(span > 0.0, span, torch.ones_like(span))
    p_hi = torch.where(span > 0.0, (x32 - lo32) / safe_span, torch.zeros_like(x32))

    u = sample_uniform(
        x32.shape,
        low=0.0,
        high=1.0,
        dtype=torch.float32,
        device=x32.device,
        generator=generator,
    )
    return torch.where(u < p_hi, hi, lo)


@dataclass
class CompressedTriStateTensor:
    """Resident 5.0 B/param Spring-PC parameter container (``fp16`` W/W0 + ``uint8`` Lambda)."""

    W: Tensor
    W0: Tensor
    Lambda_q: Tensor
    lambda_max: float = 100.0

    def __post_init__(self) -> None:
        if self.W.dtype != torch.float16 or self.W0.dtype != torch.float16:
            raise TypeError(
                f"W and W0 must be float16, got {self.W.dtype} and {self.W0.dtype}"
            )
        if self.Lambda_q.dtype != torch.uint8:
            raise TypeError(f"Lambda_q must be uint8, got {self.Lambda_q.dtype}")
        if self.W.shape != self.W0.shape or self.W.shape != self.Lambda_q.shape:
            raise ValueError(
                f"Shape mismatch: W={tuple(self.W.shape)}, "
                f"W0={tuple(self.W0.shape)}, Lambda_q={tuple(self.Lambda_q.shape)}"
            )
        if self.W.requires_grad or self.W0.requires_grad or self.Lambda_q.requires_grad:
            raise ValueError("CompressedTriStateTensor buffers must have requires_grad=False")

    @classmethod
    @torch.no_grad()
    def from_float32(
        cls,
        W: Tensor,
        *,
        W0: Tensor | None = None,
        Lambda: Tensor | None = None,
        lambda_max: float = 100.0,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> CompressedTriStateTensor:
        """Construct a 5.0 B/param compressed tri-state container from ``float32`` tensors."""
        target_dev = resolve_device(device) if device is not None else W.device
        w_src = W.detach().to(device=target_dev, dtype=torch.float32)
        w_fp16 = stochastic_round_fp16(w_src, generator=generator)
        if W0 is None:
            w0_fp16 = w_fp16.clone()
        else:
            w0_fp16 = stochastic_round_fp16(
                W0.detach().to(device=target_dev, dtype=torch.float32),
                generator=generator,
            )
        if Lambda is None:
            lam_q = torch.zeros(w_fp16.shape, dtype=torch.uint8, device=target_dev)
        else:
            lam_q = log_quantize_lambda(
                Lambda.detach().to(device=target_dev, dtype=torch.float32),
                lambda_max=lambda_max,
            )
        return cls(W=w_fp16, W0=w0_fp16, Lambda_q=lam_q, lambda_max=lambda_max)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.W.shape)

    @property
    def numel(self) -> int:
        return int(self.W.numel())

    @property
    def device(self) -> torch.device:
        return self.W.device

    @property
    def resident_bytes(self) -> int:
        return (
            int(self.W.numel()) * self.W.element_size()
            + int(self.W0.numel()) * self.W0.element_size()
            + int(self.Lambda_q.numel()) * self.Lambda_q.element_size()
        )

    @property
    def bytes_per_param(self) -> float:
        return float(self.resident_bytes) / float(max(1, self.numel))

    @torch.no_grad()
    def ceiling_mask(self) -> Tensor:
        return self.Lambda_q == 255

    @torch.no_grad()
    def dequantize_W(self) -> Tensor:
        return self.W.to(dtype=torch.float32)

    @torch.no_grad()
    def dequantize_W0(self) -> Tensor:
        return self.W0.to(dtype=torch.float32)

    @torch.no_grad()
    def dequantize_Lambda(self) -> Tensor:
        return log_dequantize_lambda(self.Lambda_q, lambda_max=self.lambda_max)

    @torch.no_grad()
    def apply_semi_implicit_step(
        self,
        g_W: Tensor,
        eta_eff: float,
        *,
        spring_eta: float | None = None,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = True,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Apply semi-implicit elastic update via the registered eager backend."""
        from spring_pc.backends.base import get_backend

        s_eta = eta_eff if spring_eta is None else spring_eta
        return get_backend("eager").semi_implicit_compressed(
            self.W,
            self.W0,
            self.Lambda_q,
            g_W,
            eta_eff=eta_eff,
            spring_eta=s_eta,
            lambda_max=self.lambda_max,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            mask=mask,
            generator=generator,
        )

    @torch.no_grad()
    def apply_kalman_consolidation(
        self,
        delta_lambda: Tensor,
        *,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
    ) -> None:
        """Apply exact Bayesian Kalman anchor update with zero drift at ceiling (``q == 255``)."""
        from spring_pc.backends.base import get_backend

        get_backend("eager").kalman_consolidate_compressed(
            self.W,
            self.W0,
            self.Lambda_q,
            delta_lambda,
            lambda_max=self.lambda_max,
            mask=mask,
            generator=generator,
        )
