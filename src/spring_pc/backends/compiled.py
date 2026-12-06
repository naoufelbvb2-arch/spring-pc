"""Level 2 CompiledBackend: zero-graph-break ``torch.compile`` / CUDA Graphs for iPC & Phase B.

Splits Phase B into two static compiled graphs (``step_plastic_only`` when ``G_mat == 0`` vs.
``step_with_consolidation`` when ``G_mat > 0``) so maturity gating causes zero Dynamo
recompilations. Automatically falls back cleanly to ``FastEagerBackend`` on CPU/Windows hosts
where Inductor/Triton is unavailable.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from spring_pc.backends.base import is_inductor_available
from spring_pc.backends.fast_eager import (
    FastEagerBackend,
    compute_zscore_delta_lambda_nosync,
    log_dequantize_lambda_nosync,
    log_quantize_lambda_monotonic_sr_nosync,
    stochastic_round_fp16_nosync,
)


def mark_cudagraph_step_begin() -> None:
    """Signal CUDA-Graph step boundary so Inductor never overwrites live output buffers."""
    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None:
        fn = getattr(compiler_mod, "cudagraph_mark_step_begin", None)
        if callable(fn):
            fn()


def compile_if_supported(
    fn: Callable[..., Any],
    *,
    device: torch.device,
    mode: str = "reduce-overhead",
    fullgraph: bool = True,
) -> tuple[Callable[..., Any], bool]:
    """Wrap ``fn`` in ``torch.compile`` on CUDA+Inductor, else return ``(fn, False)``."""
    if device.type != "cuda" or not is_inductor_available():
        return fn, False
    try:
        compiled_fn: Callable[..., Any] = torch.compile(
            fn, mode=mode, fullgraph=fullgraph
        )
        return compiled_fn, True
    except Exception:
        try:
            compiled_fb: Callable[..., Any] = torch.compile(
                fn, mode="default", fullgraph=False
            )
            return compiled_fb, True
        except Exception:
            return fn, False


@torch.no_grad()
def _phase_b_plastic_only_impl(
    W_fp16: Tensor,
    W0_fp16: Tensor,
    Lambda_q: Tensor,
    g_W: Tensor,
    eta_eff: Tensor,
    spring_eta: float,
    lambda_max: float,
    decoupled_decay: float,
    freeze_at_ceiling: bool,
    mask: Tensor | None,
) -> None:
    """Static pure-tensor plastic-only Phase B step (G_mat == 0; zero recompilations)."""
    w_old_f32 = W_fp16.to(dtype=torch.float32)
    w0_f32 = W0_fp16.to(dtype=torch.float32)
    lam_f32 = log_dequantize_lambda_nosync(Lambda_q, lambda_max=lambda_max)
    g_f32 = g_W.to(dtype=torch.float32)

    denom = 1.0 + spring_eta * lam_f32
    w_base = w_old_f32 * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old_f32
    w_cand_f32 = (w_base + eta_eff * g_f32 + spring_eta * lam_f32 * w0_f32) / denom
    w_cand_fp16 = stochastic_round_fp16_nosync(w_cand_f32)

    if freeze_at_ceiling:
        frozen = Lambda_q == 255
    else:
        frozen = torch.zeros(W_fp16.shape, dtype=torch.bool, device=W_fp16.device)
    if mask is not None:
        frozen = frozen | (mask <= 0.5)
    W_fp16.copy_(torch.where(frozen, W_fp16, w_cand_fp16))


@torch.no_grad()
def _phase_b_with_consolidation_impl(
    W_fp16: Tensor,
    W0_fp16: Tensor,
    Lambda_q: Tensor,
    g_W: Tensor,
    eta_eff: Tensor,
    spring_eta: float,
    lambda_max: float,
    decoupled_decay: float,
    freeze_at_ceiling: bool,
    g_mat_scale: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
    mask: Tensor | None,
) -> None:
    """Static pure-tensor consolidated Phase B step (G_mat > 0; zero recompilations)."""
    w_old_f32 = W_fp16.to(dtype=torch.float32)
    w0_f32 = W0_fp16.to(dtype=torch.float32)
    lam_f32 = log_dequantize_lambda_nosync(Lambda_q, lambda_max=lambda_max)
    g_f32 = g_W.to(dtype=torch.float32)

    denom = 1.0 + spring_eta * lam_f32
    w_base = w_old_f32 * (1.0 - decoupled_decay) if decoupled_decay > 0.0 else w_old_f32
    w_cand_f32 = (w_base + eta_eff * g_f32 + spring_eta * lam_f32 * w0_f32) / denom
    w_cand_fp16 = stochastic_round_fp16_nosync(w_cand_f32)

    if freeze_at_ceiling:
        frozen = Lambda_q == 255
    else:
        frozen = torch.zeros(W_fp16.shape, dtype=torch.bool, device=W_fp16.device)
    if mask is not None:
        frozen = frozen | (mask <= 0.5)
    W_fp16.copy_(torch.where(frozen, W_fp16, w_cand_fp16))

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
        active = active & (mask > 0.5)

    lam_new = (lam_f32 + torch.where(active, dl, torch.zeros_like(dl))).clamp(max=lambda_max)
    eff_dl = lam_new - lam_f32
    k_denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
    alpha = torch.where(active & (lam_new > 0.0), eff_dl / k_denom, torch.zeros_like(lam_new))

    w_new_f32 = W_fp16.to(dtype=torch.float32)
    w0_cand_fp16 = stochastic_round_fp16_nosync((1.0 - alpha) * w0_f32 + alpha * w_new_f32)
    W0_fp16.copy_(torch.where(active, w0_cand_fp16, W0_fp16))

    q_next = log_quantize_lambda_monotonic_sr_nosync(lam_new, Lambda_q, lambda_max=lambda_max)
    Lambda_q.copy_(torch.where(active, q_next, Lambda_q))


class CompiledBackend(FastEagerBackend):
    """Zero-Sync ``torch.compile`` backend with dual static Phase B graphs (plastic vs. consol)."""

    def __init__(self) -> None:
        self._plastic_fn: Callable[..., Any] | None = None
        self._consol_fn: Callable[..., Any] | None = None
        self._is_compiled: bool = False

    @property
    def name(self) -> str:
        return "compiled"

    @property
    def is_zero_sync(self) -> bool:
        return True

    @property
    def uses_compiled_ipc(self) -> bool:
        return True

    @property
    def is_compiled(self) -> bool:
        return self._is_compiled

    def _ensure_compiled(self, device: torch.device) -> None:
        if self._plastic_fn is not None and self._consol_fn is not None:
            return
        self._plastic_fn, ok_p = compile_if_supported(
            _phase_b_plastic_only_impl, device=device, mode="default", fullgraph=False
        )
        self._consol_fn, ok_c = compile_if_supported(
            _phase_b_with_consolidation_impl, device=device, mode="default", fullgraph=False
        )
        self._is_compiled = ok_p and ok_c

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
        _ = (seed_w, seed_w0, seed_lam, generator)
        self._ensure_compiled(W_fp16.device)
        eta_t = (
            eta_eff.to(device=W_fp16.device, dtype=torch.float32)
            if isinstance(eta_eff, Tensor)
            else torch.tensor(float(eta_eff), dtype=torch.float32, device=W_fp16.device)
        )
        m_eff = mask.to(device=W_fp16.device, dtype=torch.float32) if mask is not None else None
        if g_mat_scale <= 0.0:
            assert self._plastic_fn is not None
            self._plastic_fn(
                W_fp16,
                W0_fp16,
                Lambda_q,
                g_W,
                eta_t,
                float(spring_eta),
                float(lambda_max),
                float(decoupled_decay),
                bool(freeze_at_ceiling),
                m_eff,
            )
            return
        assert self._consol_fn is not None
        self._consol_fn(
            W_fp16,
            W0_fp16,
            Lambda_q,
            g_W,
            eta_t,
            float(spring_eta),
            float(lambda_max),
            float(decoupled_decay),
            bool(freeze_at_ceiling),
            float(g_mat_scale),
            float(tau_z0),
            float(c_tau),
            float(z_eps),
            m_eff,
        )
