"""Level 3 Triton Backend (``triton`` & ``triton_compiled``) with clean CPU/Windows fallback."""

from __future__ import annotations

import torch
from torch import Tensor

from spring_pc.backends.fast_eager import FastEagerBackend
from spring_pc.backends.triton_kernels import TRITON_AVAILABLE, triton_tri_state_spring_step


class TritonBackend(FastEagerBackend):
    """Fused 5.0 B/param Triton Phase-B backend (optionally paired with compiled iPC sweeps).

    On CUDA hosts with Triton installed, executes ``fused_tri_state_spring_step_compressed``
    and ``semi_implicit_compressed`` via single-pass SRAM-register Triton kernels (exact
    ``0.000000`` ceiling drift, zero temporary RNG HBM allocations). On CPU or Windows hosts
    without Triton, transparently falls back to ``FastEagerBackend``.
    """

    def __init__(self, *, compiled_ipc: bool = False) -> None:
        self._compiled_ipc = bool(compiled_ipc)
        self._step_seed_counter: int = 0

    @property
    def name(self) -> str:
        return "triton_compiled" if self._compiled_ipc else "triton"

    @property
    def is_zero_sync(self) -> bool:
        return True

    @property
    def uses_compiled_ipc(self) -> bool:
        return self._compiled_ipc

    @property
    def triton_active(self) -> bool:
        return TRITON_AVAILABLE and torch.cuda.is_available()

    def _next_seeds(self) -> tuple[int, int, int]:
        self._step_seed_counter = (self._step_seed_counter + 1) & 0x3FFFFFFF
        base = self._step_seed_counter * 1000003
        return (base & 0x7FFFFFFF, (base + 373587883) & 0x7FFFFFFF, (base + 73856093) & 0x7FFFFFFF)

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
        if TRITON_AVAILABLE and W_fp16.is_cuda and W_fp16.is_contiguous():
            sw, sw0, slam = self._next_seeds()
            triton_tri_state_spring_step(
                W_fp16,
                W0_fp16,
                Lambda_q,
                g_W,
                eta_eff=eta_eff,
                spring_eta=spring_eta,
                lambda_max=lambda_max,
                decoupled_decay=decoupled_decay,
                freeze_at_ceiling=freeze_at_ceiling,
                g_mat_scale=0.0,
                mask=mask,
                seed_w=sw,
                seed_w0=sw0,
                seed_lam=slam,
            )
            return torch.empty((0,), dtype=torch.float32, device=W_fp16.device)
        return super().semi_implicit_compressed(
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
        if TRITON_AVAILABLE and W_fp16.is_cuda and W_fp16.is_contiguous():
            if seed_w == 0 and seed_w0 == 1 and seed_lam == 2:
                seed_w, seed_w0, seed_lam = self._next_seeds()
            triton_tri_state_spring_step(
                W_fp16,
                W0_fp16,
                Lambda_q,
                g_W,
                eta_eff=eta_eff,
                spring_eta=spring_eta,
                lambda_max=lambda_max,
                decoupled_decay=decoupled_decay,
                freeze_at_ceiling=freeze_at_ceiling,
                g_mat_scale=g_mat_scale,
                tau_z0=tau_z0,
                c_tau=c_tau,
                z_eps=z_eps,
                mask=mask,
                seed_w=seed_w,
                seed_w0=seed_w0,
                seed_lam=seed_lam,
            )
            return

        super().fused_tri_state_spring_step_compressed(
            W_fp16,
            W0_fp16,
            Lambda_q,
            g_W,
            eta_eff=eta_eff,
            spring_eta=spring_eta,
            lambda_max=lambda_max,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            g_mat_scale=g_mat_scale,
            tau_z0=tau_z0,
            c_tau=c_tau,
            z_eps=z_eps,
            mask=mask,
            seed_w=seed_w,
            seed_w0=seed_w0,
            seed_lam=seed_lam,
            generator=generator,
        )
