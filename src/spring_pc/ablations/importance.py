"""Quarantined Phase 1 importance strategy ablations (HookeanWork, LocalFisher, V1Participation)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.plasticity.importance import ImportanceScores, LayerStepContext


@dataclass
class _HookeanBuffers:
    work_W: Tensor
    work_b: Tensor
    force_ema_W: Tensor
    force_ema_b: Tensor
    force_sq_ema_W: Tensor
    force_sq_ema_b: Tensor


class HookeanWorkImportance:
    """Phase 1 ablation: Coherent Mechanical Work (Hookean Work) with rho_w^2 decay."""

    def __init__(self, rho_w: float = 0.99, eps: float = 1e-8) -> None:
        if not (0.0 <= rho_w < 1.0):
            raise ValueError(f"rho_w must be in [0, 1), got {rho_w}")
        self._rho_w = rho_w
        self._eps = eps
        self._buffers: dict[int, _HookeanBuffers] = {}

    @property
    def name(self) -> str:
        return "hookean_work"

    @torch.no_grad()
    def _get_or_init(self, ctx: LayerStepContext) -> _HookeanBuffers:
        buf = self._buffers.get(ctx.layer_idx)
        if buf is None:
            buf = _HookeanBuffers(
                work_W=torch.zeros_like(ctx.g_W),
                work_b=torch.zeros_like(ctx.g_b),
                force_ema_W=torch.zeros_like(ctx.g_W),
                force_ema_b=torch.zeros_like(ctx.g_b),
                force_sq_ema_W=torch.zeros_like(ctx.g_W),
                force_sq_ema_b=torch.zeros_like(ctx.g_b),
            )
            self._buffers[ctx.layer_idx] = buf
        return buf

    @torch.no_grad()
    def compute(self, ctx: LayerStepContext) -> ImportanceScores:
        buf = self._get_or_init(ctx)
        rho = self._rho_w
        one_m_rho = 1.0 - rho
        rho_sq = rho * rho

        inst_w = torch.relu(ctx.g_W * ctx.delta_W)
        inst_b = torch.relu(ctx.g_b * ctx.delta_b)
        buf.work_W.mul_(rho_sq).add_(inst_w)
        buf.work_b.mul_(rho_sq).add_(inst_b)

        buf.force_ema_W.mul_(rho).add_(ctx.g_W, alpha=one_m_rho)
        buf.force_ema_b.mul_(rho).add_(ctx.g_b, alpha=one_m_rho)
        buf.force_sq_ema_W.mul_(rho).add_(ctx.g_W * ctx.g_W, alpha=one_m_rho)
        buf.force_sq_ema_b.mul_(rho).add_(ctx.g_b * ctx.g_b, alpha=one_m_rho)

        coh_W = (buf.force_ema_W * buf.force_ema_W) / (buf.force_sq_ema_W + self._eps)
        coh_b = (buf.force_ema_b * buf.force_ema_b) / (buf.force_sq_ema_b + self._eps)
        return ImportanceScores(S_W=buf.work_W * coh_W, S_b=buf.work_b * coh_b)

    def reset(self) -> None:
        self._buffers.clear()


class LocalFisherImportance:
    """Phase 1 ablation: Local Empirical Fisher (squared local Hebbian force g^2)."""

    @property
    def name(self) -> str:
        return "local_ewc_fisher"

    @torch.no_grad()
    def compute(self, ctx: LayerStepContext) -> ImportanceScores:
        return ImportanceScores(S_W=ctx.g_W * ctx.g_W, S_b=ctx.g_b * ctx.g_b)

    def reset(self) -> None:
        return None


class V1ParticipationImportance:
    """Legacy v1.1 ablation: outer product of mean absolute pre/post activations."""

    @property
    def name(self) -> str:
        return "v11_participation"

    @torch.no_grad()
    def compute(self, ctx: LayerStepContext) -> ImportanceScores:
        mean_abs_x = ctx.x_l.abs().mean(dim=0)
        mean_abs_h = ctx.h_prev.abs().mean(dim=0)
        return ImportanceScores(S_W=torch.outer(mean_abs_x, mean_abs_h), S_b=mean_abs_x)

    def reset(self) -> None:
        return None
