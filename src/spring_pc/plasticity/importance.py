"""Canonical exact 2-layer local Gauss-Newton curvature importance & strategy registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
from torch import Tensor

ImportanceName = Literal[
    "local_curvature",
    "hookean_work",
    "local_ewc_fisher",
    "v11_participation",
    "v1_1_participation",
]


@dataclass(frozen=True)
class ImportanceScores:
    """Non-negative local importance tensors ``(S_W, S_b)`` for a single Vision layer."""

    S_W: Tensor
    S_b: Tensor


@dataclass(frozen=True)
class LayerStepContext:
    """Strictly local Phase B telemetry passed to importance strategies & plasticity policies."""

    layer_idx: int
    is_output: bool
    beta_ce: float
    h_prev: Tensor
    x_l: Tensor
    epsilon_l: Tensor
    g_W: Tensor
    g_b: Tensor
    delta_W: Tensor
    delta_b: Tensor
    eta_eff: float
    phi_prime_l: Tensor | None = None
    next_col_sq_norm: Tensor | None = None
    active_mask: Tensor | None = None
    prev_active_mask: Tensor | None = None
    mu_l: Tensor | None = None


@runtime_checkable
class ImportanceStrategy(Protocol):
    """Pluggable strictly local synaptic importance estimator."""

    @property
    def name(self) -> str: ...

    def compute(self, ctx: LayerStepContext) -> ImportanceScores: ...

    def reset(self) -> None: ...


class LocalCurvatureImportance:
    """Canonical exact 2-layer local Gauss-Newton diagonal curvature (Phase 1 & 2 Eq. 9)."""

    @property
    def name(self) -> str:
        return "local_curvature"

    @torch.no_grad()
    def compute(self, ctx: LayerStepContext) -> ImportanceScores:
        batch_size = float(ctx.x_l.shape[0])
        h_prev = ctx.h_prev
        if ctx.prev_active_mask is not None:
            h_prev = h_prev * ctx.prev_active_mask.unsqueeze(0)
        h_sq = h_prev * h_prev

        if ctx.is_output:
            probs = torch.softmax(ctx.x_l, dim=-1)
            p_var = probs * (1.0 - probs)
            scale = ctx.beta_ce / batch_size
            return ImportanceScores(
                S_W=scale * (p_var.T @ h_sq),
                S_b=ctx.beta_ce * p_var.mean(dim=0),
            )

        if ctx.phi_prime_l is None or ctx.next_col_sq_norm is None:
            raise ValueError(
                f"Hidden layer {ctx.layer_idx} requires phi_prime_l and next_col_sq_norm"
            )
        phi_p_sq = ctx.phi_prime_l * ctx.phi_prime_l
        if ctx.active_mask is not None:
            phi_p_sq = phi_p_sq * ctx.active_mask.unsqueeze(0)
        weighted = phi_p_sq * ctx.next_col_sq_norm.unsqueeze(0)
        return ImportanceScores(
            S_W=(weighted.T @ h_sq) / batch_size,
            S_b=weighted.mean(dim=0),
        )

    def reset(self) -> None:
        return None


def canonicalize_importance_name(name: str) -> str:
    if name == "v1_1_participation":
        return "v11_participation"
    return name


def build_importance_strategy(
    name: str = "local_curvature",
    *,
    rho_w: float = 0.99,
    eps: float = 1e-8,
) -> ImportanceStrategy:
    """Build canonical ``local_curvature`` or lazily load a quarantined Phase 1 ablation."""
    canon = canonicalize_importance_name(name)
    if canon == "local_curvature":
        return LocalCurvatureImportance()

    from spring_pc.ablations.importance import (
        HookeanWorkImportance,
        LocalFisherImportance,
        V1ParticipationImportance,
    )

    if canon == "hookean_work":
        return HookeanWorkImportance(rho_w=rho_w, eps=eps)
    if canon == "local_ewc_fisher":
        return LocalFisherImportance()
    if canon == "v11_participation":
        return V1ParticipationImportance()
    raise ValueError(f"Unknown importance strategy: {name!r}")
