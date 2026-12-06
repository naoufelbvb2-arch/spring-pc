"""Exact Unified Free Energy functional F = F_data + U_spring for Vision MLPs."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from spring_pc.vision.layer import SpringPCLayer


@torch.no_grad()
def compute_f_data(
    epsilons: Sequence[Tensor],
    logits: Tensor,
    targets: Tensor,
    beta_ce: float,
) -> float:
    """Compute batch-averaged prediction error + cross-entropy energy ``F_data``."""
    batch_size = float(logits.shape[0])
    ce = float(F.cross_entropy(logits, targets.long(), reduction="mean").item())
    internal = 0.0
    for eps in epsilons:
        internal += 0.5 * float((eps * eps).sum().item()) / batch_size
    return beta_ce * ce + internal


@torch.no_grad()
def compute_u_spring(layers: Sequence[SpringPCLayer]) -> float:
    """Compute total elastic spring potential ``U_spring = 0.5 * sum Lambda * (W - W0)^2``."""
    total = 0.0
    for layer in layers:
        w = layer.weight_f32()
        w0 = layer.anchor_w_f32()
        lw = layer.lambda_w_f32()
        b = layer.bias_f32()
        b0 = layer.anchor_b_f32()
        lb = layer.lambda_b_f32()
        total += 0.5 * float((lw * (w - w0) * (w - w0)).sum().item())
        total += 0.5 * float((lb * (b - b0) * (b - b0)).sum().item())
    return total


@torch.no_grad()
def compute_unified_free_energy(
    layers: Sequence[SpringPCLayer],
    epsilons: Sequence[Tensor],
    logits: Tensor,
    targets: Tensor,
    beta_ce: float,
) -> float:
    """Compute exact total Unified Free Energy ``F = F_data + U_spring``."""
    return compute_f_data(epsilons, logits, targets, beta_ce) + compute_u_spring(layers)
