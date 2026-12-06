"""Unified Active-RF Top-k_in Conservative Neuron Rigidity & Occupancy (Vision + LM)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def resolve_active_rf_top_k(
    dims: Sequence[int],
    k_active: Sequence[int],
    *,
    l0_active_input_fraction: float = 0.20,
) -> tuple[int, ...]:
    """Compute per-hidden-layer Active-RF Top-``k_in`` counts (Calibration Fix #10)."""
    num_hidden = max(0, len(dims) - 2)
    result: list[int] = []
    for idx in range(num_hidden):
        if idx == 0:
            k_in = max(1, min(int(dims[0]), int(round(l0_active_input_fraction * dims[0]))))
        else:
            prev_dim = int(dims[idx])
            k_prev = int(k_active[idx - 1]) if (idx - 1) < len(k_active) else max(1, prev_dim // 4)
            k_in = max(1, min(prev_dim, k_prev))
        result.append(k_in)
    return tuple(result)


@torch.no_grad()
def compute_conservative_rigidity(
    lambda_w: Tensor,
    lambda_b: Tensor | None,
    lambda_max: float,
    *,
    awake_mask: Tensor | None = None,
    prev_awake_mask: Tensor | None = None,
    top_k_in: int | None = None,
    use_mean: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute Active-RF Conservative Neuron Rigidity ``R_i in [0, 1]`` and ``f_i = 1 - R_i``.

    - ``use_mean=False`` (Vision MLP Eq. 3): RMS over stiffest ``top_k_in`` awake incoming weights
      combined with ``max(Lambda_b / Lambda_max, incoming_rms)``.
    - ``use_mean=True`` (LM FFN & Readout): mean over stiffest ``top_k_in`` incoming weights.
    """
    if lambda_max <= 0.0:
        raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
    if top_k_in is not None and top_k_in < 1:
        raise ValueError(f"top_k_in must be >= 1 when set, got {top_k_in}")

    if prev_awake_mask is not None:
        prev_bool = prev_awake_mask > 0.5
        n_prev = int(prev_bool.sum().item())
        if n_prev > 0:
            if top_k_in is not None:
                lw_awake = lambda_w[:, prev_bool]
                k_eff = min(top_k_in, n_prev)
                top_vals, _ = torch.topk(lw_awake, k=k_eff, dim=1, largest=True, sorted=True)
                incoming = (
                    top_vals.mean(dim=1)
                    if use_mean
                    else torch.sqrt((top_vals * top_vals).mean(dim=1))
                ) / lambda_max
            else:
                prev_m = prev_awake_mask.to(dtype=lambda_w.dtype)
                if use_mean:
                    incoming = (lambda_w * prev_m.unsqueeze(0)).sum(dim=1) / (
                        float(n_prev) * lambda_max
                    )
                else:
                    sq_sum = ((lambda_w * prev_m.unsqueeze(0)) ** 2).sum(dim=1)
                    incoming = torch.sqrt(sq_sum / float(n_prev)) / lambda_max
        else:
            incoming = torch.zeros(
                (lambda_w.shape[0],), dtype=lambda_w.dtype, device=lambda_w.device
            )
    else:
        if top_k_in is not None:
            k_eff = min(top_k_in, int(lambda_w.shape[1]))
            top_vals, _ = torch.topk(lambda_w, k=k_eff, dim=1, largest=True, sorted=True)
            incoming = (
                top_vals.mean(dim=1)
                if use_mean
                else torch.sqrt((top_vals * top_vals).mean(dim=1))
            ) / lambda_max
        else:
            incoming = (
                lambda_w.mean(dim=1)
                if use_mean
                else torch.sqrt((lambda_w * lambda_w).mean(dim=1))
            ) / lambda_max

    if lambda_b is not None:
        rigidity = torch.clamp(torch.maximum(lambda_b / lambda_max, incoming), min=0.0, max=1.0)
    else:
        rigidity = torch.clamp(incoming, min=0.0, max=1.0)

    flexibility = 1.0 - rigidity
    if awake_mask is not None:
        m = awake_mask.to(dtype=lambda_w.dtype)
        rigidity = rigidity * m
        flexibility = flexibility * m
    return rigidity, flexibility


@torch.no_grad()
def compute_layer_occupancy(
    rigidity: Tensor,
    awake_mask: Tensor | None = None,
) -> float:
    """Compute average awake neuron rigidity ``occ = mean_{i: m_i=1}(R_i)``."""
    if awake_mask is not None:
        active_bool = awake_mask > 0.5
        if not bool(active_bool.any().item()):
            return 0.0
        return float(rigidity[active_bool].mean().item())
    return float(rigidity.mean().item())
