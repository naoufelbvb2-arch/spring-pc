"""Frozen-Mask Top-K sparse hook (canonical Phase 2 shared-feature 25% sparse regime)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


class FrozenMaskTopKHook:
    """Computes top-k per-sample activation mask at forward init and holds it frozen in Phase A."""

    def __init__(
        self,
        dims: Sequence[int],
        k_active: Sequence[int],
        *,
        freeze_step: int = 0,
        active_layers: Sequence[int] | None = None,
    ) -> None:
        if len(dims) < 3:
            raise ValueError(f"FrozenMaskTopKHook requires >= 1 hidden layer, got dims={dims}")
        num_hidden = len(dims) - 2
        self._num_hidden = num_hidden
        self._freeze_step = freeze_step
        self._active_layers: frozenset[int] = (
            frozenset(int(i) for i in active_layers if 0 <= int(i) < num_hidden)
            if active_layers is not None
            else frozenset(range(num_hidden))
        )
        self._k_active: list[int] = []
        for idx in range(num_hidden):
            d_l = int(dims[idx + 1])
            k_l = int(k_active[idx]) if idx < len(k_active) else int(k_active[-1])
            self._k_active.append(max(1, min(k_l, d_l)))
        self._cached_masks: dict[int, Tensor] = {}

    @property
    def freeze_step(self) -> int:
        return self._freeze_step

    def is_layer_active(self, layer_idx: int) -> bool:
        return layer_idx in self._active_layers

    def clear_batch_masks(self) -> None:
        self._cached_masks.clear()

    def get_batch_mask(self, layer_idx: int) -> Tensor | None:
        return self._cached_masks.get(layer_idx)

    @torch.no_grad()
    def compute_batch_mask(
        self,
        layer_idx: int,
        x_l: Tensor,
        *,
        awake_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute binary top-k mask ``[B, d_l]`` over awake units and cache for Phase A."""
        if layer_idx not in self._active_layers:
            return torch.ones_like(x_l)
        k_l = self._k_active[layer_idx]
        scores = x_l.abs()
        if awake_mask is not None:
            m_bool = awake_mask.to(device=x_l.device) > 0.5
            n_avail = int(m_bool.sum().item())
            if n_avail <= k_l:
                mask = m_bool.to(dtype=x_l.dtype).unsqueeze(0).expand_as(x_l).clone()
                self._cached_masks[layer_idx] = mask
                return mask
            scores = torch.where(m_bool.unsqueeze(0), scores, torch.full_like(scores, -1.0))

        _, top_idx = torch.topk(scores, k=k_l, dim=1, largest=True, sorted=False)
        mask = torch.zeros_like(x_l)
        mask.scatter_(1, top_idx, 1.0)
        self._cached_masks[layer_idx] = mask
        return mask
