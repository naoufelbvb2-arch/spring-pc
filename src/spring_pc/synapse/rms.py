"""Unified bias-corrected zero-momentum Layerwise RMS (Active-Subspace & Active-Dendritic)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class RMSState:
    """Scalar bias-corrected RMS tracker for a single layer or parameter tensor."""

    v: float = 0.0
    step: int = 0
    v_tensor: Tensor | None = None
    step_tensor: Tensor | None = None


class LayerwiseRMS:
    """Zero-momentum scalar Layerwise RMS equalizer shared by Vision MLPs and Causal LMs."""

    def __init__(
        self,
        eta_w: float,
        rho_v: float,
        eps_v: float,
        eta_min: float,
        eta_max: float,
    ) -> None:
        if eta_w <= 0.0:
            raise ValueError(f"eta_w must be > 0, got {eta_w}")
        if not (0.0 <= rho_v < 1.0):
            raise ValueError(f"rho_v must be in [0, 1), got {rho_v}")
        if eps_v <= 0.0:
            raise ValueError(f"eps_v must be > 0, got {eps_v}")
        if eta_min <= 0.0 or eta_min > eta_max:
            raise ValueError(f"Require 0 < eta_min <= eta_max, got ({eta_min}, {eta_max})")

        self._eta_w = eta_w
        self._rho_v = rho_v
        self._eps_v = eps_v
        self._eta_min = eta_min
        self._eta_max = eta_max

    @property
    def eta_w(self) -> float:
        return self._eta_w

    @property
    def rho_v(self) -> float:
        return self._rho_v

    @property
    def eps_v(self) -> float:
        return self._eps_v

    @property
    def eta_min(self) -> float:
        return self._eta_min

    @property
    def eta_max(self) -> float:
        return self._eta_max

    @torch.no_grad()
    def current_eta(self, state: RMSState) -> float:
        """Return clipped ``eta_tilde`` from current ``(v, step)`` without mutating state."""
        if state.step <= 0:
            return float(min(self._eta_max, max(self._eta_min, self._eta_w)))
        bias_corr = 1.0 - (self._rho_v ** state.step)
        v_hat = state.v / bias_corr
        raw_eta = self._eta_w / (math.sqrt(max(v_hat, 0.0)) + self._eps_v)
        return float(min(self._eta_max, max(self._eta_min, raw_eta)))

    @torch.no_grad()
    def step(
        self,
        state: RMSState,
        g_W: Tensor,
        *,
        synapse_mask: Tensor | None = None,
        active_denom: float | None = None,
        skip_update: bool = False,
    ) -> float:
        """Update scalar RMS state over active/dendritic support and return ``eta_tilde``."""
        if skip_update:
            return self.current_eta(state)

        state.step += 1
        if active_denom is not None:
            if active_denom > 0.0:
                g_act = g_W * synapse_mask if synapse_mask is not None else g_W
                mean_sq_force = float((g_act * g_act).sum().item()) / float(active_denom)
            else:
                mean_sq_force = 0.0
        elif synapse_mask is None:
            mean_sq_force = float((g_W * g_W).mean().item())
        else:
            active_count = float(synapse_mask.sum().item())
            if active_count > 0.0:
                g_act = g_W * synapse_mask
                mean_sq_force = float((g_act * g_act).sum().item()) / active_count
            else:
                mean_sq_force = 0.0

        state.v = self._rho_v * state.v + (1.0 - self._rho_v) * mean_sq_force
        return self.current_eta(state)

    @torch.no_grad()
    def step_tensor(
        self,
        state: RMSState,
        g_W: Tensor,
        *,
        synapse_mask: Tensor | None = None,
        active_denom: Tensor | float | None = None,
        skip_update: Tensor | bool = False,
    ) -> Tensor:
        """Zero-Sync GPU RMS update returning a 0-D ``float32`` ``eta_eff`` tensor (0 .item()!)."""
        dev = g_W.device
        if state.v_tensor is None or state.v_tensor.device != dev:
            state.v_tensor = torch.tensor(state.v, dtype=torch.float32, device=dev)
        if state.step_tensor is None or state.step_tensor.device != dev:
            state.step_tensor = torch.tensor(float(state.step), dtype=torch.float32, device=dev)

        g_sq = g_W.to(dtype=torch.float32)
        g_sq = g_sq * g_sq
        if active_denom is not None:
            g_sum = (g_sq * synapse_mask).sum() if synapse_mask is not None else g_sq.sum()
            if isinstance(active_denom, Tensor):
                denom_t = active_denom.to(device=dev, dtype=torch.float32)
                mean_sq = torch.where(
                    denom_t > 0.0, g_sum / denom_t.clamp(min=1.0e-12), torch.zeros_like(g_sum)
                )
            else:
                mean_sq = (
                    g_sum / float(active_denom) if active_denom > 0.0 else torch.zeros_like(g_sum)
                )
        elif synapse_mask is None:
            mean_sq = g_sq.mean()
        else:
            cnt = synapse_mask.sum()
            mean_sq = torch.where(
                cnt > 0.0,
                (g_sq * synapse_mask).sum() / cnt.clamp(min=1.0),
                torch.zeros_like(cnt),
            )

        skip_t = (
            skip_update.to(device=dev, dtype=torch.bool)
            if isinstance(skip_update, Tensor)
            else torch.tensor(bool(skip_update), dtype=torch.bool, device=dev)
        )
        new_step = torch.where(skip_t, state.step_tensor, state.step_tensor + 1.0)
        new_v = torch.where(
            skip_t, state.v_tensor, self._rho_v * state.v_tensor + (1.0 - self._rho_v) * mean_sq
        )
        state.step_tensor.copy_(new_step)
        state.v_tensor.copy_(new_v)

        has_step = new_step > 0.5
        bias_corr = (1.0 - torch.pow(self._rho_v, new_step.clamp(min=1.0))).clamp(min=1.0e-12)
        v_hat = (new_v / bias_corr).clamp(min=0.0)
        raw_eta = self._eta_w / (torch.sqrt(v_hat) + self._eps_v)
        fallback_eta = torch.full_like(raw_eta, self._eta_w)
        eta_t = torch.where(has_step, raw_eta, fallback_eta)
        return eta_t.clamp(min=self._eta_min, max=self._eta_max)
