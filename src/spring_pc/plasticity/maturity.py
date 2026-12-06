"""Unified Decaying-Peak Maturity Gate (local, relative, and Global-CE neuromodulation)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class MaturityGateState:
    """Running decaying-peak error statistics for a single layer or sub-block."""

    e_fast: float = 0.0
    e_peak: float = 0.0
    initialized: bool = False
    last_gate: float = 0.0
    last_error_energy: float = 0.0


class DecayingPeakMaturityGate:
    """Task-boundary-free Decaying-Peak Maturity Gate shared across Vision & Language.

    Computes ``G_mat = clip((tau_m - e_fast / e_peak) / tau_m, 0, 1)`` identically for:
    - Active-subspace error energy ``||eps * m||_F^2 / (B * ||m||_1)`` (Phase 1 Vision)
    - Scale-invariant relative error ``||eps * m||_F^2 / (||mu * m||_F^2 + eps)`` (Phase 2 Vision)
    - Global scalar batch Cross-Entropy ``init_ce_nats`` (Phase 3 LM 3-factor neuromodulator)
    """

    def __init__(
        self,
        lambda_f: float = 0.05,
        lambda_p: float = 0.0005,
        tau_m: float = 0.70,
        eps: float = 1e-8,
        *,
        strict_peak_floor: bool = False,
    ) -> None:
        if not (0.0 < lambda_f <= 1.0):
            raise ValueError(f"lambda_f must be in (0, 1], got {lambda_f}")
        if not (0.0 <= lambda_p < 1.0):
            raise ValueError(f"lambda_p must be in [0, 1), got {lambda_p}")
        if not (0.0 < tau_m < 1.0):
            raise ValueError(f"tau_m must be in (0, 1), got {tau_m}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self._lambda_f = lambda_f
        self._lambda_p = lambda_p
        self._tau_m = tau_m
        self._eps = eps
        self._strict_peak_floor = strict_peak_floor

    @property
    def lambda_f(self) -> float:
        return self._lambda_f

    @property
    def lambda_p(self) -> float:
        return self._lambda_p

    @property
    def tau_m(self) -> float:
        return self._tau_m

    @property
    def eps(self) -> float:
        return self._eps

    @staticmethod
    @torch.no_grad()
    def error_energy(epsilon_l: Tensor, *, active_mask: Tensor | None = None) -> float:
        """Compute active-subspace error energy ``||eps * m||_F^2 / (B * ||m||_1)``."""
        if active_mask is None:
            return float((epsilon_l * epsilon_l).mean().item())
        n_awake = float(active_mask.sum().item())
        if n_awake <= 0.0:
            return 0.0
        eps_act = epsilon_l * active_mask.unsqueeze(0)
        return float((eps_act * eps_act).sum().item()) / float(epsilon_l.shape[0] * n_awake)

    @staticmethod
    @torch.no_grad()
    def relative_error_energy(
        epsilon_l: Tensor,
        mu_l: Tensor,
        *,
        active_mask: Tensor | None = None,
        eps: float = 1e-8,
    ) -> float:
        """Compute scale-invariant relative error ``||eps * m||_F^2 / (||mu * m||_F^2 + eps)``."""
        if active_mask is not None:
            m = active_mask.unsqueeze(0)
            eps_act = epsilon_l * m
            mu_act = mu_l * m
        else:
            eps_act = epsilon_l
            mu_act = mu_l
        num = float((eps_act * eps_act).sum().item())
        denom = float((mu_act * mu_act).sum().item()) + eps
        return num / denom

    @torch.no_grad()
    def update_from_energy(self, state: MaturityGateState, e_l: float) -> float:
        """Advance gate state from scalar local or global error energy ``e_l >= 0``."""
        e_val = max(0.0, float(e_l))
        state.last_error_energy = e_val
        if not state.initialized:
            state.e_fast = e_val
            state.e_peak = max(e_val, self._eps) if self._strict_peak_floor else e_val
            state.initialized = True
            state.last_gate = 0.0
            return 0.0

        state.e_fast = (1.0 - self._lambda_f) * state.e_fast + self._lambda_f * e_val
        decayed = (1.0 - self._lambda_p) * state.e_peak
        if self._strict_peak_floor:
            state.e_peak = max(state.e_fast, decayed, self._eps)
            ratio = state.e_fast / state.e_peak
            gate = max(0.0, min(1.0, (self._tau_m - ratio) / self._tau_m))
        else:
            state.e_peak = max(state.e_fast, decayed)
            if state.e_peak <= 0.0:
                state.last_gate = 0.0
                return 0.0
            ratio = state.e_fast / (self._tau_m * state.e_peak + self._eps)
            gate = max(0.0, min(1.0, 1.0 - ratio))
        state.last_gate = gate
        return gate

    @torch.no_grad()
    def update(
        self,
        state: MaturityGateState,
        epsilon_l: Tensor,
        *,
        active_mask: Tensor | None = None,
    ) -> float:
        return self.update_from_energy(
            state,
            self.error_energy(epsilon_l, active_mask=active_mask),
        )

    @torch.no_grad()
    def update_relative(
        self,
        state: MaturityGateState,
        epsilon_l: Tensor,
        mu_l: Tensor,
        *,
        active_mask: Tensor | None = None,
    ) -> float:
        return self.update_from_energy(
            state,
            self.relative_error_energy(epsilon_l, mu_l, active_mask=active_mask, eps=self._eps),
        )

    @staticmethod
    def reset_for_newborns(
        state: MaturityGateState,
        *,
        current_error: float | None = None,
        hard_reset: bool = False,
    ) -> None:
        """Close maturity gate on neurogenesis wave.

        - ``hard_reset=True`` (Vision Phase 2 adjacent reset): re-initializes tracker cold.
        - ``hard_reset=False`` (Phase 3 upward-only snap): snaps ``e_fast`` & ``e_peak`` up to
          ``current_error`` without ever lowering ``e_peak`` across domains.
        """
        if hard_reset:
            state.e_fast = 0.0
            state.e_peak = 0.0
            state.initialized = False
            state.last_gate = 0.0
            state.last_error_energy = 0.0
            return
        if current_error is not None:
            e_cur = max(0.0, float(current_error))
            state.e_fast = max(state.e_fast, e_cur)
        state.e_peak = max(state.e_peak, state.e_fast, 1e-8)
        state.last_gate = 0.0
