"""Unified Blackout Neurogenesis Controller & Awakening Event Telemetry (Vision + LM)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.utils.seeding import resolve_device


@dataclass
class AwakeningEvent:
    """Unified telemetry record for a neurogenesis wave (Vision MLP, LM FFN, or LM Readout)."""

    module_name: str
    step: int
    wave_idx: int
    num_awakened: int
    awake_after: int
    capacity: int
    active_count: float
    specialized_occupancy: float
    newborn_indices: tuple[int, ...]
    diversity_mean_cos: float = 0.0
    survived_count: int | None = None


class BlackoutNeurogenesisController:
    """Unified Guard-1 / Guard-2 (Blackout or Distress) / Guard-3 neurogenesis state machine.

    Owns one ``DendriticGateBank`` + pre-allocated dormant ``awake_mask`` + activity EMA
    for survival auditing, shared cleanly across Vision hidden layers, LM FFN blocks,
    and LM ReadoutBias pools.
    """

    @torch.no_grad()
    def __init__(
        self,
        module_name: str,
        capacity: int,
        key_dim: int,
        *,
        n_init: int,
        k_wake: int,
        bank: DendriticGateBank,
        blackout_k_min: float = 26.0,
        T_probe_blackout: int = 5,
        T_cool: int = 60,
        occ_threshold: float = 0.50,
        tau_occ: float = 0.25,
        gamma_dist: float = 1.60,
        lambda_s: float = 0.01,
        T_probe_distress: int = 20,
        blackout_only: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        if capacity < 1 or n_init < 1 or n_init > capacity:
            raise ValueError(f"Invalid capacity/n_init: capacity={capacity}, n_init={n_init}")
        self.module_name = module_name
        self.capacity = int(capacity)
        self.key_dim = int(key_dim)
        self.n_init = int(n_init)
        self.k_wake = int(k_wake)
        self.bank = bank
        self.blackout_k_min = float(blackout_k_min)
        self.T_probe_blackout = int(T_probe_blackout)
        self.T_cool = int(T_cool)
        self.occ_threshold = float(occ_threshold)
        self.tau_occ = float(tau_occ)
        self.gamma_dist = float(gamma_dist)
        self.lambda_s = float(lambda_s)
        self.T_probe_distress = int(T_probe_distress)
        self.blackout_only = bool(blackout_only)
        self.device = resolve_device(device)

        self.awake_mask: Tensor = torch.zeros(
            (self.capacity,), dtype=torch.float32, device=self.device
        )
        self.awake_mask[: self.n_init] = 1.0
        self.act_ema: Tensor = torch.zeros(
            (self.capacity,), dtype=torch.float32, device=self.device
        )

        # Guard 2a (optional dual-EMA distress for Vision ablations) + Guard 2b (Blackout)
        self._e_slow: float = 0.0
        self._e_slow_init: bool = False
        self._distress_streak: int = 0
        self._blackout_streak: int = 0
        self._last_wake_step: int = -10_000
        self._awake_count_cached: int = self.n_init
        self.events: list[AwakeningEvent] = []

    def can_possibly_wake(self, step: int) -> bool:
        """Pure-Python zero-sync pre-check: True only if dormant slots remain & cooldown elapsed."""
        return (self._awake_count_cached < self.capacity) and (
            (step - self._last_wake_step) >= self.T_cool
        )

    @property
    def awake_count(self) -> int:
        return int((self.awake_mask > 0.5).sum().item())

    @property
    def committed_count(self) -> int:
        return int((self.bank.committed & (self.awake_mask > 0.5)).sum().item())

    @property
    def dormant_indices(self) -> Tensor:
        return torch.nonzero(self.awake_mask < 0.5, as_tuple=False).squeeze(1)

    @property
    def has_dormant(self) -> bool:
        return int(self.dormant_indices.numel()) > 0

    @torch.no_grad()
    def specialized_occupancy(self) -> float:
        """Fraction of awake units that are committed OR imprinted (Invariant #46)."""
        awake_bool = self.awake_mask > 0.5
        if not bool(awake_bool.any().item()):
            return 0.0
        return float((self.bank.committed | self.bank.imprinted)[awake_bool].float().mean().item())

    @torch.no_grad()
    def update_activity_ema(self, mean_unit_activity: Tensor, alpha: float = 0.05) -> None:
        self.act_ema.mul_(1.0 - alpha).add_(alpha * mean_unit_activity.to(device=self.device))

    @torch.no_grad()
    def check_trigger(
        self,
        *,
        step: int,
        active_count: float,
        raw_occupancy: float | None = None,
        e_fast: float | None = None,
        upstream_blackout: bool = False,
    ) -> tuple[bool, float]:
        """Evaluate Guards 1, 2 (blackout / distress), and 3 (cooldown).

        Returns ``(should_wake, specialized_occupancy)``.
        """
        if not self.has_dormant:
            self._blackout_streak = 0
            self._distress_streak = 0
            return False, self.specialized_occupancy()

        spec_occ = self.specialized_occupancy()
        blackout_occ_ok = spec_occ >= self.occ_threshold
        distress_occ_ok = (
            raw_occupancy >= self.tau_occ if raw_occupancy is not None else blackout_occ_ok
        )

        # Guard 2b: Coverage-Driven Blackout Cascade (strict Specialized Occupancy Invariant #46)
        if blackout_occ_ok and (not upstream_blackout) and active_count < self.blackout_k_min:
            self._blackout_streak += 1
        else:
            self._blackout_streak = 0

        # Guard 2a: Dual-EMA Distress (only when blackout_only=False)
        distress_fired = False
        if not self.blackout_only and e_fast is not None:
            if not self._e_slow_init:
                self._e_slow = e_fast
                self._e_slow_init = True
            else:
                self._e_slow = (1.0 - self.lambda_s) * self._e_slow + self.lambda_s * e_fast
            if distress_occ_ok and self._e_slow > 1e-12 and e_fast > self.gamma_dist * self._e_slow:
                self._distress_streak += 1
            else:
                self._distress_streak = 0
            distress_fired = self._distress_streak >= self.T_probe_distress

        cooldown_ok = (step - self._last_wake_step) >= self.T_cool
        if cooldown_ok and (self._blackout_streak >= self.T_probe_blackout or distress_fired):
            self._blackout_streak = 0
            self._distress_streak = 0
            return True, spec_occ
        return False, spec_occ

    def record_wave(
        self,
        *,
        step: int,
        newborn_indices: list[int],
        active_count: float,
        specialized_occupancy: float,
        diversity_mean_cos: float = 0.0,
    ) -> AwakeningEvent:
        """Record a completed awakening wave and arm cooldown."""
        self._last_wake_step = step
        self._awake_count_cached = self.awake_count
        ev = AwakeningEvent(
            module_name=self.module_name,
            step=step,
            wave_idx=len(self.events) + 1,
            num_awakened=len(newborn_indices),
            awake_after=self.awake_count,
            capacity=self.capacity,
            active_count=active_count,
            specialized_occupancy=specialized_occupancy,
            newborn_indices=tuple(int(i) for i in newborn_indices),
            diversity_mean_cos=diversity_mean_cos,
        )
        self.events.append(ev)
        return ev

    @torch.no_grad()
    def finalize_survival_stats(self, threshold: float = 1e-4) -> tuple[int, int, float]:
        """Compute ``(total_survived, total_newborns, survival_pct)`` across all waves."""
        tot_nb = 0
        tot_sv = 0
        for ev in self.events:
            idx = torch.tensor(ev.newborn_indices, dtype=torch.long, device=self.device)
            sv = int((self.act_ema[idx] > threshold).sum().item())
            ev.survived_count = sv
            tot_nb += ev.num_awakened
            tot_sv += sv
        pct = 100.0 * float(tot_sv) / float(tot_nb) if tot_nb > 0 else 100.0
        return tot_sv, tot_nb, pct
