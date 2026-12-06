"""Quarantined Phase 2 pilot sparse activations (H-SpAct & SymSpAct, zero autograd)."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


class HSpActActivation:
    """Phase 2 ablation: Homeostatic Smooth Sparse Activation (C^1 at u=0, rigidity-locked)."""

    def __init__(
        self,
        num_units: int,
        *,
        kappa: float = 10.0,
        init_theta: float = 0.0,
        theta_min: float = 0.0,
        theta_max: float = 1.5,
        k_active: int = 32,
        eta_theta: float = 0.01,
        lateral_kwta: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self._num_units = num_units
        self._kappa = kappa
        self._theta_min = theta_min
        self._theta_max = theta_max
        self._k_active = min(k_active, num_units)
        self._eta_theta = eta_theta
        self._lateral_kwta = lateral_kwta
        self._theta = torch.full(
            (num_units,), float(init_theta), dtype=dtype, device=torch.device(device)
        )
        self._lateral_tau: Tensor | None = None

    @property
    def name(self) -> str:
        return "hspact"

    @property
    def kappa(self) -> float:
        return self._kappa

    @property
    def theta(self) -> Tensor:
        return self._theta

    def effective_theta(self, x: Tensor) -> Tensor:
        if self._lateral_kwta and self._lateral_tau is not None:
            return self._lateral_tau.expand_as(x)
        return self._theta.unsqueeze(0).expand_as(x)

    @property
    def lateral_kwta(self) -> bool:
        return self._lateral_kwta

    @property
    def k_active(self) -> int:
        return self._k_active

    @property
    def lateral_tau(self) -> Tensor | None:
        return self._lateral_tau

    @torch.no_grad()
    def set_lateral_tau(self, tau: Tensor | None) -> None:
        self._lateral_tau = tau

    @torch.no_grad()
    def compute_lateral_tau(self, x: Tensor, active_mask: Tensor | None = None) -> Tensor:
        eff_x = (
            torch.where(active_mask.unsqueeze(0) > 0.5, x, torch.full_like(x, -1e9))
            if active_mask is not None
            else x
        )
        n_avail = int(active_mask.sum().item()) if active_mask is not None else self._num_units
        if n_avail <= self._k_active:
            return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
        top_vals, _ = torch.topk(eff_x, k=self._k_active + 1, dim=1, largest=True, sorted=True)
        return top_vals[:, self._k_active : self._k_active + 1].clamp(min=0.0)

    def _effective_shift(self, x: Tensor) -> Tensor:
        if self._lateral_kwta and self._lateral_tau is not None:
            return x - self._lateral_tau
        return x - self._theta.unsqueeze(0)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        u = self._effective_shift(x)
        pos = u > 0.0
        u_pos = torch.clamp(u, min=0.0)
        soft = F.softplus(self._kappa * u_pos) / self._kappa
        out = u_pos * (1.0 - torch.exp(-self._kappa * u_pos)) if self._kappa <= 0.0 else (
            u_pos * torch.tanh(self._kappa * u_pos)
        )
        _ = soft
        return torch.where(pos, out, torch.zeros_like(x))

    @torch.no_grad()
    def deriv(self, x: Tensor) -> Tensor:
        u = self._effective_shift(x)
        pos = u > 0.0
        u_pos = torch.clamp(u, min=0.0)
        ku = self._kappa * u_pos
        th = torch.tanh(ku)
        sech2 = 1.0 - th * th
        d = th + ku * sech2
        return torch.where(pos, d, torch.zeros_like(x))

    @torch.no_grad()
    def update_thresholds(
        self,
        h: Tensor,
        rigidity: Tensor,
        *,
        awake_mask: Tensor | None = None,
    ) -> Tensor:
        if self._lateral_kwta:
            return torch.zeros_like(self._theta)
        n_awake = (
            float(awake_mask.sum().item()) if awake_mask is not None else float(self._num_units)
        )
        target_rate = float(self._k_active) / max(1.0, n_awake)
        fire_rate = (h > 1e-4).to(dtype=h.dtype).mean(dim=0)
        flex = (1.0 - rigidity).clamp(min=0.0, max=1.0)
        delta = self._eta_theta * flex * (fire_rate - target_rate)
        if awake_mask is not None:
            delta = delta * awake_mask
        self._theta.add_(delta).clamp_(min=self._theta_min, max=self._theta_max)
        return delta


class SymSpActActivation:
    """Phase 2 ablation: Symmetric Odd C^1 Deadzone Sparse Activation (SymSpAct)."""

    def __init__(
        self,
        num_units: int,
        *,
        kappa: float = 10.0,
        init_theta: float = 0.0,
        theta_min: float = 0.0,
        theta_max: float = 1.5,
        k_active: int = 32,
        eta_theta: float = 0.01,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self._num_units = num_units
        self._kappa = kappa
        self._theta_min = theta_min
        self._theta_max = theta_max
        self._k_active = min(k_active, num_units)
        self._eta_theta = eta_theta
        self._theta = torch.full(
            (num_units,), float(init_theta), dtype=dtype, device=torch.device(device)
        )

    @property
    def name(self) -> str:
        return "sym_spact"

    @property
    def kappa(self) -> float:
        return self._kappa

    @property
    def theta(self) -> Tensor:
        return self._theta

    def effective_theta(self, x: Tensor) -> Tensor:
        return self._theta.unsqueeze(0).expand_as(x)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        r = torch.relu(x.abs() - self._theta.unsqueeze(0))
        return torch.sign(x) * r * torch.tanh(self._kappa * r)

    @torch.no_grad()
    def deriv(self, x: Tensor) -> Tensor:
        r = torch.relu(x.abs() - self._theta.unsqueeze(0))
        kr = self._kappa * r
        th = torch.tanh(kr)
        d = th + kr * (1.0 - th * th)
        return torch.where(r > 0.0, d, torch.zeros_like(x))

    @torch.no_grad()
    def update_thresholds(
        self,
        h: Tensor,
        rigidity: Tensor,
        *,
        awake_mask: Tensor | None = None,
    ) -> Tensor:
        n_awake = (
            float(awake_mask.sum().item()) if awake_mask is not None else float(self._num_units)
        )
        target_rate = float(self._k_active) / max(1.0, n_awake)
        fire_rate = (h.abs() > 1e-4).to(dtype=h.dtype).mean(dim=0)
        flex = (1.0 - rigidity).clamp(min=0.0, max=1.0)
        delta = self._eta_theta * flex * (fire_rate - target_rate)
        if awake_mask is not None:
            delta = delta * awake_mask
        self._theta.add_(delta).clamp_(min=self._theta_min, max=self._theta_max)
        return delta
