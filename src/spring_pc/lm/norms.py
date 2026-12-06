"""Analytical zero-autograd RMSNorm dispatched through SpringBackend."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend, get_backend
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import resolve_device


@dataclass
class RMSNormCache:
    """Cached forward intermediates for exact analytical RMSNorm pullback."""

    x_hat: Tensor
    inv_rms: Tensor


class AnalyticalRMSNorm:
    """Zero-autograd RMSNorm with exact analytical pullback and scale force."""

    def __init__(
        self,
        name: str,
        dim: int,
        *,
        eps: float = 1.0e-5,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        sr_generator: torch.Generator | None = None,
    ) -> None:
        self.name = name
        self.dim = dim
        self.eps = eps
        self.device = resolve_device(device)
        self._backend: SpringBackend = (
            get_backend(backend) if isinstance(backend, str) else backend
        )
        self.gain = TriStateParam(
            f"{name}.g",
            torch.ones((dim,), dtype=torch.float32, device=self.device),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=self._backend,
            sr_generator=sr_generator,
        )

    @property
    def params(self) -> list[TriStateParam]:
        return [self.gain]

    @torch.no_grad()
    def forward(self, x: Tensor) -> tuple[Tensor, RMSNormCache]:
        y, x_hat, inv_rms = self._backend.rmsnorm_forward(
            x.to(device=self.device, dtype=torch.float32),
            self.gain.weight_f32(),
            eps=self.eps,
        )
        return y, RMSNormCache(x_hat=x_hat, inv_rms=inv_rms)

    @torch.no_grad()
    def pullback(
        self,
        delta_y: Tensor,
        cache: RMSNormCache,
        *,
        compute_param_forces: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        delta_x, g_gain = self._backend.rmsnorm_pullback(
            delta_y,
            cache.x_hat,
            cache.inv_rms,
            self.gain.weight_f32(),
            compute_gain_force=compute_param_forces,
        )
        forces: dict[str, Tensor] = {self.gain.name: g_gain} if g_gain is not None else {}
        return delta_x, forces
