"""Analytical zero-autograd Vision activation functions (Linear, SiLU, Tanh)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch import Tensor


@runtime_checkable
class ActivationFn(Protocol):
    """Smooth local activation with exact analytical derivative (zero autograd)."""

    @property
    def name(self) -> str: ...
    def forward(self, x: Tensor) -> Tensor: ...
    def deriv(self, x: Tensor) -> Tensor: ...


class LinearActivation:
    @property
    def name(self) -> str:
        return "linear"

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return x

    @torch.no_grad()
    def deriv(self, x: Tensor) -> Tensor:
        return torch.ones_like(x)


class SiLUActivation:
    """Smooth non-saturating SiLU (x * sigmoid(x)) with closed-form derivative."""

    @property
    def name(self) -> str:
        return "silu"

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)

    @torch.no_grad()
    def deriv(self, x: Tensor) -> Tensor:
        sig = torch.sigmoid(x)
        return sig * (1.0 + x * (1.0 - sig))


class TanhActivation:
    """Analytical Tanh activation retained for v1.1 comparisons."""

    @property
    def name(self) -> str:
        return "tanh"

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(x)

    @torch.no_grad()
    def deriv(self, x: Tensor) -> Tensor:
        th = torch.tanh(x)
        return 1.0 - th * th


def build_activation(name: str) -> ActivationFn:
    if name == "linear":
        return LinearActivation()
    if name == "silu":
        return SiLUActivation()
    if name == "tanh":
        return TanhActivation()
    raise ValueError(f"Unsupported core activation: {name!r}")
