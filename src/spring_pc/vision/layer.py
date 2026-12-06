"""Vision SpringPCLayer backed by unified TriStateParam (supports both 12 B/p & 5 B/p!)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend
from spring_pc.config.vision import WeightInitMode
from spring_pc.plasticity.maturity import MaturityGateState
from spring_pc.synapse.rms import RMSState
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import resolve_device, sample_normal
from spring_pc.vision.activations import ActivationFn


class SpringPCLayer:
    """Dense/masked transition layer ``d_{l-1} -> d_l`` backed by unified ``TriStateParam``.

    Supports both ``float32`` (``12.0 B/p``, exact Phase 1/2 parity) and ``Compressed5Byte``
    (``5.0 B/p`` ``fp16`` + ``Log-uint8``) transparently via ``TriStateParam``.
    """

    @torch.no_grad()
    def __init__(
        self,
        layer_idx: int,
        in_dim: int,
        out_dim: int,
        activation: ActivationFn,
        *,
        is_output: bool = False,
        weight_init_mode: WeightInitMode = "kaiming_normal",
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
        sr_generator: torch.Generator | None = None,
    ) -> None:
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError(f"Layer dimensions must be positive, got ({in_dim}, {out_dim})")
        self._layer_idx = layer_idx
        self._in_dim = in_dim
        self._out_dim = out_dim
        self._activation = activation
        self._is_output = is_output

        if weight_init_mode == "kaiming_normal":
            gain = 1.0 if (is_output or activation.name == "tanh") else math.sqrt(2.0)
            std = gain / math.sqrt(float(in_dim))
        elif weight_init_mode == "xavier_normal":
            std = math.sqrt(2.0 / float(in_dim + out_dim))
        else:
            raise ValueError(f"Unsupported weight_init_mode: {weight_init_mode!r}")

        torch_device = resolve_device(device)
        w_init = sample_normal(
            (out_dim, in_dim),
            mean=0.0,
            std=std,
            dtype=dtype,
            device=torch_device,
            generator=generator,
        )
        b_init = torch.zeros((out_dim,), dtype=dtype, device=torch_device)

        self._W_param = TriStateParam(
            f"L{layer_idx}.W",
            w_init,
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self._b_param = TriStateParam(
            f"L{layer_idx}.b",
            b_init,
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self._rms_state = RMSState()
        self._maturity_state = MaturityGateState()

    @property
    def layer_idx(self) -> int:
        return self._layer_idx

    @property
    def in_dim(self) -> int:
        return self._in_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def is_output(self) -> bool:
        return self._is_output

    @property
    def activation(self) -> ActivationFn:
        return self._activation

    @property
    def W_param(self) -> TriStateParam:
        return self._W_param

    @property
    def b_param(self) -> TriStateParam:
        return self._b_param

    @property
    def rms_state(self) -> RMSState:
        return self._rms_state

    @property
    def maturity_state(self) -> MaturityGateState:
        return self._maturity_state

    @property
    def resident_bytes(self) -> int:
        return self._W_param.resident_bytes + self._b_param.resident_bytes

    def weight_f32(self) -> Tensor:
        return self._W_param.weight_f32()

    def anchor_w_f32(self) -> Tensor:
        return self._W_param.anchor_f32()

    def lambda_w_f32(self) -> Tensor:
        return self._W_param.lambda_f32()

    def bias_f32(self) -> Tensor:
        return self._b_param.weight_f32()

    def anchor_b_f32(self) -> Tensor:
        return self._b_param.anchor_f32()

    def lambda_b_f32(self) -> Tensor:
        return self._b_param.lambda_f32()

    @torch.no_grad()
    def predict(self, h_prev: Tensor, *, active_mask: Tensor | None = None) -> Tensor:
        mu = h_prev @ self.weight_f32().T + self.bias_f32().unsqueeze(0)
        if active_mask is not None:
            mask = active_mask.unsqueeze(0) if active_mask.ndim == 1 else active_mask
            mu = mu * mask
        return mu

    @torch.no_grad()
    def compute_error(
        self,
        x_l: Tensor,
        mu_l: Tensor,
        *,
        active_mask: Tensor | None = None,
    ) -> Tensor:
        eps = x_l - mu_l
        if active_mask is not None:
            mask = active_mask.unsqueeze(0) if active_mask.ndim == 1 else active_mask
            eps = eps * mask
        return eps

    @torch.no_grad()
    def activate(self, x_l: Tensor) -> Tensor:
        return self._activation.forward(x_l)

    @torch.no_grad()
    def activation_deriv(self, x_l: Tensor) -> Tensor:
        return self._activation.deriv(x_l)

    @torch.no_grad()
    def hebbian_force(self, epsilon_l: Tensor, h_prev: Tensor) -> tuple[Tensor, Tensor]:
        batch_size = float(epsilon_l.shape[0])
        return (epsilon_l.T @ h_prev) / batch_size, epsilon_l.mean(dim=0)

    @torch.no_grad()
    def apply_semi_implicit_step(
        self,
        g_W: Tensor,
        g_b: Tensor,
        eta_eff: float,
        *,
        synapse_mask: Tensor | None = None,
        bias_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        delta_W = self._W_param.apply_semi_implicit_step(
            g_W,
            eta_eff,
            spring_eta=eta_eff,
            freeze_at_ceiling=False,
            mask=synapse_mask,
            generator=generator,
        )
        delta_b = self._b_param.apply_semi_implicit_step(
            g_b,
            eta_eff,
            spring_eta=eta_eff,
            freeze_at_ceiling=False,
            mask=bias_mask,
            generator=generator,
        )
        return delta_W, delta_b

    @torch.no_grad()
    def column_squared_norms(self, *, active_row_mask: Tensor | None = None) -> Tensor:
        w = self.weight_f32()
        w_sq = w * w
        if active_row_mask is not None:
            w_sq = w_sq * active_row_mask.unsqueeze(1)
        return w_sq.sum(dim=0)

    def parameter_count(self) -> int:
        return self._W_param.numel + self._b_param.numel
