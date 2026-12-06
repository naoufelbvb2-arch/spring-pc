"""Analytical zero-autograd Pre-RMSNorm Residual SiLU FFN with Dendritic Gate slot."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend
from spring_pc.lm.norms import AnalyticalRMSNorm, RMSNormCache
from spring_pc.synapse.tri_state import TriStateParam, init_linear_weight
from spring_pc.utils.seeding import resolve_device


@dataclass
class ResidualFFNCache:
    """Transient local cache for exact analytical FFN pullback."""

    u: Tensor
    norm_cache: RMSNormCache
    z: Tensor
    h: Tensor
    gate: Tensor | None


class ResidualFFN:
    """Pre-RMSNorm residual SiLU FFN sub-block with optional dendritic-gate plug-in slot."""

    def __init__(
        self,
        name: str,
        d_model: int,
        d_ffn: int,
        *,
        n_residual_subblocks: int = 4,
        rms_norm_eps: float = 1.0e-5,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        sr_generator: torch.Generator | None = None,
    ) -> None:
        dev = resolve_device(device)
        self.name = name
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.device = dev

        self.norm = AnalyticalRMSNorm(
            f"{name}.norm",
            d_model,
            eps=rms_norm_eps,
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            device=dev,
            sr_generator=sr_generator,
        )
        out_scale = 1.0 / math.sqrt(float(max(1, n_residual_subblocks)))
        self.W_up = TriStateParam(
            f"{name}.W_up",
            init_linear_weight(d_ffn, d_model, device=dev, generator=generator),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.b_up = TriStateParam(
            f"{name}.b_up",
            torch.zeros((d_ffn,), dtype=torch.float32, device=dev),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.W_down = TriStateParam(
            f"{name}.W_down",
            init_linear_weight(
                d_model, d_ffn, std_scale=out_scale, device=dev, generator=generator
            ),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.b_down = TriStateParam(
            f"{name}.b_down",
            torch.zeros((d_model,), dtype=torch.float32, device=dev),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )

    @property
    def params(self) -> list[TriStateParam]:
        return [*self.norm.params, self.W_up, self.b_up, self.W_down, self.b_down]

    @torch.no_grad()
    def forward(
        self,
        x_mid: Tensor,
        *,
        dendritic_gate: Tensor | None = None,
    ) -> tuple[Tensor, ResidualFFNCache]:
        x = x_mid.to(dtype=torch.float32)
        u, norm_cache = self.norm.forward(x)

        z = u @ self.W_up.weight_f32().T + self.b_up.weight_f32()
        h = z * torch.sigmoid(z)
        gate_eff: Tensor | None = None
        if dendritic_gate is not None:
            gate_eff = dendritic_gate.to(device=self.device, dtype=torch.float32)
            h = h * gate_eff
        mu = x + (h @ self.W_down.weight_f32().T + self.b_down.weight_f32())
        return mu, ResidualFFNCache(u=u, norm_cache=norm_cache, z=z, h=h, gate=gate_eff)

    @torch.no_grad()
    def pullback(
        self,
        delta_mu: Tensor,
        cache: ResidualFFNCache,
        *,
        compute_param_forces: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        d_mu = delta_mu.to(dtype=torch.float32)
        bsz, seq_len, _ = d_mu.shape
        inv_bs = 1.0 / float(max(1, bsz * seq_len))

        w_up = self.W_up.weight_f32()
        w_down = self.W_down.weight_f32()

        forces: dict[str, Tensor] = {}
        d_mu_2d = d_mu.reshape(-1, self.d_model)
        if compute_param_forces:
            forces[self.W_down.name] = (d_mu_2d.T @ cache.h.reshape(-1, self.d_ffn)) * inv_bs
            forces[self.b_down.name] = d_mu_2d.sum(dim=0) * inv_bs

        d_h = d_mu @ w_down
        if cache.gate is not None:
            d_h = d_h * cache.gate

        sig_z = torch.sigmoid(cache.z)
        d_z = d_h * (sig_z * (1.0 + cache.z * (1.0 - sig_z)))
        if compute_param_forces:
            d_z_2d = d_z.reshape(-1, self.d_ffn)
            forces[self.W_up.name] = (d_z_2d.T @ cache.u.reshape(-1, self.d_model)) * inv_bs
            forces[self.b_up.name] = d_z_2d.sum(dim=0) * inv_bs

        d_x_norm, norm_forces = self.norm.pullback(
            d_z @ w_up, cache.norm_cache, compute_param_forces=compute_param_forces
        )
        forces.update(norm_forces)
        return d_mu + d_x_norm, forces
