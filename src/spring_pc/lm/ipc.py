"""Gauss-Seidel Top-Down Incremental Predictive Coding (iPC) relaxation engine (T = 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from spring_pc.lm.attention import CausalSelfAttention
from spring_pc.lm.ffn import ResidualFFN
from spring_pc.lm.head import CausalLMHead, LMHeadCache
from spring_pc.synapse.tri_state import TriStateParam

LMSubBlock = CausalSelfAttention | ResidualFFN


@dataclass
class IPCRelaxationResult:
    """Outputs of forward initialization and Gauss-Seidel top-down iPC relaxation."""

    xs: list[Tensor]
    mus: list[Tensor]
    epsilons: list[Tensor]
    caches: list[Any]
    logits: Tensor
    head_cache: LMHeadCache
    eps_out: Tensor
    ce_nats: float
    init_ce_nats: float
    energy_trace: list[float] = field(default_factory=list)


class GaussSeidelIPCEngine:
    """Zero-autograd Top-Down Gauss-Seidel iPC relaxation engine with incremental error tracking."""

    def __init__(
        self,
        *,
        T_relax: int = 2,
        eta_x: float = 0.02,
        beta_ce: float = 1.0,
        node_step_damping: bool = True,
        zero_sync: bool = False,
    ) -> None:
        if T_relax < 0:
            raise ValueError(f"T_relax must be >= 0, got {T_relax}")
        if eta_x <= 0.0 or beta_ce <= 0.0:
            raise ValueError("eta_x and beta_ce must be > 0")
        self.T_relax = T_relax
        self.eta_x = eta_x
        self.beta_ce = beta_ce
        self.node_step_damping = node_step_damping
        self.zero_sync = zero_sync

    @torch.no_grad()
    def forward_init(
        self,
        x0: Tensor,
        subblocks: Sequence[LMSubBlock],
        lm_head: CausalLMHead,
        *,
        ffn_gates: dict[int, Tensor] | None = None,
        readout_gate: Tensor | None = None,
        readout_bias_param: TriStateParam | None = None,
    ) -> tuple[list[Tensor], list[Tensor], list[Any], Tensor, LMHeadCache]:
        """Exact ``T = 0`` forward pass setting ``x_k^{(0)} = mu_k^{(0)}`` (zero internal error)."""
        xs: list[Tensor] = [x0.to(dtype=torch.float32)]
        mus: list[Tensor] = []
        caches: list[Any] = []

        for idx, block in enumerate(subblocks):
            cache: Any
            if isinstance(block, ResidualFFN):
                gate = ffn_gates.get(idx) if ffn_gates is not None else None
                mu, cache = block.forward(xs[-1], dendritic_gate=gate)
            else:
                mu, cache = block.forward(xs[-1])
            mus.append(mu)
            caches.append(cache)
            xs.append(mu.clone())

        logits, head_cache = lm_head.forward(
            xs[-1], readout_gate=readout_gate, readout_bias_param=readout_bias_param
        )
        return xs, mus, caches, logits, head_cache

    @torch.no_grad()
    def compute_energy(self, epsilons: Sequence[Tensor], ce_nats: float) -> float:
        """Compute per-token free energy ``F = beta_ce * CE + 0.5/(B*S) * sum ||eps_k||^2``."""
        internal = 0.0
        if epsilons:
            bs = float(max(1, epsilons[0].shape[0] * epsilons[0].shape[1]))
            for eps in epsilons:
                internal += 0.5 * float((eps * eps).sum().item()) / bs
        return self.beta_ce * ce_nats + internal

    @torch.no_grad()
    def relax(
        self,
        x0: Tensor,
        targets: Tensor,
        subblocks: Sequence[LMSubBlock],
        lm_head: CausalLMHead,
        *,
        T_relax: int | None = None,
        record_energy: bool = False,
        ffn_gates: dict[int, Tensor] | None = None,
        readout_gate: Tensor | None = None,
        readout_bias_param: TriStateParam | None = None,
    ) -> IPCRelaxationResult:
        """Run forward init + ``T_relax`` top-down Gauss-Seidel sweeps."""
        steps = self.T_relax if T_relax is None else T_relax
        xs, mus, caches, logits, head_cache = self.forward_init(
            x0,
            subblocks,
            lm_head,
            ffn_gates=ffn_gates,
            readout_gate=readout_gate,
            readout_bias_param=readout_bias_param,
        )
        eps_out, init_ce_t = lm_head.output_error_and_loss_tensor(
            logits, targets, beta_ce=self.beta_ce
        )
        ce_t = init_ce_t
        num_sub = len(subblocks)
        epsilons: list[Tensor] = [torch.zeros_like(mu) for mu in mus]
        energy_trace: list[float] = []
        if record_energy:
            energy_trace.append(self.compute_energy(epsilons, float(ce_t.item())))

        for _ in range(steps):
            for k in range(num_sub, 0, -1):
                if k == num_sub:
                    delta_x, _ = lm_head.pullback(eps_out, head_cache, compute_param_forces=False)
                else:
                    delta_x, _ = subblocks[k].pullback(
                        epsilons[k], caches[k], compute_param_forces=False
                    )
                if self.node_step_damping:
                    if self.zero_sync:
                        dx_rms_t = torch.sqrt((delta_x * delta_x).mean())
                        eta_eff_t: float | Tensor = self.eta_x / (1.0 + dx_rms_t)
                    else:
                        dx_rms = float(torch.sqrt((delta_x * delta_x).mean()).item())
                        eta_eff_t = self.eta_x / (1.0 + dx_rms)
                else:
                    eta_eff_t = self.eta_x
                step_k = eta_eff_t * (delta_x - epsilons[k - 1])
                xs[k] = xs[k] + step_k
                epsilons[k - 1] = epsilons[k - 1] + step_k

            for idx in range(1, num_sub):
                block = subblocks[idx]
                mu_old = mus[idx]
                refreshed_cache: Any
                if isinstance(block, ResidualFFN):
                    gate = ffn_gates.get(idx) if ffn_gates is not None else None
                    mu, refreshed_cache = block.forward(xs[idx], dendritic_gate=gate)
                else:
                    mu, refreshed_cache = block.forward(xs[idx])
                mus[idx] = mu
                caches[idx] = refreshed_cache
                epsilons[idx] = epsilons[idx] - (mu - mu_old)

            logits, head_cache = lm_head.forward(
                xs[-1], readout_gate=readout_gate, readout_bias_param=readout_bias_param
            )
            eps_out, ce_t = lm_head.output_error_and_loss_tensor(
                logits, targets, beta_ce=self.beta_ce
            )
            if record_energy:
                energy_trace.append(self.compute_energy(epsilons, float(ce_t.item())))

        init_ce_nats = float(init_ce_t.item())
        ce_nats = init_ce_nats if (self.zero_sync and not record_energy) else float(ce_t.item())
        return IPCRelaxationResult(
            xs=xs,
            mus=mus,
            epsilons=epsilons,
            caches=caches,
            logits=logits,
            head_cache=head_cache,
            eps_out=eps_out,
            ce_nats=ce_nats,
            init_ce_nats=init_ce_nats,
            energy_trace=energy_trace,
        )
