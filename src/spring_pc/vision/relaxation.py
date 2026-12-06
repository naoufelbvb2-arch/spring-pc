"""Phase A synchronous MLP relaxation engine and exact zero-relaxation inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.rigidity import compute_conservative_rigidity
from spring_pc.dendritic.topk import FrozenMaskTopKHook
from spring_pc.vision.activations import ActivationFn
from spring_pc.vision.energy import compute_unified_free_energy
from spring_pc.vision.layer import SpringPCLayer


def _to_one_hot(targets: Tensor, num_classes: int, dtype: torch.dtype) -> Tensor:
    if targets.ndim == 2:
        return targets.to(dtype=dtype)
    cls_idx = torch.arange(num_classes, device=targets.device).unsqueeze(0)
    return (cls_idx == targets.long().unsqueeze(1)).to(dtype=dtype)


@dataclass
class VisionRelaxationResult:
    """Outputs of Vision Phase A synchronous relaxation."""

    xs: list[Tensor]
    hs: list[Tensor]
    mus: list[Tensor]
    epsilons: list[Tensor]
    energy_trace: list[float] = field(default_factory=list)


class RelaxationEngine:
    """Synchronous per-sample Phase A relaxation minimizing ``B * F_data`` (zero autograd)."""

    def __init__(
        self,
        T_relax: int = 15,
        eta_x: float = 0.05,
        beta_ce: float = 1.0,
        *,
        lambda_max: float = 100.0,
        frozen_topk: FrozenMaskTopKHook | None = None,
        gate_banks: Sequence[DendriticGateBank | None] | None = None,
        awake_masks: Sequence[Tensor | None] | None = None,
        top_k_in_per_layer: Sequence[int | None] | None = None,
        center_hidden_keys: bool = False,
    ) -> None:
        if T_relax < 0:
            raise ValueError(f"T_relax must be >= 0, got {T_relax}")
        if eta_x <= 0.0 or beta_ce <= 0.0:
            raise ValueError("eta_x and beta_ce must be > 0")
        self.T_relax = T_relax
        self.eta_x = eta_x
        self.beta_ce = beta_ce
        self.lambda_max = lambda_max
        self.frozen_topk = frozen_topk
        self.gate_banks: list[DendriticGateBank | None] = (
            list(gate_banks) if gate_banks is not None else []
        )
        self.awake_masks: list[Tensor | None] = (
            list(awake_masks) if awake_masks is not None else []
        )
        self.top_k_in_per_layer: list[int | None] = (
            list(top_k_in_per_layer) if top_k_in_per_layer is not None else []
        )
        self.center_hidden_keys = center_hidden_keys

        # Transient per-batch caches frozen at forward_init (tau = 0)
        self.batch_gates: dict[int, Tensor] = {}
        self.batch_u_hat: dict[int, Tensor] = {}
        self.batch_u_hat_imprint: dict[int, Tensor] = {}
        self.batch_sim: dict[int, Tensor] = {}
        self.last_active_counts: dict[int, float] = {}

    def _get_awake(self, idx: int) -> Tensor | None:
        return self.awake_masks[idx] if idx < len(self.awake_masks) else None

    def _get_bank(self, idx: int) -> DendriticGateBank | None:
        return self.gate_banks[idx] if idx < len(self.gate_banks) else None

    @staticmethod
    def _apply_mask(t: Tensor, mask: Tensor | None) -> Tensor:
        if mask is None:
            return t
        return t * (mask.unsqueeze(0) if mask.ndim == 1 else mask)

    @torch.no_grad()
    def forward_init(
        self,
        x0: Tensor,
        layers: Sequence[SpringPCLayer],
        input_activation: ActivationFn,
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        """Exact ``T = 0`` forward pass setting ``x_l^{(0)} = mu_l^{(0)} * m_l``."""
        if self.frozen_topk is not None:
            self.frozen_topk.clear_batch_masks()
        self.batch_gates.clear()
        self.batch_u_hat.clear()
        self.batch_u_hat_imprint.clear()
        self.batch_sim.clear()

        h_curr = input_activation.forward(x0)
        xs: list[Tensor] = [x0]
        hs: list[Tensor] = [h_curr]
        mus: list[Tensor] = []
        epsilons: list[Tensor] = []

        for idx, layer in enumerate(layers):
            m_l = self._get_awake(idx) if not layer.is_output else None
            m_prev = self._get_awake(idx - 1) if idx > 0 else None
            bank = self._get_bank(idx) if not layer.is_output else None

            if bank is not None and not layer.is_output:
                valid_in: Tensor | None = None
                if idx > 0:
                    w_eff = (
                        layer.weight_f32() * m_l.unsqueeze(1)
                        if m_l is not None
                        else layer.weight_f32()
                    )
                    out_active_prev = (w_eff.abs().sum(dim=0) > 1e-12).to(dtype=h_curr.dtype)
                    valid_in = m_prev * out_active_prev if m_prev is not None else out_active_prev

                zero_c = (idx == 0) or self.center_hidden_keys
                u_hat = DendriticGateBank.normalize_vectors(
                    h_curr, zero_center=zero_c, valid_mask=valid_in, eps=bank.eps
                )
                self.batch_u_hat[idx] = u_hat
                if idx > 0 and m_prev is not None:
                    self.batch_u_hat_imprint[idx] = DendriticGateBank.normalize_vectors(
                        h_curr, zero_center=zero_c, valid_mask=m_prev, eps=bank.eps
                    )
                else:
                    self.batch_u_hat_imprint[idx] = u_hat

                top_k = (
                    self.top_k_in_per_layer[idx] if idx < len(self.top_k_in_per_layer) else None
                )
                rig, _ = compute_conservative_rigidity(
                    layer.lambda_w_f32(),
                    layer.lambda_b_f32(),
                    self.lambda_max,
                    awake_mask=m_l,
                    prev_awake_mask=m_prev,
                    top_k_in=top_k,
                )
                d_l, sim = bank.compute_gate(u_hat, rig, awake_mask=m_l)
                self.batch_gates[idx] = d_l
                self.batch_sim[idx] = sim
                if bank.adaptive_threshold:
                    self.last_active_counts[idx] = float(d_l.sum(dim=1).mean().item())
                else:
                    self.last_active_counts[idx] = float(
                        (d_l > 1e-3).float().sum(dim=1).mean().item()
                    )
                mu_l = layer.predict(h_curr, active_mask=m_l)
                x_l = mu_l.clone()
                eps_l = layer.compute_error(x_l, mu_l, active_mask=m_l)
                h_curr = d_l * layer.activate(x_l)
            elif (
                self.frozen_topk is not None
                and self.frozen_topk.is_layer_active(idx)
                and not layer.is_output
            ):
                raw_mu = layer.predict(h_curr, active_mask=m_l)
                k_mask = self.frozen_topk.compute_batch_mask(idx, raw_mu, awake_mask=m_l)
                mu_l = raw_mu * k_mask
                x_l = mu_l.clone()
                eps_l = layer.compute_error(x_l, mu_l, active_mask=k_mask)
                h_curr = layer.activate(x_l) * k_mask
                self.last_active_counts[idx] = float(k_mask.sum(dim=1).mean().item())
            else:
                mu_l = layer.predict(h_curr, active_mask=m_l)
                x_l = mu_l.clone()
                eps_l = layer.compute_error(x_l, mu_l, active_mask=m_l)
                h_curr = self._apply_mask(layer.activate(x_l), m_l)

            xs.append(x_l)
            hs.append(h_curr)
            mus.append(mu_l)
            epsilons.append(eps_l)
        return xs, hs, mus, epsilons

    @torch.no_grad()
    def relax(
        self,
        x0: Tensor,
        targets: Tensor | None,
        layers: Sequence[SpringPCLayer],
        input_activation: ActivationFn,
        *,
        record_energy: bool = False,
        T_relax_override: int | None = None,
        eta_x_override: float | None = None,
    ) -> VisionRelaxationResult:
        """Execute ``T_relax`` synchronous Phase A relaxation steps."""
        num_layers = len(layers)
        steps = self.T_relax if T_relax_override is None else T_relax_override
        eta_x = self.eta_x if eta_x_override is None else eta_x_override

        xs, hs, mus, epsilons = self.forward_init(x0, layers, input_activation)
        layer_masks: list[Tensor | None] = []
        for idx in range(num_layers):
            if idx == num_layers - 1:
                layer_masks.append(None)
            elif self.frozen_topk is not None and self.frozen_topk.is_layer_active(idx):
                layer_masks.append(self.frozen_topk.get_batch_mask(idx))
            else:
                layer_masks.append(self._get_awake(idx))

        y_onehot: Tensor | None = (
            _to_one_hot(targets, layers[-1].out_dim, xs[-1].dtype)
            if targets is not None
            else None
        )
        energy_trace: list[float] = []
        if record_energy and targets is not None:
            energy_trace.append(
                compute_unified_free_energy(layers, epsilons, xs[-1], targets, self.beta_ce)
            )

        mu_0 = mus[0]
        for tau in range(steps):
            if tau > 0:
                mus = [
                    mu_0,
                    *(
                        layers[idx].predict(hs[idx], active_mask=layer_masks[idx])
                        for idx in range(1, num_layers)
                    ),
                ]
                epsilons = [
                    layers[idx].compute_error(xs[idx + 1], mus[idx], active_mask=layer_masks[idx])
                    for idx in range(num_layers)
                ]

            next_xs: list[Tensor] = []
            for idx in range(num_layers - 1):
                layer = layers[idx]
                next_layer = layers[idx + 1]
                x_l = xs[idx + 1]
                eff_mask = layer_masks[idx]
                deriv = self._apply_mask(layer.activation_deriv(x_l), eff_mask)
                d_l = self.batch_gates.get(idx)
                if d_l is not None:
                    deriv = deriv * d_l
                top_down = (epsilons[idx + 1] @ next_layer.weight_f32()) * deriv
                x_next = self._apply_mask(x_l + eta_x * (-epsilons[idx] + top_down), eff_mask)
                next_xs.append(x_next)

            x_L = xs[num_layers]
            if y_onehot is not None:
                probs = torch.softmax(x_L, dim=-1)
                out_force = -epsilons[num_layers - 1] - self.beta_ce * (probs - y_onehot)
            else:
                out_force = -epsilons[num_layers - 1]
            next_xs.append(x_L + eta_x * out_force)

            xs = [x0, *next_xs]
            new_hs: list[Tensor] = [hs[0]]
            for idx in range(num_layers):
                h_l = self._apply_mask(layers[idx].activate(next_xs[idx]), layer_masks[idx])
                d_l = self.batch_gates.get(idx)
                if d_l is not None:
                    h_l = h_l * d_l
                new_hs.append(h_l)
            hs = new_hs

            if record_energy and targets is not None:
                step_mus = [
                    mu_0,
                    *(
                        layers[idx].predict(hs[idx], active_mask=layer_masks[idx])
                        for idx in range(1, num_layers)
                    ),
                ]
                step_eps = [
                    layers[idx].compute_error(
                        xs[idx + 1], step_mus[idx], active_mask=layer_masks[idx]
                    )
                    for idx in range(num_layers)
                ]
                energy_trace.append(
                    compute_unified_free_energy(layers, step_eps, xs[-1], targets, self.beta_ce)
                )

        mus = [
            mu_0,
            *(
                layers[idx].predict(hs[idx], active_mask=layer_masks[idx])
                for idx in range(1, num_layers)
            ),
        ]
        epsilons = [
            layers[idx].compute_error(xs[idx + 1], mus[idx], active_mask=layer_masks[idx])
            for idx in range(num_layers)
        ]
        return VisionRelaxationResult(
            xs=xs, hs=hs, mus=mus, epsilons=epsilons, energy_trace=energy_trace
        )
