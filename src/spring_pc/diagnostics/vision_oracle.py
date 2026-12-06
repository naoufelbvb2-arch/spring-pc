"""Isolated offline Vision oracle measuring PC-vs-Backprop gradient alignment.

SOLE PERMITTED EXCEPTION FOR ``torch.autograd`` FOR VISION MODELS.
Compares strictly local Predictive Coding Hebbian forces ``(g_W, g_b)`` against exact
cross-entropy backpropagation gradients ``(-dL_CE/dW, -dL_CE/db)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from spring_pc.ablations.activations import HSpActActivation, SymSpActActivation
from spring_pc.vision.model import SpringPCVision


@dataclass(frozen=True)
class LayerAlignmentReport:
    """Cosine similarity and norm ratio between PC local forces and BP gradients."""

    layer_idx: int
    weight_cosine: float
    bias_cosine: float
    weight_norm_ratio: float


@dataclass(frozen=True)
class GradientAlignmentReport:
    """Aggregate alignment diagnostic across all transition layers L0..L_{L-1}."""

    per_layer: list[LayerAlignmentReport]
    min_weight_cosine: float
    mean_weight_cosine: float
    T_relax_used: int
    eta_x_used: float


def _cosine_sim(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    a_flat = a.reshape(-1).double()
    b_flat = b.reshape(-1).double()
    denom = float(a_flat.norm().item() * b_flat.norm().item())
    if denom < eps:
        return 0.0
    return float(torch.dot(a_flat, b_flat).item() / denom)


def measure_pc_bp_alignment(
    network: SpringPCVision,
    x0: Tensor,
    targets: Tensor,
    *,
    T_relax_override: int | None = None,
    eta_x_override: float | None = None,
) -> GradientAlignmentReport:
    """Measure cosine similarity between PC local forces and exact Backprop gradients.

    When dendritic neurogenesis is active, restricts comparison strictly to awake
    synapses and awake biases.
    """
    num_layers = len(network.layers)
    x_dev = x0.to(device=network.device)
    y_dev = targets.to(device=network.device)

    with torch.no_grad():
        relax_res = network.relaxation.relax(
            x_dev,
            y_dev,
            network.layers,
            network.input_activation,
            record_energy=False,
            T_relax_override=T_relax_override,
            eta_x_override=eta_x_override,
        )
        pc_gW: list[Tensor] = []
        pc_gb: list[Tensor] = []
        syn_masks: list[Tensor | None] = []
        bias_masks: list[Tensor | None] = []
        for idx, layer in enumerate(network.layers):
            g_W, g_b = layer.hebbian_force(relax_res.epsilons[idx], relax_res.hs[idx])
            ctrl_cur = (
                network.neuro_controllers[idx] if idx < len(network.neuro_controllers) else None
            )
            m_l = ctrl_cur.awake_mask if ctrl_cur is not None else None
            ctrl_prev = (
                network.neuro_controllers[idx - 1]
                if 0 <= idx - 1 < len(network.neuro_controllers)
                else None
            )
            m_prev = ctrl_prev.awake_mask if ctrl_prev is not None else None
            sm: Tensor | None = None
            if m_l is not None or m_prev is not None:
                ml_e = (
                    m_l
                    if m_l is not None
                    else torch.ones((layer.out_dim,), dtype=torch.float32, device=network.device)
                )
                mp_e = (
                    m_prev
                    if m_prev is not None
                    else torch.ones((layer.in_dim,), dtype=torch.float32, device=network.device)
                )
                sm = ml_e.unsqueeze(1) * mp_e.unsqueeze(0)
                g_W = g_W * sm
            if m_l is not None:
                g_b = g_b * m_l
            syn_masks.append(sm)
            bias_masks.append(m_l)
            pc_gW.append(g_W)
            pc_gb.append(g_b)

    with torch.enable_grad():
        shadow_Ws: list[Tensor] = [
            layer.weight_f32().detach().clone().requires_grad_(True) for layer in network.layers
        ]
        shadow_bs: list[Tensor] = [
            layer.bias_f32().detach().clone().requires_grad_(True) for layer in network.layers
        ]

        h = x_dev.detach().clone()
        topk = network.frozen_topk
        for idx, layer in enumerate(network.layers):
            z = h @ shadow_Ws[idx].T + shadow_bs[idx].unsqueeze(0)
            k_mask = (
                topk.get_batch_mask(idx)
                if (topk is not None and idx < num_layers - 1 and topk.is_layer_active(idx))
                else None
            )
            d_gate = (
                network.relaxation.batch_gates.get(idx)
                if idx < num_layers - 1 and network.gate_banks[idx] is not None
                else None
            )
            m_l = bias_masks[idx]
            if k_mask is not None:
                z = z * k_mask.detach()
            elif m_l is not None and idx < num_layers - 1:
                z = z * m_l.detach().unsqueeze(0)
            if idx < num_layers - 1:
                act = layer.activation
                if isinstance(act, HSpActActivation):
                    u = z - act.effective_theta(z).detach()
                    pos = u > 0.0
                    u_pos = torch.where(pos, u, torch.zeros_like(u))
                    h = torch.where(pos, u_pos * torch.tanh(act.kappa * u_pos), torch.zeros_like(u))
                elif isinstance(act, SymSpActActivation):
                    th = act.theta.detach().unsqueeze(0)
                    r = torch.clamp(z.abs() - th, min=0.0)
                    h = torch.sign(z) * r * torch.tanh(act.kappa * r)
                elif act.name == "silu":
                    h = F.silu(z)
                elif act.name == "tanh":
                    h = torch.tanh(z)
                else:
                    h = z
                if d_gate is not None:
                    h = h * d_gate.detach()
                elif k_mask is not None:
                    h = h * k_mask.detach()
                elif m_l is not None:
                    h = h * m_l.detach().unsqueeze(0)
            else:
                h = z

        log_probs = F.log_softmax(h, dim=-1)
        cls_idx = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        one_hot = (cls_idx == y_dev.long().unsqueeze(1)).to(dtype=h.dtype)
        loss = network.config.beta_ce * (-(one_hot * log_probs).sum(dim=-1).mean())
        grads = torch.autograd.grad(loss, [*shadow_Ws, *shadow_bs])
        bp_gW = [-g.detach() for g in grads[:num_layers]]
        bp_gb = [-g.detach() for g in grads[num_layers:]]

    reports: list[LayerAlignmentReport] = []
    for idx in range(num_layers):
        sm = syn_masks[idx]
        bm = bias_masks[idx]
        if sm is not None:
            w_pc = pc_gW[idx][sm > 0.5]
            w_bp = bp_gW[idx][sm > 0.5]
        else:
            w_pc, w_bp = pc_gW[idx], bp_gW[idx]
        if bm is not None:
            b_pc = pc_gb[idx][bm > 0.5]
            b_bp = bp_gb[idx][bm > 0.5]
        else:
            b_pc, b_bp = pc_gb[idx], bp_gb[idx]

        w_cos = _cosine_sim(w_pc, w_bp)
        b_cos = _cosine_sim(b_pc, b_bp)
        bp_norm = float(w_bp.norm().item())
        pc_norm = float(w_pc.norm().item())
        ratio = pc_norm / bp_norm if bp_norm > 1e-12 else 0.0
        reports.append(
            LayerAlignmentReport(
                layer_idx=idx,
                weight_cosine=w_cos,
                bias_cosine=b_cos,
                weight_norm_ratio=ratio,
            )
        )

    w_cosines = [r.weight_cosine for r in reports]
    return GradientAlignmentReport(
        per_layer=reports,
        min_weight_cosine=min(w_cosines),
        mean_weight_cosine=sum(w_cosines) / len(w_cosines),
        T_relax_used=network.config.T_relax if T_relax_override is None else T_relax_override,
        eta_x_used=network.config.eta_x if eta_x_override is None else eta_x_override,
    )
