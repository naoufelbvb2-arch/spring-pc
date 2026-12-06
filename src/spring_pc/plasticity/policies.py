"""Unified Plasticity Policies for Vision & Language (Baseline, Kalman, Uniform, Oracle-EWC)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from spring_pc.plasticity.importance import (
    ImportanceStrategy,
    LayerStepContext,
    LocalCurvatureImportance,
    build_importance_strategy,
)
from spring_pc.plasticity.maturity import DecayingPeakMaturityGate, MaturityGateState
from spring_pc.plasticity.zscore import NoiseFloorZScoreBrake
from spring_pc.synapse.tri_state import TriStateParam


@runtime_checkable
class TriStateLayerLike(Protocol):
    """Minimal Vision layer interface consumed by plasticity policies."""

    @property
    def W_param(self) -> TriStateParam: ...
    @property
    def b_param(self) -> TriStateParam: ...
    @property
    def maturity_state(self) -> MaturityGateState: ...


@runtime_checkable
class VisionPlasticityPolicy(Protocol):
    """Protocol for Vision continual-learning plasticity policies."""

    @property
    def name(self) -> str: ...
    @property
    def is_task_boundary_free(self) -> bool: ...

    def on_step(
        self,
        layers: Sequence[TriStateLayerLike],
        contexts: Sequence[LayerStepContext],
    ) -> list[float]: ...

    def on_epoch_end(self, layers: Sequence[TriStateLayerLike], epoch_idx: int) -> None: ...

    def on_task_end(
        self,
        layers: Sequence[TriStateLayerLike],
        eval_contexts_fn: Callable[[], Iterable[list[LayerStepContext]]] | None = None,
    ) -> None: ...


class BaselinePolicy:
    """Model A: Pure Predictive Coding baseline (``Lambda == 0`` permanently)."""

    @property
    def name(self) -> str:
        return "Model_A_Baseline"

    @property
    def is_task_boundary_free(self) -> bool:
        return True

    @torch.no_grad()
    def on_step(
        self,
        layers: Sequence[TriStateLayerLike],
        contexts: Sequence[LayerStepContext],
    ) -> list[float]:
        return [0.0 for _ in layers]

    @torch.no_grad()
    def on_epoch_end(self, layers: Sequence[TriStateLayerLike], epoch_idx: int) -> None:
        return None

    @torch.no_grad()
    def on_task_end(
        self,
        layers: Sequence[TriStateLayerLike],
        eval_contexts_fn: Callable[[], Iterable[list[LayerStepContext]]] | None = None,
    ) -> None:
        return None


class AdaptiveKalmanPolicy:
    """Strictly task-boundary-free Adaptive Bayesian Elastic Consolidation (Vision + LM).

    Unifies Phase 1/2 Vision ``AdaptiveKalmanPolicy`` and Phase 3 LM ``SpringSeqPlasticityPolicy``
    over one shared ``DecayingPeakMaturityGate`` + ``NoiseFloorZScoreBrake`` + ``TriStateParam``
    Kalman fusion core (supporting both ``12.0 B/p`` fp32 and ``5.0 B/p`` compressed storage).
    """

    def __init__(
        self,
        *,
        eta_lambda: float = 0.5,
        lambda_max: float = 100.0,
        lambda_f: float = 0.05,
        lambda_p: float = 0.0005,
        tau_m: float = 0.70,
        tau_z0: float = 1.0,
        c_tau: float = 1.5,
        kappa_floor: float = 0.15,
        eps: float = 1e-8,
        strategy: ImportanceStrategy | None = None,
        strategy_name: str = "local_curvature",
        rho_w: float = 0.99,
        relative_hidden_maturity_error: bool = False,
        positive_support_zscore: bool = False,
        depth_invariant_max_norm: bool = False,
        squash_tanh: bool = True,
        strict_peak_floor: bool = False,
        group_names: Sequence[str] | None = None,
        group_eta_mult: dict[str, float] | None = None,
    ) -> None:
        self._lambda_max = lambda_max
        self._eta_lambda = eta_lambda
        self._relative_hidden_maturity_error = relative_hidden_maturity_error
        self._strategy: ImportanceStrategy = (
            strategy
            if strategy is not None
            else build_importance_strategy(strategy_name, rho_w=rho_w, eps=eps)
        )
        self._maturity_gate = DecayingPeakMaturityGate(
            lambda_f=lambda_f,
            lambda_p=lambda_p,
            tau_m=tau_m,
            eps=eps,
            strict_peak_floor=strict_peak_floor,
        )
        self._zscore_brake = NoiseFloorZScoreBrake(
            tau_z0=tau_z0,
            c_tau=c_tau,
            kappa_floor=kappa_floor,
            lambda_max=lambda_max,
            eta_lambda=eta_lambda,
            eps=eps,
            positive_support=positive_support_zscore,
            depth_invariant_max_norm=depth_invariant_max_norm,
            squash_tanh=squash_tanh,
        )
        # Named group trackers for Phase 3 LM sub-blocks (Block1_Attn, Block1_FFN, ..., LM_Head)
        self._group_states: dict[str, MaturityGateState] = {
            g: MaturityGateState() for g in (group_names or ())
        }
        self._group_eta_mult: dict[str, float] = dict(group_eta_mult or {})

    @property
    def name(self) -> str:
        return f"Model_C_SpringPC_{self._strategy.name}"

    @property
    def is_task_boundary_free(self) -> bool:
        return True

    @property
    def strategy(self) -> ImportanceStrategy:
        return self._strategy

    @property
    def maturity_gate(self) -> DecayingPeakMaturityGate:
        return self._maturity_gate

    @property
    def zscore_brake(self) -> NoiseFloorZScoreBrake:
        return self._zscore_brake

    @property
    def group_states(self) -> dict[str, MaturityGateState]:
        return self._group_states

    def reset_group_maturity(
        self,
        group_name: str,
        *,
        current_error: float | None = None,
        hard_reset: bool = False,
    ) -> None:
        st = self._group_states.get(group_name)
        if st is not None:
            DecayingPeakMaturityGate.reset_for_newborns(
                st,
                current_error=current_error,
                hard_reset=hard_reset,
            )

    @torch.no_grad()
    def on_step(
        self,
        layers: Sequence[TriStateLayerLike],
        contexts: Sequence[LayerStepContext],
        *,
        generator: torch.Generator | None = None,
    ) -> list[float]:
        """Vision MLP per-step consolidation over ``SpringPCLayer`` sequence."""
        gates: list[float] = []
        for layer, ctx in zip(layers, contexts, strict=True):
            if (
                self._relative_hidden_maturity_error
                and (not ctx.is_output)
                and (ctx.mu_l is not None)
            ):
                gate = self._maturity_gate.update_relative(
                    layer.maturity_state,
                    ctx.epsilon_l,
                    ctx.mu_l,
                    active_mask=ctx.active_mask,
                )
            else:
                gate = self._maturity_gate.update(
                    layer.maturity_state,
                    ctx.epsilon_l,
                    active_mask=ctx.active_mask,
                )
            gates.append(gate)

            scores = self._strategy.compute(ctx)
            if gate > 0.0:
                syn_mask: Tensor | None = None
                if ctx.active_mask is not None or ctx.prev_active_mask is not None:
                    w_shape = layer.W_param.shape
                    dev = layer.W_param.device
                    m_l = (
                        ctx.active_mask
                        if ctx.active_mask is not None
                        else torch.ones((w_shape[0],), dtype=torch.float32, device=dev)
                    )
                    m_prev = (
                        ctx.prev_active_mask
                        if ctx.prev_active_mask is not None
                        else torch.ones((w_shape[1],), dtype=torch.float32, device=dev)
                    )
                    syn_mask = m_l.unsqueeze(1) * m_prev.unsqueeze(0)

                use_nosync = layer.W_param.backend.is_zero_sync
                calc_fn = (
                    self._zscore_brake.compute_precision_increment_nosync
                    if use_nosync
                    else self._zscore_brake.compute_precision_increment
                )
                delta_w = calc_fn(
                    scores.S_W,
                    layer.W_param.lambda_f32(),
                    gate,
                    active_mask=syn_mask,
                )
                delta_b = calc_fn(
                    scores.S_b,
                    layer.b_param.lambda_f32(),
                    gate,
                    active_mask=ctx.active_mask,
                )
                layer.W_param.apply_kalman_consolidation(delta_w, generator=generator)
                layer.b_param.apply_kalman_consolidation(delta_b, generator=generator)
        return gates

    @torch.no_grad()
    def step_maturity_gates(self, group_errors: dict[str, float]) -> dict[str, float]:
        """Advance all per-group maturity gates from scalar errors (returns ``{group: G_mat}``)."""
        gates: dict[str, float] = {}
        for gname, st in self._group_states.items():
            gates[gname] = self._maturity_gate.update_from_energy(st, group_errors.get(gname, 0.0))
        return gates

    def group_consolidation_scale(self, group_name: str, g_mat: float) -> float:
        """Effective ``eta_lambda * group_mult * G_mat`` scale (``0.0`` when ``G_mat == 0``)."""
        if g_mat <= 0.0 or self._eta_lambda <= 0.0:
            return 0.0
        return self._eta_lambda * self._group_eta_mult.get(group_name, 1.0) * g_mat

    @torch.no_grad()
    def on_param_step(
        self,
        params: Sequence[TriStateParam],
        forces: dict[str, Tensor],
        group_errors: dict[str, float],
        *,
        param_masks: dict[str, Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Causal Transformer per-step consolidation over named ``TriStateParam`` groups."""
        gates = self.step_maturity_gates(group_errors)

        if self._eta_lambda <= 0.0:
            return gates

        for p in params:
            g_force = forces.get(p.name)
            if g_force is None:
                continue
            gname = p.name.split(".", 1)[0]
            g_mat = gates.get(gname, 0.0)
            if g_mat <= 0.0:
                continue
            mask = param_masks.get(p.name) if param_masks is not None else None
            imp = g_force.to(device=p.device, dtype=torch.float32).abs()
            mult = self._group_eta_mult.get(gname, 1.0)
            calc_fn = (
                self._zscore_brake.compute_precision_increment_nosync
                if p.backend.is_zero_sync
                else self._zscore_brake.compute_precision_increment
            )
            delta_lam = calc_fn(
                imp,
                p.lambda_f32(),
                g_mat,
                active_mask=mask,
                eta_mult=mult,
            )
            p.apply_kalman_consolidation(delta_lam, generator=generator, mask=mask)
        return gates

    @torch.no_grad()
    def on_epoch_end(self, layers: Sequence[TriStateLayerLike], epoch_idx: int) -> None:
        return None

    @torch.no_grad()
    def on_task_end(
        self,
        layers: Sequence[TriStateLayerLike],
        eval_contexts_fn: Callable[[], Iterable[list[LayerStepContext]]] | None = None,
    ) -> None:
        return None


class MatchedBudgetUniformPolicy:
    """Model B: Matched-Budget Uniform Control with identical Kalman consolidation physics."""

    def __init__(
        self,
        budget_schedule: Sequence[Sequence[tuple[float, float]]],
        lambda_max: float = 100.0,
    ) -> None:
        if lambda_max <= 0.0:
            raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
        self._budget_schedule = [list(epoch_targets) for epoch_targets in budget_schedule]
        self._lambda_max = lambda_max

    @property
    def name(self) -> str:
        return "Model_B_UniformControl"

    @property
    def is_task_boundary_free(self) -> bool:
        return False

    @property
    def budget_schedule(self) -> list[list[tuple[float, float]]]:
        return self._budget_schedule

    @torch.no_grad()
    def on_step(
        self,
        layers: Sequence[TriStateLayerLike],
        contexts: Sequence[LayerStepContext],
    ) -> list[float]:
        return [0.0 for _ in layers]

    @torch.no_grad()
    def on_epoch_end(self, layers: Sequence[TriStateLayerLike], epoch_idx: int) -> None:
        if epoch_idx >= len(self._budget_schedule):
            raise IndexError(
                f"Model B budget schedule has {len(self._budget_schedule)} epochs, "
                f"requested epoch_idx={epoch_idx}"
            )
        targets = self._budget_schedule[epoch_idx]
        if len(targets) != len(layers):
            raise ValueError(
                f"Budget target layer count ({len(targets)}) != network layers ({len(layers)})"
            )
        for layer, (target_w, target_b) in zip(layers, targets, strict=True):
            delta_w = torch.clamp(target_w - layer.W_param.lambda_f32(), min=0.0)
            delta_b = torch.clamp(target_b - layer.b_param.lambda_f32(), min=0.0)
            layer.W_param.apply_kalman_consolidation(delta_w)
            layer.b_param.apply_kalman_consolidation(delta_b)

    @torch.no_grad()
    def on_task_end(
        self,
        layers: Sequence[TriStateLayerLike],
        eval_contexts_fn: Callable[[], Iterable[list[LayerStepContext]]] | None = None,
    ) -> None:
        return None


class OracleEWCPolicy:
    """Unified Oracle-Boundary Local EWC baseline (supports BOTH Vision tasks & LM domains).

    Depth-invariant Fisher normalization (``max_f > 1e-30``) prevents ``eps = 1e-12`` from
    blinding deep ``O(eta_x^8)`` Transformer blocks while keeping exact Vision EWC parity.
    """

    def __init__(
        self,
        *,
        ewc_lambda: float = 20.0,
        lambda_max: float = 100.0,
        normalize: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self._ewc_lambda = ewc_lambda
        self._lambda_max = lambda_max
        self._normalize = normalize
        self._eps = eps
        self._curvature = LocalCurvatureImportance()

    @property
    def name(self) -> str:
        return "Model_D_OracleEWC"

    @property
    def is_task_boundary_free(self) -> bool:
        return False

    @torch.no_grad()
    def on_step(
        self,
        layers: Sequence[TriStateLayerLike],
        contexts: Sequence[LayerStepContext],
    ) -> list[float]:
        return [0.0 for _ in layers]

    @torch.no_grad()
    def on_epoch_end(self, layers: Sequence[TriStateLayerLike], epoch_idx: int) -> None:
        return None

    @torch.no_grad()
    def on_task_end(
        self,
        layers: Sequence[TriStateLayerLike],
        eval_contexts_fn: Callable[[], Iterable[list[LayerStepContext]]] | None = None,
    ) -> None:
        """Vision task-boundary Fisher consolidation over ``LocalCurvatureImportance``."""
        if eval_contexts_fn is None:
            raise ValueError("OracleEWCPolicy.on_task_end requires eval_contexts_fn")
        sum_w: list[Tensor] = [torch.zeros_like(layer.W_param.weight_f32()) for layer in layers]
        sum_b: list[Tensor] = [torch.zeros_like(layer.b_param.weight_f32()) for layer in layers]
        total_samples = 0

        for batch_contexts in eval_contexts_fn():
            batch_size = int(batch_contexts[0].x_l.shape[0])
            total_samples += batch_size
            for idx, ctx in enumerate(batch_contexts):
                scores = self._curvature.compute(ctx)
                sum_w[idx].add_(scores.S_W * float(batch_size))
                sum_b[idx].add_(scores.S_b * float(batch_size))
        if total_samples == 0:
            return

        inv_n = 1.0 / float(total_samples)
        for idx, layer in enumerate(layers):
            h_w = sum_w[idx] * inv_n
            h_b = sum_b[idx] * inv_n
            if self._normalize:
                mean_w = float(h_w.mean().item())
                mean_b = float(h_b.mean().item())
                delta_w = (
                    self._ewc_lambda * (h_w / (mean_w + self._eps))
                    if mean_w > 0.0
                    else torch.zeros_like(h_w)
                )
                delta_b = (
                    self._ewc_lambda * (h_b / (mean_b + self._eps))
                    if mean_b > 0.0
                    else torch.zeros_like(h_b)
                )
            else:
                delta_w = self._ewc_lambda * h_w
                delta_b = self._ewc_lambda * h_b
            layer.W_param.apply_kalman_consolidation(delta_w)
            layer.b_param.apply_kalman_consolidation(delta_b)

    @torch.no_grad()
    def on_domain_end(
        self,
        params: Sequence[TriStateParam],
        force_batches: Sequence[dict[str, Tensor]],
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        """Language domain-boundary diagonal Fisher consolidation (depth-invariant, 5.0 B/p)."""
        if not force_batches or self._ewc_lambda <= 0.0:
            return
        for p in params:
            fisher = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            count = 0
            for fb in force_batches:
                gf = fb.get(p.name)
                if gf is not None:
                    g32 = gf.to(device=p.device, dtype=torch.float32)
                    fisher.add_(g32 * g32)
                    count += 1
            if count == 0:
                continue
            fisher.div_(float(count))
            if self._normalize:
                max_f = float(fisher.max().item())
                if max_f <= 1.0e-30:
                    continue
                f_scaled = fisher / max_f
                mean_f = float(f_scaled.mean().item())
                if mean_f <= 1.0e-30:
                    continue
                delta_lam = self._ewc_lambda * (f_scaled / mean_f)
            else:
                delta_lam = self._ewc_lambda * fisher
            p.apply_kalman_consolidation(delta_lam, generator=generator)
