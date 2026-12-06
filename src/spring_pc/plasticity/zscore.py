"""Unified Noise-Floor Stabilized Z-Score and Dynamic Capacity Brake (Vision + LM)."""

from __future__ import annotations

import torch
from torch import Tensor


class NoiseFloorZScoreBrake:
    """Converts local importance ``S`` into selective precision increment ``Delta_Lambda``.

    Supports both:
    - Phase 1/2 Vision mode: ``kappa_floor > 0``, ``squash_tanh=True``, optional positive-support.
    - Phase 3 Deep LM mode (Fix #24A): ``depth_invariant_max_norm=True`` (normalizes by
      ``max(S)`` before variance so ``eps`` never swamps ``O(eta_x^{2K})`` deep block forces),
      ``positive_support=True``, ``squash_tanh=False``.
    """

    def __init__(
        self,
        tau_z0: float = 1.0,
        c_tau: float = 1.5,
        kappa_floor: float = 0.15,
        lambda_max: float = 100.0,
        eta_lambda: float = 0.5,
        eps: float = 1e-8,
        *,
        positive_support: bool = False,
        positive_threshold: float = 1e-12,
        depth_invariant_max_norm: bool = False,
        squash_tanh: bool = True,
    ) -> None:
        if c_tau < 0.0:
            raise ValueError(f"c_tau must be >= 0, got {c_tau}")
        if kappa_floor < 0.0:
            raise ValueError(f"kappa_floor must be >= 0, got {kappa_floor}")
        if lambda_max <= 0.0:
            raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
        if eta_lambda < 0.0:
            raise ValueError(f"eta_lambda must be >= 0, got {eta_lambda}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self._tau_z0 = tau_z0
        self._c_tau = c_tau
        self._kappa_floor = kappa_floor
        self._lambda_max = lambda_max
        self._eta_lambda = eta_lambda
        self._eps = eps
        self._positive_support = positive_support
        self._positive_threshold = positive_threshold
        self._depth_invariant_max_norm = depth_invariant_max_norm
        self._squash_tanh = squash_tanh

    @property
    def tau_z0(self) -> float:
        return self._tau_z0

    @property
    def c_tau(self) -> float:
        return self._c_tau

    @property
    def kappa_floor(self) -> float:
        return self._kappa_floor

    @property
    def lambda_max(self) -> float:
        return self._lambda_max

    @property
    def eta_lambda(self) -> float:
        return self._eta_lambda

    @torch.no_grad()
    def effective_threshold(
        self,
        precision: Tensor,
        *,
        active_mask: Tensor | None = None,
    ) -> float:
        """Compute Dynamic Capacity Brake threshold ``tau_{z,l}^eff`` over active mask."""
        if active_mask is None:
            fill_ratio = float(precision.mean().item()) / self._lambda_max
            return self._tau_z0 + self._c_tau * fill_ratio
        mask_bool = active_mask > 0.5
        if not bool(mask_bool.any().item()):
            return self._tau_z0
        fill_ratio = float(precision[mask_bool].mean().item()) / self._lambda_max
        return self._tau_z0 + self._c_tau * fill_ratio

    @torch.no_grad()
    def normalize_selectivity(
        self,
        scores: Tensor,
        precision: Tensor,
        *,
        active_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        """Compute ``(S_hat, Z, tau_eff)`` strictly on active coordinates when masked."""
        tau_eff = self.effective_threshold(precision, active_mask=active_mask)

        # Depth-invariant max-normalized positive-support path (Phase 3 Fix #24A)
        if self._depth_invariant_max_norm:
            if active_mask is not None:
                m_f = active_mask.to(device=scores.device, dtype=scores.dtype)
                imp = scores * m_f
                pos = (imp > 0.0) & (m_f > 0.5)
            else:
                imp = scores
                pos = imp > 0.0
            if not bool(pos.any().item()):
                zeros = torch.zeros_like(scores)
                return zeros, zeros, tau_eff
            pos_vals = imp[pos]
            max_val = float(pos_vals.max().item())
            if max_val <= 1.0e-30:
                zeros = torch.zeros_like(scores)
                return zeros, zeros, tau_eff
            imp_n = imp / max_val
            pos_n = pos_vals / max_val
            mu = pos_n.mean()
            var = ((pos_n - mu) * (pos_n - mu)).mean()
            sigma = torch.sqrt(var + self._eps)
            z_all = (imp_n - mu) / (sigma + self._eps)
            excess = torch.relu(z_all - tau_eff)
            if active_mask is not None:
                excess = excess * active_mask.to(device=scores.device, dtype=scores.dtype)
            s_hat = torch.tanh(excess) if self._squash_tanh else excess
            return s_hat, z_all, tau_eff

        # Standard Phase 1/2 Noise-Floor Z-Score path
        if active_mask is None and not self._positive_support:
            mean_s = scores.mean()
            std_s = torch.std(scores, correction=0)
            noise_floor = self._kappa_floor * mean_s + self._eps
            sigma_eff = torch.maximum(std_s, noise_floor)
            z_scores = (scores - mean_s) / sigma_eff
            excess = torch.relu(z_scores - tau_eff)
            s_hat = torch.tanh(excess) if self._squash_tanh else excess
            return s_hat, z_scores, tau_eff

        if active_mask is not None:
            mask_bool = active_mask > 0.5
            if self._positive_support:
                mask_bool = mask_bool & (scores > self._positive_threshold)
        else:
            mask_bool = scores > self._positive_threshold

        z_out = torch.zeros_like(scores)
        s_hat_out = torch.zeros_like(scores)
        if not bool(mask_bool.any().item()):
            return s_hat_out, z_out, tau_eff

        s_act = scores[mask_bool]
        mean_s = s_act.mean()
        std_s = torch.std(s_act, correction=0)
        noise_floor = self._kappa_floor * mean_s + self._eps
        sigma_eff = torch.maximum(std_s, noise_floor)
        z_act = (s_act - mean_s) / sigma_eff
        excess_act = torch.relu(z_act - tau_eff)
        s_hat_act = torch.tanh(excess_act) if self._squash_tanh else excess_act

        z_out[mask_bool] = z_act
        s_hat_out[mask_bool] = s_hat_act
        return s_hat_out, z_out, tau_eff

    @torch.no_grad()
    def compute_precision_increment(
        self,
        scores: Tensor,
        precision: Tensor,
        maturity_gate: float,
        *,
        active_mask: Tensor | None = None,
        eta_mult: float = 1.0,
    ) -> Tensor:
        """Compute proposed non-negative ``Delta_Lambda`` masked to active coordinates."""
        if maturity_gate <= 0.0 or self._eta_lambda <= 0.0 or eta_mult <= 0.0:
            return torch.zeros_like(scores)
        s_hat, _, _ = self.normalize_selectivity(scores, precision, active_mask=active_mask)
        return (self._eta_lambda * eta_mult * maturity_gate) * s_hat

    @torch.no_grad()
    def compute_precision_increment_nosync(
        self,
        scores: Tensor,
        precision: Tensor,
        maturity_gate: float,
        *,
        active_mask: Tensor | None = None,
        eta_mult: float = 1.0,
    ) -> Tensor:
        """Branchless zero-sync ``Delta_Lambda`` (0 ``.item()`` GPU stalls; identical math)."""
        scale = self._eta_lambda * eta_mult * maturity_gate
        if scale <= 0.0:
            return torch.zeros_like(scores)

        if active_mask is not None:
            m_f = active_mask.to(device=scores.device, dtype=scores.dtype)
            m_cnt = m_f.sum().clamp(min=1.0)
            has_m = (m_f.sum() > 0.5).to(dtype=scores.dtype)
            fill_ratio = ((precision * m_f).sum() / (m_cnt * self._lambda_max)) * has_m
        else:
            m_f = None
            fill_ratio = precision.mean() / self._lambda_max
        tau_eff = self._tau_z0 + self._c_tau * fill_ratio

        if self._depth_invariant_max_norm:
            imp = scores * m_f if m_f is not None else scores
            pos_f = (
                ((imp > 0.0) & (m_f > 0.5)).to(dtype=scores.dtype)
                if m_f is not None
                else (imp > 0.0).to(dtype=scores.dtype)
            )
            max_val = imp.max()
            has_sig = (max_val > 1.0e-30).to(dtype=scores.dtype)
            inv_max = has_sig / max_val.clamp(min=1.0e-30)
            imp_n = imp * inv_max
            n_pos = pos_f.sum().clamp(min=1.0)
            mu = (imp_n * pos_f).sum() / n_pos
            diff = (imp_n - mu) * pos_f
            sigma = torch.sqrt((diff * diff).sum() / n_pos + self._eps)
            excess = torch.relu((imp_n - mu) / (sigma + self._eps) - tau_eff) * has_sig
            if m_f is not None:
                excess = excess * m_f
            s_hat = torch.tanh(excess) if self._squash_tanh else excess
            return s_hat * scale

        if m_f is None and not self._positive_support:
            mean_s = scores.mean()
            std_s = torch.std(scores, correction=0)
            sigma_eff = torch.maximum(std_s, self._kappa_floor * mean_s + self._eps)
            excess = torch.relu((scores - mean_s) / sigma_eff - tau_eff)
            s_hat = torch.tanh(excess) if self._squash_tanh else excess
            return s_hat * scale

        sup_bool = scores > self._positive_threshold if self._positive_support else torch.ones_like(
            scores, dtype=torch.bool
        )
        if m_f is not None:
            sup_bool = sup_bool & (m_f > 0.5)
        sup_f = sup_bool.to(dtype=scores.dtype)
        cnt = sup_f.sum()
        has_sup = (cnt > 0.5).to(dtype=scores.dtype)
        safe_cnt = cnt.clamp(min=1.0)
        mean_s = (scores * sup_f).sum() / safe_cnt
        diff = (scores - mean_s) * sup_f
        std_s = torch.sqrt((diff * diff).sum() / safe_cnt)
        sigma_eff = torch.maximum(std_s, self._kappa_floor * mean_s + self._eps)
        excess = torch.relu((scores - mean_s) / sigma_eff - tau_eff) * sup_f * has_sup
        s_hat = torch.tanh(excess) if self._squash_tanh else excess
        return s_hat * scale
