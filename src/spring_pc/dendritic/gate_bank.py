"""Unified Dendritic Cosine-Prototype Gate Bank (Vision MLP, LM FFN, LM ReadoutBias)."""

from __future__ import annotations

import torch
from torch import Tensor

from spring_pc.utils.seeding import resolve_device


class DendriticGateBank:
    """Reusable, strictly local cosine-prototype dendritic gate state machine (zero autograd).

    Eliminates all duplication between Vision ``DendriticCosGate``, Phase 3 ``Dendritic-FFN``,
    and ``DendriticReadoutBias``:
    - Maintains unit cosine keys ``[n_units, key_dim]``, ``key_ready``, ``imprinted``,
      permanent Early-Commit latch ``committed``, and commit-only EMA ``adaptive_tau``.
    - Supports both 2D context tensors ``[B, key_dim]`` (Vision MLP) and 3D causal context
      tensors ``[B, S, key_dim]`` (Causal Transformer FFN & Readout).
    - Guarantees exact ``0.000000`` locked key drift and ``0.000000`` locked threshold drift
      once ``committed[i] == True``.
    """

    @torch.no_grad()
    def __init__(
        self,
        n_units: int,
        key_dim: int,
        *,
        gamma_d: float = 12.0,
        tau_d: float = 0.18,
        eta_p: float = 0.05,
        tau_lock: float = 0.45,
        adaptive_threshold: bool = True,
        tau_margin: float = 1.75,
        tau_min: float = 0.25,
        tau_max: float = 0.90,
        tau_ema_alpha: float = 0.05,
        tau_min_steps: int = 15,
        eps: float = 1e-8,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if n_units < 1 or key_dim < 1:
            raise ValueError(f"n_units and key_dim must be >= 1, got ({n_units}, {key_dim})")
        if gamma_d <= 0.0:
            raise ValueError(f"gamma_d must be > 0, got {gamma_d}")
        if eta_p < 0.0:
            raise ValueError(f"eta_p must be >= 0, got {eta_p}")
        if not (0.0 < tau_lock <= 1.0):
            raise ValueError(f"tau_lock must be in (0, 1], got {tau_lock}")
        if not (-1.0 <= tau_min <= tau_max <= 1.0):
            raise ValueError(f"Require -1 <= tau_min <= tau_max <= 1, got ({tau_min}, {tau_max})")

        self.n_units = int(n_units)
        self.key_dim = int(key_dim)
        self.gamma_d = float(gamma_d)
        self.tau_d = float(tau_d)
        self.eta_p = float(eta_p)
        self.tau_lock = float(tau_lock)
        self.adaptive_threshold = bool(adaptive_threshold)
        self.tau_margin = float(tau_margin)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.tau_ema_alpha = float(tau_ema_alpha)
        self.tau_min_steps = int(tau_min_steps)
        self.eps = float(eps)
        self.device = resolve_device(device)
        self.dtype = dtype

        init_tau = self.tau_min if self.adaptive_threshold else self.tau_d
        self.keys: Tensor = torch.zeros(
            (self.n_units, self.key_dim), dtype=dtype, device=self.device
        )
        self.key_ready: Tensor = torch.zeros((self.n_units,), dtype=torch.bool, device=self.device)
        self.imprinted: Tensor = torch.zeros((self.n_units,), dtype=torch.bool, device=self.device)
        self.committed: Tensor = torch.zeros((self.n_units,), dtype=torch.bool, device=self.device)

        self.cos_ema_mean: Tensor = torch.zeros((self.n_units,), dtype=dtype, device=self.device)
        self.cos_ema_var: Tensor = torch.zeros((self.n_units,), dtype=dtype, device=self.device)
        self.cos_ema_steps: Tensor = torch.zeros(
            (self.n_units,), dtype=torch.long, device=self.device
        )
        self.adaptive_tau: Tensor = torch.full(
            (self.n_units,), init_tau, dtype=dtype, device=self.device
        )

    @staticmethod
    @torch.no_grad()
    def normalize_vectors(
        x: Tensor,
        *,
        zero_center: bool = True,
        valid_mask: Tensor | None = None,
        eps: float = 1e-8,
    ) -> Tensor:
        """Unit-normalize ``[B, D]`` (or ``[D]``) vectors with optional masked zero-centering."""
        is_1d = x.ndim == 1
        v = x.unsqueeze(0) if is_1d else x
        if zero_center:
            if valid_mask is not None:
                m = valid_mask.to(device=v.device, dtype=v.dtype)
                n_val = float(m.sum().item())
                if n_val > 0.0:
                    mean_v = (v * m.unsqueeze(0)).sum(dim=-1, keepdim=True) / n_val
                    v = (v - mean_v) * m.unsqueeze(0)
                else:
                    v = torch.zeros_like(v)
            else:
                v = v - v.mean(dim=-1, keepdim=True)
        elif valid_mask is not None:
            v = v * valid_mask.to(device=v.device, dtype=v.dtype).unsqueeze(0)

        norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        out: Tensor = v / (norms + eps)
        return out.squeeze(0) if is_1d else out

    @torch.no_grad()
    def latch_committed(
        self,
        rigidity: Tensor,
        *,
        awake_mask: Tensor | None = None,
        zero_sync: bool = False,
    ) -> Tensor:
        """Permanently latch ``committed[i]`` and lock ``adaptive_tau[i]`` at commit transition."""
        cond = self.key_ready & (rigidity >= self.tau_lock)
        if self.adaptive_threshold:
            cond = cond & (self.cos_ema_steps >= self.tau_min_steps)
        if awake_mask is not None:
            cond = cond & (awake_mask > 0.5)
        newly = cond & (~self.committed)
        if self.adaptive_threshold and (zero_sync or bool(newly.any().item())):
            tau_cand = torch.clamp(
                self.cos_ema_mean - self.tau_margin * torch.sqrt(self.cos_ema_var + 1e-6),
                min=self.tau_min,
                max=self.tau_max,
            )
            self.adaptive_tau.copy_(torch.where(newly, tau_cand, self.adaptive_tau))
        self.committed.copy_(self.committed | cond)
        return newly

    @torch.no_grad()
    def effective_flex(self, rigidity: Tensor) -> Tensor:
        """Return ``0`` for committed units else ``clamp(1 - R / tau_lock, 0, 1)^2``."""
        scaled = torch.clamp(
            1.0 - rigidity.to(device=self.device, dtype=self.dtype) / self.tau_lock,
            min=0.0,
            max=1.0,
        )
        flex_sq = scaled * scaled
        return torch.where(self.committed, torch.zeros_like(flex_sq), flex_sq)

    @torch.no_grad()
    def compute_gate(
        self,
        u_ctx: Tensor,
        rigidity: Tensor,
        *,
        awake_mask: Tensor | None = None,
        zero_sync: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Compute ``(gate, sim)`` for 2D ``[B, D]`` or 3D ``[B, S, D]`` unit context inputs."""
        u = u_ctx.to(device=self.device, dtype=self.dtype)
        self.latch_committed(rigidity, awake_mask=awake_mask, zero_sync=zero_sync)

        if u.ndim == 2:
            sim = u @ self.keys.T  # [B, U]
            view_shape: tuple[int, ...] = (1, self.n_units)
        elif u.ndim == 3:
            sim = torch.einsum("bsd,ud->bsu", u, self.keys)  # [B, S, U]
            view_shape = (1, 1, self.n_units)
        else:
            raise ValueError(f"Expected 2D or 3D context tensor, got shape {tuple(u.shape)}")

        tau_eff: Tensor | float = (
            self.adaptive_tau.view(*view_shape) if self.adaptive_threshold else self.tau_d
        )
        g_sel = torch.tanh(self.gamma_d * torch.relu(sim - tau_eff))

        eff_flex = self.effective_flex(rigidity)
        eff_floor = torch.where(self.imprinted, torch.zeros_like(eff_flex), eff_flex).view(
            *view_shape
        )
        gate = eff_floor + (1.0 - eff_floor) * g_sel
        gate = torch.where(self.key_ready.view(*view_shape), gate, torch.ones_like(gate))
        if awake_mask is not None:
            gate = gate * awake_mask.to(device=self.device, dtype=self.dtype).view(*view_shape)
        return gate, sim

    @torch.no_grad()
    def imprint_unit(
        self,
        unit_idx: int,
        key_vec: Tensor,
        *,
        zero_center: bool = True,
        valid_mask: Tensor | None = None,
        mark_imprinted: bool = True,
    ) -> None:
        """Directly initialize/imprint one unit's dendritic key and reset EMA trackers."""
        k = key_vec.detach().clone().to(device=self.device, dtype=self.dtype)
        if zero_center:
            if valid_mask is not None:
                m = valid_mask.to(device=self.device, dtype=self.dtype)
                n_m = float(m.sum().item())
                if n_m > 0.0:
                    k = (k - (k * m).sum() / n_m) * m
            else:
                k = k - k.mean()
        elif valid_mask is not None:
            k = k * valid_mask.to(device=self.device, dtype=self.dtype)
        norm = float(torch.linalg.vector_norm(k).item())
        if norm > self.eps:
            k = k / norm

        self.keys[unit_idx].copy_(k)
        self.key_ready[unit_idx] = True
        self.imprinted[unit_idx] = mark_imprinted
        self.committed[unit_idx] = False
        self.cos_ema_mean[unit_idx] = 0.0
        self.cos_ema_var[unit_idx] = 0.0
        self.cos_ema_steps[unit_idx] = 0
        self.adaptive_tau[unit_idx] = self.tau_min if self.adaptive_threshold else self.tau_d

    @torch.no_grad()
    def update_ema_and_keys(
        self,
        u_flat: Tensor,
        sim_flat: Tensor | None,
        weights_flat: Tensor,
        rigidity: Tensor,
        *,
        awake_mask: Tensor | None = None,
        zero_center: bool = True,
        key_mask: Tensor | None = None,
        allow_centroid_init: bool = True,
        zero_sync: bool = False,
    ) -> None:
        """Update uncommitted cosine EMAs & excitatory dendritic keys (0.000000 locked drift)."""
        w_act = weights_flat.to(device=self.device, dtype=self.dtype)
        if awake_mask is not None:
            w_act = w_act * awake_mask.to(device=self.device, dtype=self.dtype).unsqueeze(0)
        act_sum = w_act.sum(dim=0)  # [U]
        active_units = act_sum > 1e-6
        if awake_mask is not None:
            active_units = active_units & (awake_mask > 0.5)

        # 1. Self-calibrated cosine EMA strictly on uncommitted key_ready units
        if self.adaptive_threshold and sim_flat is not None and (
            zero_sync or bool(active_units.any().item())
        ):
            calib_mask = active_units & self.key_ready & (~self.committed)
            if zero_sync or bool(calib_mask.any().item()):
                s_f = sim_flat.to(device=self.device, dtype=self.dtype)
                w_norm = w_act / (act_sum.unsqueeze(0) + self.eps)
                b_mu = (w_norm * s_f).sum(dim=0)
                b_var = (w_norm * (s_f - b_mu.unsqueeze(0)).square()).sum(dim=0)

                first = calib_mask & (self.cos_ema_steps == 0)
                cont = calib_mask & (self.cos_ema_steps > 0)
                a = self.tau_ema_alpha
                mu_cont = (1.0 - a) * self.cos_ema_mean + a * b_mu
                var_cont = (1.0 - a) * self.cos_ema_var + a * b_var
                self.cos_ema_mean.copy_(
                    torch.where(first, b_mu, torch.where(cont, mu_cont, self.cos_ema_mean))
                )
                self.cos_ema_var.copy_(
                    torch.where(first, b_var, torch.where(cont, var_cont, self.cos_ema_var))
                )
                self.cos_ema_steps.add_(calib_mask.to(dtype=torch.long))

        self.latch_committed(rigidity, awake_mask=awake_mask, zero_sync=zero_sync)
        if not zero_sync and not bool(active_units.any().item()):
            return

        # 2. Excitatory activity-weighted prototype centroid u_bar [U, key_dim]
        u_f = u_flat.to(device=self.device, dtype=self.dtype)
        u_bar = (w_act.T @ u_f) / (act_sum.unsqueeze(1) + self.eps)
        u_bar = self._project_rows(
            u_bar, zero_center=zero_center, key_mask=key_mask, zero_sync=zero_sync
        )
        u_norms = torch.linalg.vector_norm(u_bar, dim=1, keepdim=True)
        valid_u = active_units & (u_norms.squeeze(1) > self.eps)
        if not zero_sync and not bool(valid_u.any().item()):
            return

        init_mask = (
            valid_u & (~self.key_ready) if allow_centroid_init else torch.zeros_like(valid_u)
        )
        if allow_centroid_init and (zero_sync or bool(init_mask.any().item())):
            u_init = u_bar / (u_norms + self.eps)
            self.keys.copy_(torch.where(init_mask.unsqueeze(1), u_init, self.keys))
            self.key_ready.copy_(self.key_ready | init_mask)
            self.latch_committed(rigidity, awake_mask=awake_mask, zero_sync=zero_sync)

        eff_flex = self.effective_flex(rigidity)
        upd_mask = valid_u & self.key_ready & (~init_mask) & (~self.committed) & (eff_flex > 0.0)
        if self.eta_p > 0.0 and (zero_sync or bool(upd_mask.any().item())):
            sc = (self.eta_p * eff_flex).unsqueeze(1)
            k_cand = self.keys + sc * (u_bar - self.keys)
            k_cand = self._project_rows(
                k_cand, zero_center=zero_center, key_mask=key_mask, zero_sync=zero_sync
            )
            k_norms = torch.linalg.vector_norm(k_cand, dim=1, keepdim=True)
            safe_upd = upd_mask & (k_norms.squeeze(1) > self.eps)
            k_unit = k_cand / k_norms.clamp(min=self.eps)
            self.keys.copy_(torch.where(safe_upd.unsqueeze(1), k_unit, self.keys))

    def _project_rows(
        self,
        mat: Tensor,
        *,
        zero_center: bool,
        key_mask: Tensor | None,
        zero_sync: bool = False,
    ) -> Tensor:
        if zero_center:
            if key_mask is not None:
                m = key_mask.to(device=mat.device, dtype=mat.dtype)
                if zero_sync:
                    n_m_t = m.sum().clamp(min=1.0)
                    has_m = (m.sum() > 0.5).to(dtype=mat.dtype)
                    return (
                        (mat - (mat * m.unsqueeze(0)).sum(dim=1, keepdim=True) / n_m_t)
                        * m.unsqueeze(0)
                        * has_m
                    )
                n_m = float(m.sum().item())
                if n_m > 0.0:
                    return (
                        mat - (mat * m.unsqueeze(0)).sum(dim=1, keepdim=True) / n_m
                    ) * m.unsqueeze(0)
                return torch.zeros_like(mat)
            return mat - mat.mean(dim=1, keepdim=True)
        if key_mask is not None:
            return mat * key_mask.to(device=mat.device, dtype=mat.dtype).unsqueeze(0)
        return mat
