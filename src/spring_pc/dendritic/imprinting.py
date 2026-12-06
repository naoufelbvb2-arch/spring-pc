"""Composable Zero-Shock Imprinting strategies (MLP, FFN, ReadoutBias; Phase 4 Adapter ready)."""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import sample_normal


@torch.no_grad()
def greedy_farthest_cosine_select(unit_vectors: Tensor, k: int) -> list[int]:
    """Select ``k`` diverse rows from ``unit_vectors`` ``[M, d]`` starting from index 0."""
    m = int(unit_vectors.shape[0])
    if m == 0 or k <= 0:
        return []
    k_eff = min(k, m)
    selected: list[int] = [0]
    if k_eff == 1:
        return selected

    max_cos = unit_vectors @ unit_vectors[0]
    max_cos[0] = float("inf")
    for _ in range(1, k_eff):
        best_idx = int(torch.argmin(max_cos).item())
        selected.append(best_idx)
        new_cos = unit_vectors @ unit_vectors[best_idx]
        max_cos = torch.maximum(max_cos, new_cos)
        for s in selected:
            max_cos[s] = float("inf")
    return selected


@torch.no_grad()
def select_error_diverse_prototypes(
    ctx_pool: Tensor,
    err_pool: Tensor,
    k: int,
    *,
    cand_mult: int = 4,
    min_cands: int = 256,
    diversity_weight: float = 0.35,
    mark_first_used: bool = False,
) -> list[int]:
    """Error-ranked greedy diverse context prototype selector for LM FFN & Readout waves."""
    n_pool = int(ctx_pool.shape[0])
    if n_pool == 0 or k <= 0:
        return []
    top_cand_n = min(n_pool, max(k * cand_mult, min_cands))
    _, top_idx = torch.topk(err_pool, k=top_cand_n)
    chosen: list[int] = []
    chosen_vecs: list[Tensor] = []
    used: set[int] = set()
    for ci in range(k):
        if ci == 0 or len(chosen_vecs) == 0:
            if mark_first_used:
                used.add(0)
            pick = int(top_idx[0].item())
        else:
            cand_u = ctx_pool[top_idx]
            prev_stack = torch.stack(chosen_vecs, dim=0)
            max_cos = (cand_u @ prev_stack.T).max(dim=1).values
            score = (
                err_pool[top_idx] / (err_pool[top_idx].max() + 1e-8)
                - diversity_weight * max_cos
            )
            for u_i in used:
                score[u_i] = -1e9
            best_pos = int(torch.argmax(score).item())
            used.add(best_pos)
            pick = int(top_idx[best_pos].item())
        chosen.append(pick)
        chosen_vecs.append(ctx_pool[pick])
    return chosen


@torch.no_grad()
def mean_pairwise_cosine(rows: Tensor, eps: float = 1e-8) -> float:
    """Compute mean off-diagonal pairwise cosine similarity of ``rows`` ``[K, d]``."""
    k = int(rows.shape[0])
    if k < 2:
        return 0.0
    norms = torch.linalg.vector_norm(rows, dim=1, keepdim=True)
    unit = rows / (norms + eps)
    sim = unit @ unit.T
    mask = ~torch.eye(k, dtype=torch.bool, device=rows.device)
    return float(sim[mask].mean().item())


@runtime_checkable
class ImprintStrategy(Protocol):
    """Composable newborn parameter + dendritic key imprinting strategy (Phase 4 seam)."""

    @property
    def name(self) -> str: ...


class MLPSomaticImprint:
    """Vision MLP Activity-Matched Zero-Shock Somatic + Dendritic Key Imprinting."""

    def __init__(
        self,
        *,
        sigma_jit: float = 0.05,
        target_mu: float | None = 1.0,
        min_input_norm: float = 1e-3,
        candidate_multiplier: int = 4,
        zero_mean: bool = False,
        eps: float = 1e-8,
    ) -> None:
        self.sigma_jit = sigma_jit
        self.target_mu = target_mu
        self.min_input_norm = min_input_norm
        self.candidate_multiplier = candidate_multiplier
        self.zero_mean = zero_mean
        self.eps = eps

    @property
    def name(self) -> str:
        return "mlp_somatic"

    @staticmethod
    def _center_on_mask(vec: Tensor, mask: Tensor) -> Tensor:
        n_act = float(mask.sum().item())
        if n_act <= 0.0:
            return torch.zeros_like(vec)
        if vec.ndim == 2:
            mean = (vec * mask.unsqueeze(0)).sum(dim=1, keepdim=True) / n_act
            return (vec - mean) * mask.unsqueeze(0)
        mean_1d = (vec * mask).sum() / n_act
        return (vec - mean_1d) * mask

    @torch.no_grad()
    def imprint(
        self,
        *,
        W_in: TriStateParam,
        b_in: TriStateParam,
        W_out: TriStateParam,
        bank: DendriticGateBank | None,
        newborn_indices: list[int],
        h_prev: Tensor,
        epsilon_l: Tensor,
        m_l: Tensor,
        m_prev: Tensor,
        u_hat: Tensor | None,
        layer_idx: int = 0,
        center_hidden_keys: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], float]:
        """Awaken MLP newborns with Activity-Matched Zero-Shock Imprinting (exact 0.0 shock)."""
        k_req = len(newborn_indices)
        if k_req == 0:
            return [], 0.0

        use_dendritic = bank is not None and u_hat is not None
        dendritic_hidden = use_dendritic and (layer_idx >= 1)
        center_somatic = (self.zero_mean or use_dendritic) and (
            not dendritic_hidden or center_hidden_keys
        )
        m_prev_f = m_prev.to(device=h_prev.device, dtype=h_prev.dtype)

        h_act = h_prev * m_prev_f.unsqueeze(0)
        h_feat = self._center_on_mask(h_act, m_prev_f) if center_somatic else h_act
        h_norms = torch.linalg.vector_norm(h_feat, dim=1)
        valid_mask = h_norms > self.min_input_norm
        if use_dendritic:
            assert u_hat is not None
            valid_mask = valid_mask & (torch.linalg.vector_norm(u_hat, dim=1) > self.min_input_norm)
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        b_valid = int(valid_idx.numel())
        if b_valid == 0:
            return [], 0.0

        eps_valid = epsilon_l[valid_idx] * m_l.unsqueeze(0)
        q = (eps_valid * eps_valid).sum(dim=1)
        if use_dendritic and float(q.mean().item()) < 1e-6:
            assert bank is not None and u_hat is not None
            u_val = u_hat[valid_idx]
            u_val = u_val / (torch.linalg.vector_norm(u_val, dim=1, keepdim=True) + self.eps)
            awake_ready = (m_l > 0.5) & bank.key_ready
            if bool(awake_ready.any().item()):
                max_sim = (u_val @ bank.keys[awake_ready].T).max(dim=1).values
                q = 1.0 - max_sim
            else:
                q = torch.ones((b_valid,), dtype=u_val.dtype, device=u_val.device)

        m_cand = min(b_valid, self.candidate_multiplier * k_req)
        _, top_order = torch.topk(q, k=m_cand, largest=True, sorted=True)
        cand_batch_idx = valid_idx[top_order]

        h_cand_raw = h_act[cand_batch_idx]
        h_cand_feat = h_feat[cand_batch_idx]
        h_cand_norms = h_norms[cand_batch_idx]
        h_cand_unit = h_cand_feat / (h_cand_norms.unsqueeze(1) + self.eps)

        if use_dendritic:
            assert u_hat is not None
            u_cand = u_hat[cand_batch_idx]
            u_cand_unit = u_cand / (
                torch.linalg.vector_norm(u_cand, dim=1, keepdim=True) + self.eps
            )
            sel_local = greedy_farthest_cosine_select(u_cand_unit, k_req)
        else:
            u_cand_unit = h_cand_unit
            sel_local = greedy_farthest_cosine_select(h_cand_unit, k_req)

        chosen_newborns = newborn_indices[: len(sel_local)]
        w_in_f32 = W_in.weight_f32()
        awake_bool = m_l > 0.5
        if bool(awake_bool.any().item()):
            awake_rows = w_in_f32[awake_bool] * m_prev.unsqueeze(0)
            sorted_norms, _ = torch.sort(torch.linalg.vector_norm(awake_rows, dim=1))
            r_bar = float(sorted_norms[(int(sorted_norms.numel()) - 1) // 2].item())
        else:
            r_bar = 1.0
        if r_bar < 1e-6:
            r_bar = math.sqrt(2.0 / max(1.0, float(m_prev.sum().item())))

        imprinted_rows: list[Tensor] = []
        imprinted_keys: list[Tensor] = []
        m_prev_w = m_prev.to(device=w_in_f32.device, dtype=w_in_f32.dtype)
        for slot_idx, ir in enumerate(chosen_newborns):
            cand_pos = sel_local[slot_idx]
            h_hat = u_cand_unit[cand_pos] if dendritic_hidden else h_cand_unit[cand_pos]
            h_raw = h_cand_raw[cand_pos]
            support_mask = (
                (h_hat.abs() > 1e-8).to(dtype=w_in_f32.dtype) * m_prev_w
                if (dendritic_hidden and not center_hidden_keys)
                else m_prev_w
            )

            if self.sigma_jit > 0.0:
                zeta = (
                    sample_normal(
                        h_hat.shape,
                        mean=0.0,
                        std=1.0,
                        dtype=h_hat.dtype,
                        device=h_hat.device,
                        generator=generator,
                    )
                    * support_mask
                )
                if center_somatic:
                    zeta = self._center_on_mask(zeta, support_mask)
                proj = torch.dot(zeta, h_hat)
                zeta_perp = (zeta - proj * h_hat) * support_mask
                if center_somatic:
                    zeta_perp = self._center_on_mask(zeta_perp, support_mask)
                z_norm = float(torch.linalg.vector_norm(zeta_perp).item())
                zeta_perp = zeta_perp / z_norm if z_norm > self.eps else torch.zeros_like(h_hat)
                v_tilde = h_hat + self.sigma_jit * zeta_perp
            else:
                v_tilde = h_hat

            v_masked = (
                self._center_on_mask(v_tilde, support_mask)
                if center_somatic
                else (v_tilde * support_mask)
            )
            w_unit = v_masked / (torch.linalg.vector_norm(v_masked) + self.eps)
            if self.target_mu is not None and use_dendritic:
                proj_mu = max(float(torch.dot(w_unit, h_raw).item()), 1e-6)
                r_imprint = min(r_bar, self.target_mu / proj_mu)
            else:
                r_imprint = r_bar
            w_init = r_imprint * w_unit

            W_in.set_row_imprinted(ir, w_init)
            b_in.set_scalar_imprinted(ir, 0.0)
            W_out.zero_slice(dim=1, indices=torch.tensor([ir], device=W_out.device))

            if use_dendritic:
                assert bank is not None
                zero_c = (layer_idx == 0) or center_hidden_keys
                bank.imprint_unit(
                    ir,
                    u_cand_unit[cand_pos],
                    zero_center=zero_c,
                    valid_mask=None if layer_idx == 0 else m_prev_w,
                    mark_imprinted=True,
                )
                imprinted_keys.append(bank.keys[ir].clone())

            m_l[ir] = 1.0
            imprinted_rows.append(w_init)

        div_src = imprinted_keys if imprinted_keys else imprinted_rows
        return chosen_newborns, mean_pairwise_cosine(torch.stack(div_src, dim=0), eps=self.eps)

    @torch.no_grad()
    def imprint_random(
        self,
        *,
        W_in: TriStateParam,
        b_in: TriStateParam,
        W_out: TriStateParam,
        newborn_indices: list[int],
        m_l: Tensor,
        m_prev: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], float]:
        """Random-init neurogenesis ablation (Kaiming incoming + exact Zero-Shock outgoing)."""
        if not newborn_indices:
            return [], 0.0
        m_prev_f = m_prev.to(device=W_in.device, dtype=torch.float32)
        std = math.sqrt(2.0 / max(1.0, float(m_prev_f.sum().item())))
        rows: list[Tensor] = []
        for ir in newborn_indices:
            w_init = (
                sample_normal(
                    (W_in.shape[1],),
                    mean=0.0,
                    std=std,
                    dtype=torch.float32,
                    device=W_in.device,
                    generator=generator,
                )
                * m_prev_f
            )
            W_in.set_row_imprinted(ir, w_init)
            b_in.set_scalar_imprinted(ir, 0.0)
            W_out.zero_slice(dim=1, indices=torch.tensor([ir], device=W_out.device))
            m_l[ir] = 1.0
            rows.append(w_init)
        return list(newborn_indices), mean_pairwise_cosine(torch.stack(rows, dim=0), eps=self.eps)


class FFNImprint:
    """Causal-Transformer Dendritic-FFN Activity-Matched Zero-Shock Imprinting."""

    def __init__(
        self,
        *,
        imprint_target_mu: float = 1.0,
        sigma_jit: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        self.imprint_target_mu = imprint_target_mu
        self.sigma_jit = sigma_jit
        self.eps = eps

    @property
    def name(self) -> str:
        return "ffn_somatic"

    @torch.no_grad()
    def imprint(
        self,
        *,
        W_up: TriStateParam,
        b_up: TriStateParam,
        W_down: TriStateParam,
        bank: DendriticGateBank,
        awake_mask: Tensor,
        act_ema: Tensor,
        newborns: Tensor,
        ctx_pool: Tensor,
        u_in_pool: Tensor,
        err_pool: Tensor,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Imprint ``newborns`` with context keys + activity-matched ``W_up`` + zero ``W_down``."""
        k = int(newborns.numel())
        if k == 0:
            return []
        chosen = select_error_diverse_prototypes(
            ctx_pool, err_pool, k, cand_mult=4, min_cands=256, mark_first_used=False
        )
        w_up_f32 = W_up.weight_f32()
        awake_rows = w_up_f32[awake_mask > 0.5]
        mean_row_norm = (
            float(torch.linalg.vector_norm(awake_rows, dim=1).mean().item())
            if awake_rows.numel() > 0
            else 1.0
        )
        d_ctx = int(ctx_pool.shape[1])
        d_model = int(u_in_pool.shape[1])
        dev = bank.device

        awakened: list[int] = []
        for slot_i, pool_idx in enumerate(chosen):
            j = int(newborns[slot_i].item())
            k_vec = ctx_pool[pool_idx].clone()
            if self.sigma_jit > 0.0:
                k_vec = k_vec + sample_normal(
                    (d_ctx,), std=self.sigma_jit, device=dev, generator=generator
                )
            bank.imprint_unit(j, k_vec, zero_center=True, mark_imprinted=True)
            act_ema[j] = 0.0

            h_raw = u_in_pool[pool_idx]
            w_dir = h_raw - h_raw.mean()
            if self.sigma_jit > 0.0:
                w_dir = w_dir + sample_normal(
                    (d_model,), std=self.sigma_jit, device=dev, generator=generator
                )
                w_dir = w_dir - w_dir.mean()
            wn = float(torch.linalg.vector_norm(w_dir).item())
            w_unit = w_dir / wn if wn > self.eps else torch.zeros_like(w_dir)
            proj = max(float(torch.dot(w_unit, h_raw).item()), 1e-6)
            r_imp = min(mean_row_norm, self.imprint_target_mu / proj)
            W_up.set_row_imprinted(j, r_imp * w_unit)
            b_up.set_scalar_imprinted(j, 0.0)
            W_down.zero_slice(dim=1, indices=torch.tensor([j], device=W_down.device))
            awake_mask[j] = 1.0
            awakened.append(j)
        return awakened


class ReadoutBiasImprint:
    """Context-Routed DendriticReadoutBias Zero-Shock Imprinting (5.0 B/p, Fix #24B)."""

    def __init__(self, *, sigma_jit: float = 0.05, eps: float = 1e-8) -> None:
        self.sigma_jit = sigma_jit
        self.eps = eps

    @property
    def name(self) -> str:
        return "readout_bias"

    @torch.no_grad()
    def initialize_uninit_slots(
        self,
        *,
        bank: DendriticGateBank,
        uninit_idx: Tensor,
        ctx_pool: Tensor,
        err_pool: Tensor,
        generator: torch.Generator | None = None,
    ) -> None:
        """Centroid-anchored diverse step-1 initialization for initial awake readout slots."""
        k = int(uninit_idx.numel())
        if k == 0:
            return
        chosen = select_error_diverse_prototypes(
            ctx_pool, err_pool, k, cand_mult=8, min_cands=128, mark_first_used=True
        )
        u_cent = self._error_centroid(ctx_pool, err_pool)
        d_ctx = int(ctx_pool.shape[1])
        for slot_i, pool_idx in enumerate(chosen):
            j = int(uninit_idx[slot_i].item())
            k_vec = 0.75 * u_cent + 0.25 * ctx_pool[pool_idx]
            if self.sigma_jit > 0.0:
                k_vec = k_vec + sample_normal(
                    (d_ctx,), std=self.sigma_jit, device=bank.device, generator=generator
                )
            bank.imprint_unit(j, k_vec, zero_center=True, mark_imprinted=False)

    @torch.no_grad()
    def imprint(
        self,
        *,
        B_read: TriStateParam,
        bank: DendriticGateBank,
        awake_mask: Tensor,
        act_ema: Tensor,
        newborns: Tensor,
        ctx_pool: Tensor,
        err_pool: Tensor,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Awaken newborn readout slots with exact ``B_read[j, :] = 0.0`` Zero-Shock."""
        k = int(newborns.numel())
        if k == 0:
            return []
        chosen = select_error_diverse_prototypes(
            ctx_pool, err_pool, k, cand_mult=8, min_cands=128, mark_first_used=True
        )
        u_cent = self._error_centroid(ctx_pool, err_pool)
        d_ctx = int(ctx_pool.shape[1])
        awakened: list[int] = []
        for slot_i, pool_idx in enumerate(chosen):
            j = int(newborns[slot_i].item())
            k_vec = 0.25 * u_cent + 0.75 * ctx_pool[pool_idx]
            if self.sigma_jit > 0.0:
                k_vec = k_vec + sample_normal(
                    (d_ctx,), std=self.sigma_jit, device=bank.device, generator=generator
                )
            bank.imprint_unit(j, k_vec, zero_center=True, mark_imprinted=True)
            act_ema[j] = 0.0
            B_read.zero_slice(dim=0, indices=torch.tensor([j], device=B_read.device))
            awake_mask[j] = 1.0
            awakened.append(j)
        return awakened

    def _error_centroid(self, ctx_pool: Tensor, err_pool: Tensor) -> Tensor:
        ew = err_pool.unsqueeze(1) + 1e-3
        u_cent = (ew * ctx_pool).sum(dim=0) / ew.sum()
        u_cent = u_cent - u_cent.mean()
        cn = float(torch.linalg.vector_norm(u_cent).item())
        return u_cent / cn if cn > self.eps else u_cent
