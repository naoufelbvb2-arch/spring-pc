"""Unified zero-autograd TriStateParam (12.0 B/p fp32 & 5.0 B/p compressed, Vision + LM)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend, get_backend
from spring_pc.synapse.quant import CompressedTriStateTensor
from spring_pc.synapse.rms import LayerwiseRMS, RMSState
from spring_pc.utils.seeding import sample_normal


class TriStateParam:
    """Single canonical Tri-State Bayesian Elastic parameter ``(W, W0, Lambda)``.

    Shared identically by both Vision MLPs (``SpringPCLayer``) and Causal Transformers
    (``SpringPCSeqLM``), with backend-dispatched semi-implicit & Kalman updates:
    - ``compressed=False``: ``float32`` ``(W, W0, Lambda)`` = exact ``12.0 B/param``.
    - ``compressed=True``: ``CompressedTriStateTensor`` (``fp16`` ``W/W0`` + ``Log-uint8``
      ``Lambda``) = exact ``5.0 B/param`` (`2.40x` reduction, `0.000000` ceiling drift).
    """

    def __init__(
        self,
        name: str,
        init_w: Tensor,
        *,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        sr_generator: torch.Generator | None = None,
    ) -> None:
        self.name = name
        self.lambda_max = lambda_max
        self.compressed = compressed
        self.rms_state = RMSState()

        w_src = init_w.detach().clone().to(dtype=torch.float32)
        if w_src.requires_grad:
            w_src = w_src.detach()
        self._backend: SpringBackend = (
            get_backend(backend, device=w_src.device) if isinstance(backend, str) else backend
        )

        self._compressed_buf: CompressedTriStateTensor | None
        self._W_f32: Tensor | None
        self._W0_f32: Tensor | None
        self._Lam_f32: Tensor | None

        if compressed:
            self._compressed_buf = CompressedTriStateTensor.from_float32(
                w_src,
                lambda_max=lambda_max,
                device=w_src.device,
                generator=sr_generator,
            )
            self._W_f32 = None
            self._W0_f32 = None
            self._Lam_f32 = None
        else:
            self._compressed_buf = None
            self._W_f32 = w_src
            self._W0_f32 = w_src.clone()
            self._Lam_f32 = torch.zeros_like(w_src)

    @property
    def backend(self) -> SpringBackend:
        return self._backend

    @property
    def shape(self) -> tuple[int, ...]:
        if self._compressed_buf is not None:
            return self._compressed_buf.shape
        assert self._W_f32 is not None
        return tuple(int(s) for s in self._W_f32.shape)

    @property
    def numel(self) -> int:
        if self._compressed_buf is not None:
            return self._compressed_buf.numel
        assert self._W_f32 is not None
        return int(self._W_f32.numel())

    @property
    def device(self) -> torch.device:
        if self._compressed_buf is not None:
            return self._compressed_buf.device
        assert self._W_f32 is not None
        return self._W_f32.device

    @property
    def resident_bytes(self) -> int:
        if self._compressed_buf is not None:
            return self._compressed_buf.resident_bytes
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        return (
            int(self._W_f32.numel()) * self._W_f32.element_size()
            + int(self._W0_f32.numel()) * self._W0_f32.element_size()
            + int(self._Lam_f32.numel()) * self._Lam_f32.element_size()
        )

    @property
    def bytes_per_param(self) -> float:
        return float(self.resident_bytes) / float(max(1, self.numel))

    @property
    def compressed_tensor(self) -> CompressedTriStateTensor | None:
        return self._compressed_buf

    def raw_tensors(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return underlying resident buffers ``(W, W0, Lambda_or_q)``."""
        if self._compressed_buf is not None:
            return (
                self._compressed_buf.W,
                self._compressed_buf.W0,
                self._compressed_buf.Lambda_q,
            )
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        return (self._W_f32, self._W0_f32, self._Lam_f32)

    @torch.no_grad()
    def weight_f32(self) -> Tensor:
        """Return ``float32`` weight tensor (zero-copy in fp32 mode, transient cast in fp16)."""
        if self._compressed_buf is not None:
            return self._compressed_buf.dequantize_W()
        assert self._W_f32 is not None
        return self._W_f32

    @torch.no_grad()
    def anchor_f32(self) -> Tensor:
        if self._compressed_buf is not None:
            return self._compressed_buf.dequantize_W0()
        assert self._W0_f32 is not None
        return self._W0_f32

    @torch.no_grad()
    def lambda_f32(self) -> Tensor:
        if self._compressed_buf is not None:
            return self._compressed_buf.dequantize_Lambda()
        assert self._Lam_f32 is not None
        return self._Lam_f32

    @torch.no_grad()
    def apply_semi_implicit_step(
        self,
        g_force: Tensor,
        eta_eff: float | Tensor,
        *,
        spring_eta: float | None = None,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = False,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Apply semi-implicit elastic integration with caller-provided ``eta_eff``."""
        s_eta = (
            (float(eta_eff.item()) if isinstance(eta_eff, Tensor) else float(eta_eff))
            if spring_eta is None
            else spring_eta
        )
        if self._compressed_buf is not None:
            return self._backend.semi_implicit_compressed(
                self._compressed_buf.W,
                self._compressed_buf.W0,
                self._compressed_buf.Lambda_q,
                g_force,
                eta_eff=eta_eff,
                spring_eta=s_eta,
                lambda_max=self.lambda_max,
                decoupled_decay=decoupled_decay,
                freeze_at_ceiling=freeze_at_ceiling,
                mask=mask,
                generator=generator,
            )
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        return self._backend.semi_implicit_fp32(
            self._W_f32,
            self._W0_f32,
            self._Lam_f32,
            g_force,
            eta_eff=eta_eff,
            spring_eta=s_eta,
            lambda_max=self.lambda_max,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            mask=mask,
        )

    @torch.no_grad()
    def apply_force(
        self,
        g_force: Tensor,
        rms: LayerwiseRMS,
        *,
        weight_decay: float = 0.0,
        spring_eta_mult: float = 25.0,
        freeze_at_ceiling: bool = True,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
        active_denom: Tensor | float | None = None,
        skip_rms: Tensor | bool = False,
    ) -> tuple[Tensor, float]:
        """Run Layerwise RMS + Semi-Implicit Elastic step (Phase 3 LM path)."""
        g_eff = g_force.to(device=self.device, dtype=torch.float32)
        decoupled_decay = (
            rms.eta_w * weight_decay if (weight_decay > 0.0 and len(self.shape) >= 2) else 0.0
        )
        spring_eta = spring_eta_mult * rms.eta_w
        if self._backend.is_zero_sync:
            eta_t = rms.step_tensor(
                self.rms_state,
                g_eff,
                synapse_mask=mask,
                active_denom=active_denom,
                skip_update=skip_rms,
            )
            delta = self.apply_semi_implicit_step(
                g_eff,
                eta_t,
                spring_eta=spring_eta,
                decoupled_decay=decoupled_decay,
                freeze_at_ceiling=freeze_at_ceiling,
                generator=generator,
                mask=mask,
            )
            return delta, 0.0

        act_d = (
            float(active_denom.item())
            if isinstance(active_denom, Tensor)
            else active_denom
        )
        skip_b = bool(skip_rms.item()) if isinstance(skip_rms, Tensor) else bool(skip_rms)
        eta_eff = rms.step(
            self.rms_state,
            g_eff,
            synapse_mask=mask,
            active_denom=act_d,
            skip_update=skip_b,
        )
        delta = self.apply_semi_implicit_step(
            g_eff,
            eta_eff,
            spring_eta=spring_eta,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            generator=generator,
            mask=mask,
        )
        return delta, eta_eff

    @torch.no_grad()
    def apply_fused_force_and_consolidate(
        self,
        g_force: Tensor,
        rms: LayerwiseRMS,
        *,
        weight_decay: float = 0.0,
        spring_eta_mult: float = 25.0,
        freeze_at_ceiling: bool = True,
        g_mat_scale: float = 0.0,
        tau_z0: float = 1.75,
        c_tau: float = 1.5,
        z_eps: float = 1.0e-12,
        mask: Tensor | None = None,
        active_denom: Tensor | float | None = None,
        skip_rms: Tensor | bool = False,
        seed_w: int = 0,
        seed_w0: int = 1,
        seed_lam: int = 2,
        generator: torch.Generator | None = None,
    ) -> None:
        """Zero-Sync fused RMS + Semi-Implicit stretch + optional Kalman/Log-uint8 consolidation."""
        g_eff = g_force.to(device=self.device, dtype=torch.float32)
        eta_t = rms.step_tensor(
            self.rms_state,
            g_eff,
            synapse_mask=mask,
            active_denom=active_denom,
            skip_update=skip_rms,
        )
        decoupled_decay = (
            rms.eta_w * weight_decay if (weight_decay > 0.0 and len(self.shape) >= 2) else 0.0
        )
        spring_eta = spring_eta_mult * rms.eta_w

        if self._compressed_buf is not None:
            self._backend.fused_tri_state_spring_step_compressed(
                self._compressed_buf.W,
                self._compressed_buf.W0,
                self._compressed_buf.Lambda_q,
                g_eff,
                eta_eff=eta_t,
                spring_eta=spring_eta,
                lambda_max=self.lambda_max,
                decoupled_decay=decoupled_decay,
                freeze_at_ceiling=freeze_at_ceiling,
                g_mat_scale=g_mat_scale,
                tau_z0=tau_z0,
                c_tau=c_tau,
                z_eps=z_eps,
                mask=mask,
                seed_w=seed_w,
                seed_w0=seed_w0,
                seed_lam=seed_lam,
                generator=generator,
            )
            return

        # fp32 zero-sync fallback path
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        self._backend.semi_implicit_fp32(
            self._W_f32,
            self._W0_f32,
            self._Lam_f32,
            g_eff,
            eta_eff=eta_t,
            spring_eta=spring_eta,
            lambda_max=self.lambda_max,
            decoupled_decay=decoupled_decay,
            freeze_at_ceiling=freeze_at_ceiling,
            mask=mask,
        )
        if g_mat_scale > 0.0:
            from spring_pc.backends.fast_eager import compute_zscore_delta_lambda_nosync

            dl = compute_zscore_delta_lambda_nosync(
                g_eff.abs(),
                self._Lam_f32,
                g_mat_scale=g_mat_scale,
                lambda_max=self.lambda_max,
                tau_z0=tau_z0,
                c_tau=c_tau,
                z_eps=z_eps,
                mask=mask,
            )
            self._backend.kalman_consolidate_fp32(
                self._W_f32,
                self._W0_f32,
                self._Lam_f32,
                dl,
                lambda_max=self.lambda_max,
                mask=mask,
            )

    @torch.no_grad()
    def apply_kalman_consolidation(
        self,
        delta_lambda: Tensor,
        *,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
    ) -> None:
        """Apply exact Bayesian Kalman anchor update with zero ceiling drift."""
        if self._compressed_buf is not None:
            self._backend.kalman_consolidate_compressed(
                self._compressed_buf.W,
                self._compressed_buf.W0,
                self._compressed_buf.Lambda_q,
                delta_lambda,
                lambda_max=self.lambda_max,
                mask=mask,
                generator=generator,
            )
            return
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        self._backend.kalman_consolidate_fp32(
            self._W_f32,
            self._W0_f32,
            self._Lam_f32,
            delta_lambda,
            lambda_max=self.lambda_max,
            mask=mask,
        )

    @torch.no_grad()
    def zero_slice(self, *, dim: int, indices: Tensor) -> None:
        """Zero ``W``, ``W0``, and ``Lambda`` along ``dim`` for dormant or Zero-Shock slots."""
        idx = indices.to(device=self.device, dtype=torch.long)
        if idx.numel() == 0:
            return
        if dim not in (0, 1):
            raise ValueError(f"Unsupported dim={dim}")
        if self._compressed_buf is not None:
            self._compressed_buf.W.index_fill_(dim, idx, 0.0)
            self._compressed_buf.W0.index_fill_(dim, idx, 0.0)
            self._compressed_buf.Lambda_q.index_fill_(dim, idx, 0)
            return
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        self._W_f32.index_fill_(dim, idx, 0.0)
        self._W0_f32.index_fill_(dim, idx, 0.0)
        self._Lam_f32.index_fill_(dim, idx, 0.0)

    @torch.no_grad()
    def set_row_imprinted(self, row_idx: int, values_f32: Tensor) -> None:
        """Write newborn imprinted row into ``W`` and ``W0`` and reset ``Lambda`` row to 0."""
        v = values_f32.detach().to(device=self.device, dtype=torch.float32)
        if self._compressed_buf is not None:
            v16 = v.to(dtype=torch.float16)
            self._compressed_buf.W[row_idx].copy_(v16)
            self._compressed_buf.W0[row_idx].copy_(v16)
            self._compressed_buf.Lambda_q[row_idx] = 0
            return
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        self._W_f32[row_idx].copy_(v)
        self._W0_f32[row_idx].copy_(v)
        self._Lam_f32[row_idx] = 0.0

    @torch.no_grad()
    def set_scalar_imprinted(self, idx: int, value: float) -> None:
        """Write newborn 1D bias/gain entry into ``W`` and ``W0`` and reset ``Lambda`` to 0."""
        if self._compressed_buf is not None:
            self._compressed_buf.W[idx] = value
            self._compressed_buf.W0[idx] = value
            self._compressed_buf.Lambda_q[idx] = 0
            return
        assert self._W_f32 is not None and self._W0_f32 is not None and self._Lam_f32 is not None
        self._W_f32[idx] = value
        self._W0_f32[idx] = value
        self._Lam_f32[idx] = 0.0

    @torch.no_grad()
    def scale_and_sync_anchor(self, factor: float) -> None:
        """Rescale ``W`` and synchronize ``W0 = W`` (used for dormant pool fan-in scaling)."""
        if self._compressed_buf is not None:
            w_scaled = (self._compressed_buf.dequantize_W() * factor).to(dtype=torch.float16)
            self._compressed_buf.W.copy_(w_scaled)
            self._compressed_buf.W0.copy_(w_scaled)
            return
        assert self._W_f32 is not None and self._W0_f32 is not None
        self._W_f32.mul_(factor)
        self._W0_f32.copy_(self._W_f32)


def init_linear_weight(
    out_dim: int,
    in_dim: int,
    *,
    std_scale: float = 1.0,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Deterministic Gaussian linear initialization scaled by ``std_scale / sqrt(in_dim)``."""
    std = std_scale / math.sqrt(float(in_dim))
    return sample_normal(
        (out_dim, in_dim),
        mean=0.0,
        std=std,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
