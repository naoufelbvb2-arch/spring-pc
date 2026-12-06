"""Analytical zero-autograd Pre-RMSNorm Residual Causal Multi-Head Self-Attention + QK-Norm."""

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
class CausalAttnCache:
    """Transient local cache needed for exact analytical causal attention pullback."""

    u: Tensor
    norm_cache: RMSNormCache
    q: Tensor
    k: Tensor
    v: Tensor
    attn_probs: Tensor
    o_flat: Tensor
    q_inv_rms: Tensor | None = None
    k_inv_rms: Tensor | None = None


class CausalSelfAttention:
    """Pre-RMSNorm residual causal MHA with per-head QK-Norm (exact 0.000000 future leakage)."""

    def __init__(
        self,
        name: str,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        *,
        n_residual_subblocks: int = 4,
        rms_norm_eps: float = 1.0e-5,
        use_qk_norm: bool = True,
        use_fused_qkv: bool = False,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        sr_generator: torch.Generator | None = None,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        dev = resolve_device(device)
        self.name = name
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.rms_norm_eps = rms_norm_eps
        self.use_qk_norm = use_qk_norm
        self.use_fused_qkv = use_fused_qkv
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
        self.W_Q = TriStateParam(
            f"{name}.W_Q",
            init_linear_weight(d_model, d_model, device=dev, generator=generator),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.W_K = TriStateParam(
            f"{name}.W_K",
            init_linear_weight(d_model, d_model, device=dev, generator=generator),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.W_V = TriStateParam(
            f"{name}.W_V",
            init_linear_weight(d_model, d_model, device=dev, generator=generator),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self.W_O = TriStateParam(
            f"{name}.W_O",
            init_linear_weight(
                d_model, d_model, std_scale=out_scale, device=dev, generator=generator
            ),
            lambda_max=lambda_max,
            compressed=compressed,
            backend=backend,
            sr_generator=sr_generator,
        )
        self._causal_mask: Tensor = torch.triu(
            torch.ones((max_seq_len, max_seq_len), dtype=torch.bool, device=dev),
            diagonal=1,
        )

    @property
    def params(self) -> list[TriStateParam]:
        return [*self.norm.params, self.W_Q, self.W_K, self.W_V, self.W_O]

    def _split_heads(self, t: Tensor) -> Tensor:
        bsz, seq_len, _ = t.shape
        return t.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, t: Tensor) -> Tensor:
        bsz, _, seq_len, _ = t.shape
        return t.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    @torch.no_grad()
    def forward(self, x_in: Tensor) -> tuple[Tensor, CausalAttnCache]:
        """Compute ``mu = x_in + CausalMHA(RMSNorm(x_in))`` and transient cache."""
        x = x_in.to(dtype=torch.float32)
        seq_len = int(x.shape[1])
        u, norm_cache = self.norm.forward(x)

        if self.use_fused_qkv:
            w_qkv = torch.cat(
                (self.W_Q.weight_f32(), self.W_K.weight_f32(), self.W_V.weight_f32()), dim=0
            )
            q_flat, k_flat, v_flat = (u @ w_qkv.T).chunk(3, dim=-1)
            q = self._split_heads(q_flat)
            k = self._split_heads(k_flat)
            v = self._split_heads(v_flat)
        else:
            q = self._split_heads(u @ self.W_Q.weight_f32().T)
            k = self._split_heads(u @ self.W_K.weight_f32().T)
            v = self._split_heads(u @ self.W_V.weight_f32().T)

        q_inv_rms: Tensor | None = None
        k_inv_rms: Tensor | None = None
        if self.use_qk_norm:
            q_inv_rms = torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
            q = q * q_inv_rms
            k_inv_rms = torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
            k = k * k_inv_rms

        scores = (q @ k.transpose(-2, -1)) * self.scale
        mask = self._causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_probs = torch.softmax(scores, dim=-1).masked_fill(mask.unsqueeze(0).unsqueeze(0), 0.0)

        o_flat = self._merge_heads(attn_probs @ v)
        mu = x + (o_flat @ self.W_O.weight_f32().T)
        return mu, CausalAttnCache(
            u=u,
            norm_cache=norm_cache,
            q=q,
            k=k,
            v=v,
            attn_probs=attn_probs,
            o_flat=o_flat,
            q_inv_rms=q_inv_rms,
            k_inv_rms=k_inv_rms,
        )

    @torch.no_grad()
    def pullback(
        self,
        delta_mu: Tensor,
        cache: CausalAttnCache,
        *,
        compute_param_forces: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Exact analytical pullback of ``delta_mu`` to ``delta_x_in`` and local forces."""
        d_mu = delta_mu.to(dtype=torch.float32)
        bsz, seq_len, _ = d_mu.shape
        inv_bs = 1.0 / float(max(1, bsz * seq_len))

        w_q = self.W_Q.weight_f32()
        w_k = self.W_K.weight_f32()
        w_v = self.W_V.weight_f32()
        w_o = self.W_O.weight_f32()

        forces: dict[str, Tensor] = {}
        if compute_param_forces:
            forces[self.W_O.name] = (
                d_mu.reshape(-1, self.d_model).T @ cache.o_flat.reshape(-1, self.d_model)
            ) * inv_bs

        d_o = self._split_heads(d_mu @ w_o)
        d_a = d_o @ cache.v.transpose(-2, -1)
        d_v = cache.attn_probs.transpose(-2, -1) @ d_o

        dot_a = (cache.attn_probs * d_a).sum(dim=-1, keepdim=True)
        d_z = cache.attn_probs * (d_a - dot_a)

        d_q = (d_z @ cache.k) * self.scale
        d_k = (d_z.transpose(-2, -1) @ cache.q) * self.scale
        if self.use_qk_norm:
            assert cache.q_inv_rms is not None and cache.k_inv_rms is not None
            d_q = cache.q_inv_rms * (d_q - cache.q * (d_q * cache.q).mean(dim=-1, keepdim=True))
            d_k = cache.k_inv_rms * (d_k - cache.k * (d_k * cache.k).mean(dim=-1, keepdim=True))

        d_q_flat = self._merge_heads(d_q)
        d_k_flat = self._merge_heads(d_k)
        d_v_flat = self._merge_heads(d_v)

        if self.use_fused_qkv:
            w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
            d_qkv = torch.cat((d_q_flat, d_k_flat, d_v_flat), dim=-1)
            if compute_param_forces:
                u_2d = cache.u.reshape(-1, self.d_model)
                f_qkv = (d_qkv.reshape(-1, 3 * self.d_model).T @ u_2d) * inv_bs
                fq, fk, fv = f_qkv.chunk(3, dim=0)
                forces[self.W_Q.name] = fq
                forces[self.W_K.name] = fk
                forces[self.W_V.name] = fv
            d_u = d_qkv @ w_qkv
        else:
            if compute_param_forces:
                u_2d = cache.u.reshape(-1, self.d_model)
                forces[self.W_Q.name] = (d_q_flat.reshape(-1, self.d_model).T @ u_2d) * inv_bs
                forces[self.W_K.name] = (d_k_flat.reshape(-1, self.d_model).T @ u_2d) * inv_bs
                forces[self.W_V.name] = (d_v_flat.reshape(-1, self.d_model).T @ u_2d) * inv_bs
            d_u = (d_q_flat @ w_q) + (d_k_flat @ w_k) + (d_v_flat @ w_v)
        d_x_norm, norm_forces = self.norm.pullback(
            d_u, cache.norm_cache, compute_param_forces=compute_param_forces
        )
        forces.update(norm_forces)
        return d_mu + d_x_norm, forces
