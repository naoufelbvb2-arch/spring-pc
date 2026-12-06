"""Stationary, strictly causal, zero-trainable-parameter Causal-Bigram Context Signature."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from spring_pc.utils.seeding import make_generator, resolve_device, sample_normal

ContextMode = Literal["bilinear_bigram", "silu_bigram"]


class CausalBigramContextSignature:
    """Zero-parameter causal bigram EMA context signature ``u_hat^{ctx}_{b,t}``.

    Honors BOTH the Phase 2.2 Stationary-Coordinate Prerequisite (exact ``cos = 1.0000``
    stationarity forever) and strict causal zero future leakage (exact ``0.000000`` delta
    from tokens ``> t``).
    """

    def __init__(
        self,
        d_model: int,
        d_ctx: int = 128,
        max_seq_len: int = 128,
        *,
        alpha_c: float = 0.04,
        mode: ContextMode = "bilinear_bigram",
        eps: float = 1.0e-8,
        seed: int = 1337,
        device: torch.device | str = "cpu",
    ) -> None:
        if d_ctx < 4:
            raise ValueError(f"d_ctx must be >= 4, got {d_ctx}")
        if not (0.0 < alpha_c <= 1.0):
            raise ValueError(f"alpha_c must be in (0, 1], got {alpha_c}")
        self.d_model = d_model
        self.d_ctx = d_ctx
        self.max_seq_len = max_seq_len
        self.alpha_c = alpha_c
        self.mode = mode
        self.eps = eps
        self.device = resolve_device(device)

        gen = make_generator(seed, device="cpu")
        std = 1.0 / math.sqrt(float(d_model))
        self._P0 = sample_normal(
            (d_ctx, d_model), std=std, dtype=torch.float32, device=self.device, generator=gen
        )
        self._P1 = sample_normal(
            (d_ctx, d_model), std=std, dtype=torch.float32, device=self.device, generator=gen
        )

        idx = torch.arange(max_seq_len, dtype=torch.float32, device=self.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_mask = diff >= 0.0
        pow_term = torch.pow(
            torch.tensor(1.0 - alpha_c, dtype=torch.float32, device=self.device),
            diff.clamp(min=0.0),
        )
        self._ema_mat = torch.where(causal_mask, alpha_c * pow_term, torch.zeros_like(pow_term))

    @property
    def frozen_bytes(self) -> int:
        return (
            int(self._P0.numel()) * self._P0.element_size()
            + int(self._P1.numel()) * self._P1.element_size()
        )

    @torch.no_grad()
    def compute(self, token_ids: Tensor, token_table_f32: Tensor) -> Tensor:
        """Compute zero-mean unit-normalized causal context signatures ``[B, S, d_ctx]``."""
        ids = token_ids.to(device=self.device, dtype=torch.long)
        seq_len = int(ids.shape[1])
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        table = token_table_f32.to(device=self.device, dtype=torch.float32)

        e_curr = table[ids]
        e_prev = torch.zeros_like(e_curr)
        if seq_len > 1:
            e_prev[:, 1:, :] = e_curr[:, :-1, :]

        if self.mode == "bilinear_bigram":
            z = torch.tanh(e_curr @ self._P0.T) * torch.tanh(e_prev @ self._P1.T)
        else:
            z = F.silu(e_curr @ self._P0.T + e_prev @ self._P1.T)

        c = torch.einsum("ts,bsd->btd", self._ema_mat[:seq_len, :seq_len], z)
        centered = c - c.mean(dim=-1, keepdim=True)
        norms = torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
        out: Tensor = centered / (norms + self.eps)
        return out
