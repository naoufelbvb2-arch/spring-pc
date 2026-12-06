"""Frozen QR-orthonormal stationary token + sinusoidal positional embeddings (cos = 1.0000)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import resolve_device, sample_normal


class FrozenQREmbeddings:
    """Stationary orthonormal/unit-RMS token embeddings + scaled sinusoidal positional frame."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        *,
        trainable: bool = False,
        orthonormal: bool = True,
        lambda_max: float = 100.0,
        compressed: bool = False,
        backend: SpringBackend | str = "eager",
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        sr_generator: torch.Generator | None = None,
    ) -> None:
        dev = resolve_device(device)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.trainable = trainable
        self.device = dev

        raw = sample_normal(
            (vocab_size, d_model),
            mean=0.0,
            std=1.0,
            dtype=torch.float32,
            device=dev,
            generator=generator,
        )
        if orthonormal and vocab_size <= d_model:
            q_cpu, _ = torch.linalg.qr(raw.detach().cpu().T, mode="reduced")
            tok_init = (q_cpu.T * math.sqrt(float(d_model))).to(device=dev, dtype=torch.float32)
        else:
            norms = torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp(min=1e-8)
            tok_init = raw * (math.sqrt(float(d_model)) / norms)

        self._tok_param: TriStateParam | None
        self._E_tok_frozen: Tensor | None
        if trainable:
            self._tok_param = TriStateParam(
                "E_tok",
                tok_init,
                lambda_max=lambda_max,
                compressed=compressed,
                backend=backend,
                sr_generator=sr_generator,
            )
            self._E_tok_frozen = None
        else:
            self._tok_param = None
            self._E_tok_frozen = (
                tok_init.to(dtype=torch.float16) if compressed else tok_init.clone()
            )

        pos = torch.arange(max_seq_len, dtype=torch.float32, device=dev).unsqueeze(1)
        half = d_model // 2
        div = torch.exp(
            torch.arange(half, dtype=torch.float32, device=dev)
            * (-math.log(10000.0) / float(max(1, half)))
        )
        angles = pos * div.unsqueeze(0)
        e_pos = torch.zeros((max_seq_len, d_model), dtype=torch.float32, device=dev)
        e_pos[:, 0::2] = torch.sin(angles)
        e_pos[:, 1::2] = torch.cos(angles[:, : d_model - half])
        self._E_pos: Tensor = (0.5 * e_pos).to(
            dtype=torch.float16 if compressed else torch.float32
        )

    @property
    def token_table_f32(self) -> Tensor:
        if self._tok_param is not None:
            return self._tok_param.weight_f32()
        assert self._E_tok_frozen is not None
        return self._E_tok_frozen.to(dtype=torch.float32)

    @property
    def pos_table_f32(self) -> Tensor:
        return self._E_pos.to(dtype=torch.float32)

    @property
    def trainable_params(self) -> list[TriStateParam]:
        return [self._tok_param] if self._tok_param is not None else []

    @property
    def frozen_bytes(self) -> int:
        total = int(self._E_pos.numel()) * self._E_pos.element_size()
        if self._E_tok_frozen is not None:
            total += int(self._E_tok_frozen.numel()) * self._E_tok_frozen.element_size()
        return total

    @torch.no_grad()
    def forward(self, token_ids: Tensor) -> Tensor:
        seq_len = int(token_ids.shape[1])
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        idx = token_ids.to(device=self.device, dtype=torch.long)
        return self.token_table_f32[idx] + self.pos_table_f32[:seq_len].unsqueeze(0)

    @torch.no_grad()
    def token_force(self, token_ids: Tensor, delta_x0: Tensor) -> dict[str, Tensor]:
        if self._tok_param is None:
            return {}
        flat_ids = token_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        flat_d = delta_x0.to(device=self.device, dtype=torch.float32).reshape(-1, self.d_model)
        scale = 1.0 / float(max(1, flat_ids.numel()))
        one_hot = torch.nn.functional.one_hot(flat_ids, num_classes=self.vocab_size).to(
            dtype=torch.float32
        )
        return {self._tok_param.name: one_hot.T @ (flat_d * scale)}
