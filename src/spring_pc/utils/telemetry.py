"""Physics & resource telemetry: Lambda saturation, stiff/ceiling anchor drift, VRAM & memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import psutil
import torch
from torch import Tensor

from spring_pc.utils.seeding import resolve_device


class _TriStateLayerView(Protocol):
    """Minimal duck-typed layer view exposing weight & bias Tri-State tensors."""

    def weight_f32(self) -> Tensor: ...
    def anchor_w_f32(self) -> Tensor: ...
    def lambda_w_f32(self) -> Tensor: ...
    def lambda_b_f32(self) -> Tensor: ...
    @property
    def resident_bytes(self) -> int: ...


@dataclass(frozen=True)
class LayerLambdaSnapshot:
    """Per-layer precision saturation and anchor drift statistics."""

    layer_idx: int
    mean_Lambda_W: float
    max_Lambda_W: float
    mean_Lambda_b: float
    max_Lambda_b: float
    pct_flexible_W: float
    pct_stiff_W: float
    pct_ceiling_W: float
    pct_flexible_b: float
    pct_stiff_b: float
    stiff_W_displacement: float
    stiff_W0_drift: float
    ceiling_W0_drift: float


@dataclass
class AnchorDriftTracker:
    """Tracks anchor drift once synapses become stiff (>0.8*Lambda_max) or hit ceiling."""

    lambda_max: float
    _stiff_mask: list[Tensor | None] = field(default_factory=list)
    _stiff_w0_ref: list[Tensor | None] = field(default_factory=list)
    _ceiling_mask: list[Tensor | None] = field(default_factory=list)
    _ceiling_w0_ref: list[Tensor | None] = field(default_factory=list)

    @torch.no_grad()
    def _ensure_size(self, num_layers: int) -> None:
        while len(self._stiff_mask) < num_layers:
            self._stiff_mask.append(None)
            self._stiff_w0_ref.append(None)
            self._ceiling_mask.append(None)
            self._ceiling_w0_ref.append(None)

    @torch.no_grad()
    def snapshot(self, layers: Sequence[_TriStateLayerView]) -> list[LayerLambdaSnapshot]:
        """Compute per-layer precision stats, stiff displacement, and anchor drift."""
        self._ensure_size(len(layers))
        flex_thresh = 0.05 * self.lambda_max
        stiff_thresh = 0.80 * self.lambda_max
        ceil_thresh = self.lambda_max - 1e-6

        snapshots: list[LayerLambdaSnapshot] = []
        for idx, layer in enumerate(layers):
            w_f = layer.weight_f32()
            w0_f = layer.anchor_w_f32()
            lam_w = layer.lambda_w_f32()
            lam_b = layer.lambda_b_f32()

            curr_stiff = lam_w > stiff_thresh
            curr_ceil = lam_w >= ceil_thresh

            prev_stiff = self._stiff_mask[idx]
            prev_stiff_ref = self._stiff_w0_ref[idx]
            if (
                prev_stiff is not None
                and prev_stiff_ref is not None
                and bool(prev_stiff.any().item())
            ):
                stiff_w0_drift = float(
                    (w0_f[prev_stiff] - prev_stiff_ref[prev_stiff]).abs().mean().item()
                )
            else:
                stiff_w0_drift = 0.0

            prev_ceil = self._ceiling_mask[idx]
            prev_ceil_ref = self._ceiling_w0_ref[idx]
            if (
                prev_ceil is not None
                and prev_ceil_ref is not None
                and bool(prev_ceil.any().item())
            ):
                ceiling_w0_drift = float(
                    (w0_f[prev_ceil] - prev_ceil_ref[prev_ceil]).abs().max().item()
                )
            else:
                ceiling_w0_drift = 0.0

            if prev_stiff is None or prev_stiff_ref is None:
                self._stiff_mask[idx] = curr_stiff.clone()
                self._stiff_w0_ref[idx] = w0_f.clone()
            else:
                newly_stiff = curr_stiff & (~prev_stiff)
                if bool(newly_stiff.any().item()):
                    prev_stiff_ref[newly_stiff] = w0_f[newly_stiff]
                    prev_stiff[newly_stiff] = True

            if prev_ceil is None or prev_ceil_ref is None:
                self._ceiling_mask[idx] = curr_ceil.clone()
                self._ceiling_w0_ref[idx] = w0_f.clone()
            else:
                newly_ceil = curr_ceil & (~prev_ceil)
                if bool(newly_ceil.any().item()):
                    prev_ceil_ref[newly_ceil] = w0_f[newly_ceil]
                    prev_ceil[newly_ceil] = True

            stiff_disp = (
                float((w_f[curr_stiff] - w0_f[curr_stiff]).abs().mean().item())
                if bool(curr_stiff.any().item())
                else 0.0
            )
            snapshots.append(
                LayerLambdaSnapshot(
                    layer_idx=idx,
                    mean_Lambda_W=float(lam_w.mean().item()),
                    max_Lambda_W=float(lam_w.max().item()),
                    mean_Lambda_b=float(lam_b.mean().item()),
                    max_Lambda_b=float(lam_b.max().item()),
                    pct_flexible_W=float((lam_w < flex_thresh).float().mean().item()) * 100.0,
                    pct_stiff_W=float(curr_stiff.float().mean().item()) * 100.0,
                    pct_ceiling_W=float(curr_ceil.float().mean().item()) * 100.0,
                    pct_flexible_b=float((lam_b < flex_thresh).float().mean().item()) * 100.0,
                    pct_stiff_b=float((lam_b > stiff_thresh).float().mean().item()) * 100.0,
                    stiff_W_displacement=stiff_disp,
                    stiff_W0_drift=stiff_w0_drift,
                    ceiling_W0_drift=ceiling_w0_drift,
                )
            )
        return snapshots


def get_hardware_device_name(device: torch.device | str = "cpu") -> str:
    """Return human-readable hardware device name (GPU model on CUDA, else ``'CPU'``)."""
    torch_dev = resolve_device(device)
    if torch_dev.type == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(torch_dev))
    return "CPU"


def get_process_rss_mb() -> float:
    """Measure current host process RSS in megabytes."""
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def reset_peak_vram(device: torch.device | str = "cpu") -> None:
    """Reset CUDA peak memory statistics before a timed run (no-op on CPU)."""
    torch_dev = resolve_device(device)
    if torch_dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch_dev)


def get_gpu_vram_peak_mb(device: torch.device | str = "cpu") -> float:
    """Measure peak CUDA allocated VRAM in megabytes (``0.0`` on CPU)."""
    torch_dev = resolve_device(device)
    if torch_dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(torch_dev)) / (1024.0 * 1024.0)
    return 0.0


def get_peak_vram_mb(device: torch.device | str = "cpu") -> float:
    """Alias for :func:`get_gpu_vram_peak_mb`."""
    return get_gpu_vram_peak_mb(device)


def get_process_memory_mb(device: torch.device | str = "cpu") -> float:
    """Measure current process RSS (CPU) or peak CUDA VRAM (GPU) in megabytes."""
    torch_dev = resolve_device(device)
    if torch_dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(torch_dev)) / (1024.0 * 1024.0)
    return get_process_rss_mb()


@torch.no_grad()
def compute_tri_state_memory_mb(layers: Sequence[_TriStateLayerView]) -> float:
    """Compute exact resident byte footprint across Tri-State layers in megabytes."""
    return float(sum(layer.resident_bytes for layer in layers)) / (1024.0 * 1024.0)
