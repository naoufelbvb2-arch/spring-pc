"""Strict determinism, IEEE-754 float32 parity, and device-safe RNG utilities."""

from __future__ import annotations

import os
import random
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve ``'auto'`` to ``cuda`` when available (else ``cpu``), or pass through."""
    if isinstance(device, torch.device):
        return device
    if str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for strict IEEE-754 float32 reproducibility."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_generator(seed: int, *, device: torch.device | str = "cpu") -> torch.Generator:
    """Create an isolated deterministic ``torch.Generator`` seeded with ``seed``."""
    torch_dev = resolve_device(device)
    gen = torch.Generator(device=torch_dev)
    gen.manual_seed(seed)
    return gen


@torch.no_grad()
def sample_normal(
    shape: Sequence[int],
    *,
    mean: float = 0.0,
    std: float = 1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample a normal tensor safely across CPU/CUDA even when ``generator`` lives on CPU."""
    target_dev = resolve_device(device)
    dims = tuple(int(s) for s in shape)
    if generator is not None and generator.device != target_dev:
        buf = torch.empty(dims, dtype=dtype, device=generator.device)
        buf.normal_(mean=mean, std=std, generator=generator)
        return buf.to(device=target_dev)
    out = torch.empty(dims, dtype=dtype, device=target_dev)
    out.normal_(mean=mean, std=std, generator=generator)
    return out


@torch.no_grad()
def sample_uniform(
    shape: Sequence[int],
    *,
    low: float = 0.0,
    high: float = 1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample a uniform tensor safely across CPU/CUDA even when ``generator`` lives on CPU."""
    target_dev = resolve_device(device)
    dims = tuple(int(s) for s in shape)
    if generator is not None and generator.device != target_dev:
        buf = torch.empty(dims, dtype=dtype, device=generator.device)
        buf.uniform_(low, high, generator=generator)
        return buf.to(device=target_dev)
    out = torch.empty(dims, dtype=dtype, device=target_dev)
    out.uniform_(low, high, generator=generator)
    return out
