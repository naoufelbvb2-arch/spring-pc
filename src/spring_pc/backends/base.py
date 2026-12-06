"""SpringBackend protocol, capability probes, and registry (eager/fast_eager/compiled/triton)."""

from __future__ import annotations

import importlib.util
import sys
from typing import Literal, Protocol, runtime_checkable

import torch
from torch import Tensor

BackendName = Literal[
    "eager",
    "fast_eager",
    "compiled",
    "triton",
    "triton_compiled",
    "auto",
]


def is_triton_available() -> bool:
    """Return True iff Triton is importable and CUDA is available."""
    if not torch.cuda.is_available():
        return False
    return importlib.util.find_spec("triton") is not None


def is_inductor_available() -> bool:
    """Return True iff ``torch.compile`` with Inductor/Triton works cleanly on this host."""
    if not hasattr(torch, "compile"):
        return False
    if torch.cuda.is_available():
        # Inductor CUDA graphs require Triton on Linux/CUDA hosts
        return sys.platform != "win32" and importlib.util.find_spec("triton") is not None
    return False


def resolve_backend_name(name: str, device: torch.device | str = "cpu") -> str:
    """Resolve ``'auto'`` to the empirically fastest verified backend for ``device``.

    Empirical Stage 2 / 2.1 benchmarks on NVIDIA L4 and Tesla T4 establish ``"compiled"``
    as the fastest end-to-end CUDA backend across both micro (277k) and medium (8.45M)
    scales, with ``"triton_compiled"`` selectable explicitly for minimal Peak VRAM
    (-33.1% vs. Backprop+AdamW) and ``"triton"`` when Inductor is unavailable.
    """
    if name != "auto":
        return name
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and torch.cuda.is_available():
        if is_inductor_available():
            return "compiled"
        if is_triton_available():
            return "triton"
    return "fast_eager"


@runtime_checkable
class SpringBackend(Protocol):
    """Low-level zero-autograd compute backend for Tri-State elastic updates & analytical ops.

    All backends preserve identical Spring-PC v2.0-v4.0 mathematical equations:
    - ``eager``: Bit-exact IEEE-754 reference (exact Stage 1 parity).
    - ``fast_eager``: Zero-Sync GPU pipeline + exact ``G_mat == 0`` skip + on-device RNG.
    - ``compiled``: ``fast_eager`` + ``torch.compile(mode="reduce-overhead")`` for iPC & Phase B.
    - ``triton``: Fused single-pass ``5.0 B/param`` Triton kernel for Phase B updates.
    - ``triton_compiled``: Fused Triton Phase B kernel + ``torch.compile`` iPC Transformer sweeps.
    """

    @property
    def name(self) -> str: ...

    @property
    def is_zero_sync(self) -> bool: ...

    @property
    def uses_compiled_ipc(self) -> bool: ...

    def semi_implicit_fp32(
        self,
        W: Tensor,
        W0: Tensor,
        Lam: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = False,
        mask: Tensor | None = None,
    ) -> Tensor: ...

    def kalman_consolidate_fp32(
        self,
        W: Tensor,
        W0: Tensor,
        Lam: Tensor,
        delta_lambda: Tensor,
        *,
        lambda_max: float,
        mask: Tensor | None = None,
    ) -> None: ...

    def semi_implicit_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = True,
        mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor: ...

    def kalman_consolidate_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        delta_lambda: Tensor,
        *,
        lambda_max: float,
        mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None: ...

    def fused_tri_state_spring_step_compressed(
        self,
        W_fp16: Tensor,
        W0_fp16: Tensor,
        Lambda_q: Tensor,
        g_W: Tensor,
        *,
        eta_eff: float | Tensor,
        spring_eta: float,
        lambda_max: float,
        decoupled_decay: float = 0.0,
        freeze_at_ceiling: bool = True,
        g_mat_scale: float = 0.0,
        tau_z0: float = 1.75,
        c_tau: float = 1.5,
        z_eps: float = 1.0e-12,
        mask: Tensor | None = None,
        seed_w: int = 0,
        seed_w0: int = 1,
        seed_lam: int = 2,
        generator: torch.Generator | None = None,
    ) -> None: ...

    def rmsnorm_forward(
        self,
        x: Tensor,
        gain: Tensor | None,
        *,
        eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    def rmsnorm_pullback(
        self,
        delta_y: Tensor,
        x_hat: Tensor,
        inv_rms: Tensor,
        gain: Tensor | None,
        *,
        compute_gain_force: bool,
    ) -> tuple[Tensor, Tensor | None]: ...


_REGISTRY: dict[str, SpringBackend] = {}


def register_backend(backend: SpringBackend) -> None:
    """Register a backend implementation by name."""
    _REGISTRY[backend.name] = backend


def get_backend(name: str = "eager", *, device: torch.device | str = "cpu") -> SpringBackend:
    """Resolve a registered backend by name (lazy-loading built-in backends on demand)."""
    resolved = resolve_backend_name(name, device=device)
    if resolved not in _REGISTRY:
        if resolved == "eager":
            from spring_pc.backends.eager import EagerBackend

            register_backend(EagerBackend())
        elif resolved == "fast_eager":
            from spring_pc.backends.fast_eager import FastEagerBackend

            register_backend(FastEagerBackend())
        elif resolved == "compiled":
            from spring_pc.backends.compiled import CompiledBackend

            register_backend(CompiledBackend())
        elif resolved == "triton":
            from spring_pc.backends.triton_backend import TritonBackend

            register_backend(TritonBackend(compiled_ipc=False))
        elif resolved == "triton_compiled":
            from spring_pc.backends.triton_backend import TritonBackend

            register_backend(TritonBackend(compiled_ipc=True))
        else:
            raise KeyError(
                f"Backend {name!r} is not registered. Available: {sorted(_REGISTRY.keys())}"
            )
    return _REGISTRY[resolved]
