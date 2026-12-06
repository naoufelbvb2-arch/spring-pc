"""Compute backend protocol, capability probes, and built-in backend registry."""

from spring_pc.backends.base import (
    BackendName,
    SpringBackend,
    get_backend,
    is_inductor_available,
    is_triton_available,
    register_backend,
    resolve_backend_name,
)
from spring_pc.backends.compiled import CompiledBackend, compile_if_supported
from spring_pc.backends.eager import EagerBackend
from spring_pc.backends.fast_eager import FastEagerBackend
from spring_pc.backends.triton_backend import TritonBackend
from spring_pc.backends.triton_kernels import (
    TRITON_AVAILABLE,
    triton_rms_spring_step_op,
    triton_tri_state_spring_step,
)

__all__ = [
    "TRITON_AVAILABLE",
    "BackendName",
    "CompiledBackend",
    "EagerBackend",
    "FastEagerBackend",
    "SpringBackend",
    "TritonBackend",
    "compile_if_supported",
    "get_backend",
    "is_inductor_available",
    "is_triton_available",
    "register_backend",
    "resolve_backend_name",
    "triton_rms_spring_step_op",
    "triton_tri_state_spring_step",
]
