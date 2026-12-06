"""Vision continual predictive-coding MLP models (Phase 1 v2.0 + Phase 2 v3.0)."""

from spring_pc.vision.activations import (
    ActivationFn,
    LinearActivation,
    SiLUActivation,
    TanhActivation,
    build_activation,
)
from spring_pc.vision.energy import (
    compute_f_data,
    compute_u_spring,
    compute_unified_free_energy,
)
from spring_pc.vision.layer import SpringPCLayer
from spring_pc.vision.model import SpringPCVision, VisionStepDiagnostics
from spring_pc.vision.relaxation import RelaxationEngine, VisionRelaxationResult

__all__ = [
    "ActivationFn",
    "LinearActivation",
    "RelaxationEngine",
    "SiLUActivation",
    "SpringPCLayer",
    "SpringPCVision",
    "TanhActivation",
    "VisionRelaxationResult",
    "VisionStepDiagnostics",
    "build_activation",
    "compute_f_data",
    "compute_u_spring",
    "compute_unified_free_energy",
]
