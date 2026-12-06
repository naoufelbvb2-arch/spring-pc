"""Quarantined Phase 1 & Phase 2 historical ablation alternatives (zero autograd)."""

from spring_pc.ablations.activations import HSpActActivation, SymSpActActivation
from spring_pc.ablations.importance import (
    HookeanWorkImportance,
    LocalFisherImportance,
    V1ParticipationImportance,
)

__all__ = [
    "HSpActActivation",
    "HookeanWorkImportance",
    "LocalFisherImportance",
    "SymSpActActivation",
    "V1ParticipationImportance",
]
