"""Unified Dendritic Context Gating, Causal Bigram Signatures, and Zero-Shock Neurogenesis."""

from spring_pc.dendritic.context import CausalBigramContextSignature, ContextMode
from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.imprinting import (
    FFNImprint,
    ImprintStrategy,
    MLPSomaticImprint,
    ReadoutBiasImprint,
    greedy_farthest_cosine_select,
    mean_pairwise_cosine,
    select_error_diverse_prototypes,
)
from spring_pc.dendritic.neurogenesis import AwakeningEvent, BlackoutNeurogenesisController
from spring_pc.dendritic.rigidity import (
    compute_conservative_rigidity,
    compute_layer_occupancy,
    resolve_active_rf_top_k,
)
from spring_pc.dendritic.topk import FrozenMaskTopKHook

__all__ = [
    "AwakeningEvent",
    "BlackoutNeurogenesisController",
    "CausalBigramContextSignature",
    "ContextMode",
    "DendriticGateBank",
    "FFNImprint",
    "FrozenMaskTopKHook",
    "ImprintStrategy",
    "MLPSomaticImprint",
    "ReadoutBiasImprint",
    "compute_conservative_rigidity",
    "compute_layer_occupancy",
    "greedy_farthest_cosine_select",
    "mean_pairwise_cosine",
    "resolve_active_rf_top_k",
    "select_error_diverse_prototypes",
]
