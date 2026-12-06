"""Unified synaptic storage, 5.0 B/param compression, and Layerwise RMS primitives."""

from spring_pc.synapse.quant import (
    CompressedTriStateTensor,
    log_dequantize_lambda,
    log_quantize_lambda,
    log_quantize_lambda_stochastic,
    stochastic_round_fp16,
)
from spring_pc.synapse.rms import LayerwiseRMS, RMSState
from spring_pc.synapse.tri_state import TriStateParam, init_linear_weight

__all__ = [
    "CompressedTriStateTensor",
    "LayerwiseRMS",
    "RMSState",
    "TriStateParam",
    "init_linear_weight",
    "log_dequantize_lambda",
    "log_quantize_lambda",
    "log_quantize_lambda_stochastic",
    "stochastic_round_fp16",
]
