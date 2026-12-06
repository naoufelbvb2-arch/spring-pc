"""Strictly isolated offline autograd oracles & Backprop reference baselines.

SOLE PERMITTED LOCATION FOR ``torch.autograd`` AND ``torch.optim`` IN THE REPOSITORY.
NEVER imported by ``backends/``, ``synapse/``, ``plasticity/``, ``dendritic/``,
``vision/``, ``lm/``, ``ablations/``, ``data/``, or ``utils/``.
"""

from spring_pc.diagnostics.lm_backprop import (
    BackpropLMTrainer,
    BackpropSeqLM,
    measure_seq_pc_bp_alignment,
)
from spring_pc.diagnostics.vision_oracle import (
    GradientAlignmentReport,
    LayerAlignmentReport,
    measure_pc_bp_alignment,
)

__all__ = [
    "BackpropLMTrainer",
    "BackpropSeqLM",
    "GradientAlignmentReport",
    "LayerAlignmentReport",
    "measure_pc_bp_alignment",
    "measure_seq_pc_bp_alignment",
]
