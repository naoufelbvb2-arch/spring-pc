"""Spring-PC v4.0: Zero-Autograd Elastic Continual Learning for Vision & Causal LMs.

Unified clean-slate architecture supporting:
- Phase 1 (v2.0) Dense Spring-PC MLPs (`SpringPCVision.from_preset("v2_dense")`)
- Phase 2 (v3.0) Top-K & Dendritic Neurogenesis MLPs (`from_preset("v3_topk" | "v3_dendritic")`)
- Phase 3 (v4.0) 5.0 B/param Continual Causal LMs (`SpringPCSeqLM.from_preset("v4_continual")`)
"""

from spring_pc.backends import (
    TRITON_AVAILABLE,
    CompiledBackend,
    EagerBackend,
    FastEagerBackend,
    SpringBackend,
    TritonBackend,
    get_backend,
    is_inductor_available,
    is_triton_available,
    register_backend,
    resolve_backend_name,
    triton_tri_state_spring_step,
)
from spring_pc.config import (
    DendriticConfig,
    ElasticPlasticityConfig,
    IPCEngineConfig,
    LMExperimentConfig,
    LMModelConfig,
    ReadoutConfig,
    TransformerArchConfig,
    VisionExperimentConfig,
    VisionModelConfig,
    load_lm_experiment_config,
    load_vision_experiment_config,
)
from spring_pc.lm import (
    CharTokenizer,
    SpringPCSeqLM,
    Tokenizer,
    ce_nats_to_bpc,
    ce_nats_to_ppl,
)
from spring_pc.synapse import CompressedTriStateTensor, LayerwiseRMS, TriStateParam
from spring_pc.utils import make_generator, resolve_device, seed_everything
from spring_pc.vision import SpringPCLayer, SpringPCVision

__version__ = "4.0.0"

__all__ = [
    "TRITON_AVAILABLE",
    "CharTokenizer",
    "CompiledBackend",
    "CompressedTriStateTensor",
    "DendriticConfig",
    "EagerBackend",
    "ElasticPlasticityConfig",
    "FastEagerBackend",
    "IPCEngineConfig",
    "LMExperimentConfig",
    "LMModelConfig",
    "LayerwiseRMS",
    "ReadoutConfig",
    "SpringBackend",
    "SpringPCLayer",
    "SpringPCSeqLM",
    "SpringPCVision",
    "Tokenizer",
    "TransformerArchConfig",
    "TriStateParam",
    "TritonBackend",
    "VisionExperimentConfig",
    "VisionModelConfig",
    "__version__",
    "ce_nats_to_bpc",
    "ce_nats_to_ppl",
    "get_backend",
    "is_inductor_available",
    "is_triton_available",
    "load_lm_experiment_config",
    "load_vision_experiment_config",
    "make_generator",
    "register_backend",
    "resolve_backend_name",
    "resolve_device",
    "seed_everything",
    "triton_tri_state_spring_step",
]
