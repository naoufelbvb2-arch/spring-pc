"""Composable typed configuration dataclasses and presets for Spring-PC."""

from spring_pc.config.base import DendriticConfig, ElasticPlasticityConfig, ReadoutConfig
from spring_pc.config.lm import (
    IPCEngineConfig,
    LMExperimentConfig,
    LMModelConfig,
    LMPresetName,
    TransformerArchConfig,
    load_lm_experiment_config,
)
from spring_pc.config.vision import (
    InputNormType,
    VisionActivationType,
    VisionBenchmarkName,
    VisionExperimentConfig,
    VisionModelConfig,
    VisionPresetName,
    VisionSparsityMode,
    WeightInitMode,
    load_vision_experiment_config,
)

__all__ = [
    "DendriticConfig",
    "ElasticPlasticityConfig",
    "IPCEngineConfig",
    "InputNormType",
    "LMExperimentConfig",
    "LMModelConfig",
    "LMPresetName",
    "ReadoutConfig",
    "TransformerArchConfig",
    "VisionActivationType",
    "VisionBenchmarkName",
    "VisionExperimentConfig",
    "VisionModelConfig",
    "VisionPresetName",
    "VisionSparsityMode",
    "WeightInitMode",
    "load_lm_experiment_config",
    "load_vision_experiment_config",
]
