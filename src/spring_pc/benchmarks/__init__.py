"""Unified statistical, checkpointing, reporting, and benchmark runners."""

from spring_pc.benchmarks.checkpoints import CheckpointStore
from spring_pc.benchmarks.lm_runner import build_lm_variant_config, run_lm_benchmark
from spring_pc.benchmarks.reporting import (
    apply_publication_style,
    format_lm_markdown_table,
    format_vision_markdown_table,
    generate_figures_from_results,
    generate_lm_figures,
    generate_vision_figures,
)
from spring_pc.benchmarks.speed_benchmark import (
    build_scale_lm_config,
    configure_strict_fp32_determinism,
    format_stage2_markdown_report,
    run_continual_parity_verification,
    run_dual_scale_throughput_benchmark,
    run_kernel_microbenchmark,
    save_stage2_results,
    verify_ipc_zero_graph_breaks,
)
from spring_pc.benchmarks.stats import (
    AggregateMetric,
    PairedTTestResult,
    compute_provenance_hash,
    mean_std,
    paired_t_test,
)
from spring_pc.benchmarks.vision_runner import (
    build_vision_variant,
    evaluate_vision_accuracy,
    run_vision_benchmark,
)

__all__ = [
    "AggregateMetric",
    "CheckpointStore",
    "PairedTTestResult",
    "apply_publication_style",
    "build_lm_variant_config",
    "build_scale_lm_config",
    "build_vision_variant",
    "compute_provenance_hash",
    "configure_strict_fp32_determinism",
    "evaluate_vision_accuracy",
    "format_lm_markdown_table",
    "format_stage2_markdown_report",
    "format_vision_markdown_table",
    "generate_figures_from_results",
    "generate_lm_figures",
    "generate_vision_figures",
    "mean_std",
    "paired_t_test",
    "run_continual_parity_verification",
    "run_dual_scale_throughput_benchmark",
    "run_kernel_microbenchmark",
    "run_lm_benchmark",
    "run_vision_benchmark",
    "save_stage2_results",
    "verify_ipc_zero_graph_breaks",
]
