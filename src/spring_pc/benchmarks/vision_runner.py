"""Unified Phase 1 (v2.0) & Phase 2 (v3.0) Continual Vision Benchmark Runner."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from spring_pc.benchmarks.checkpoints import CheckpointStore
from spring_pc.benchmarks.reporting import format_vision_markdown_table, generate_vision_figures
from spring_pc.benchmarks.stats import compute_provenance_hash, mean_std, paired_t_test
from spring_pc.config.vision import VisionExperimentConfig, VisionModelConfig
from spring_pc.data.vision_tasks import TaskDataset, build_vision_benchmark_tasks, iter_batches
from spring_pc.plasticity.importance import ImportanceName
from spring_pc.plasticity.policies import (
    AdaptiveKalmanPolicy,
    BaselinePolicy,
    MatchedBudgetUniformPolicy,
    OracleEWCPolicy,
    VisionPlasticityPolicy,
)
from spring_pc.utils.seeding import make_generator, resolve_device, seed_everything
from spring_pc.utils.telemetry import get_hardware_device_name, get_peak_vram_mb, reset_peak_vram
from spring_pc.vision.model import SpringPCVision


def build_vision_variant(
    variant: str,
    base_cfg: VisionModelConfig,
    *,
    seed: int,
    device: torch.device | str = "auto",
) -> SpringPCVision:
    """Construct any canonical Phase 1/2 Vision variant cleanly from a single base config."""
    plast = base_cfg.plasticity
    dend = base_cfg.dendritic
    policy: VisionPlasticityPolicy | None = None
    cfg = base_cfg

    if variant in ("A", "Model_A_Baseline"):
        cfg = replace(
            base_cfg,
            sparsity_mode="none",
            topk_layers=None,
            plasticity=replace(plast, enabled=False, eta_lambda=0.0),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
        policy = BaselinePolicy()
    elif variant in ("B", "Model_B_MatchedBudget"):
        cfg = replace(
            base_cfg,
            sparsity_mode="none",
            topk_layers=None,
            plasticity=replace(plast, enabled=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
        policy = MatchedBudgetUniformPolicy(budget_schedule=[], lambda_max=plast.lambda_max)
    elif variant in ("C", "P1_Dense_SpringPC"):
        cfg = replace(
            base_cfg,
            sparsity_mode="none",
            topk_layers=None,
            plasticity=replace(plast, enabled=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
    elif variant in ("D", "Model_D_OracleEWC"):
        cfg = replace(
            base_cfg,
            sparsity_mode="none",
            topk_layers=None,
            plasticity=replace(plast, enabled=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
        policy = OracleEWCPolicy(
            ewc_lambda=plast.ewc_lambda,
            lambda_max=plast.lambda_max,
            normalize=plast.ewc_normalize,
        )
    elif variant == "P2_TopK_Fix12":
        cfg = replace(
            base_cfg,
            sparsity_mode="frozen_topk",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
    elif variant == "P2_Dendritic_Fixed":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(dend, enabled=True, neurogenesis_enabled=False, alpha_init=1.0),
        )
    elif variant == "P2_Dendritic_RandomInit_32":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(
                dend, enabled=True, neurogenesis_enabled=True, init_mode="random", alpha_init=0.125
            ),
        )
    elif variant == "P2_Dendritic_Full_32":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(
                dend,
                enabled=True,
                neurogenesis_enabled=True,
                init_mode="imprinting",
                alpha_init=0.125,
            ),
        )
    elif variant == "P2_Dendritic_Full_64":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(
                dend,
                enabled=True,
                neurogenesis_enabled=True,
                init_mode="imprinting",
                alpha_init=0.25,
            ),
        )
    elif variant == "P2_2b_AdaptivePixel_L0L1":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(
                dend,
                enabled=True,
                neurogenesis_enabled=True,
                adaptive_threshold=True,
                gated_layers=(0, 1),
            ),
        )
    elif variant == "P2_2b_FrozenTrunk_FeatL1":
        cfg = replace(
            base_cfg,
            sparsity_mode="dendritic_gate",
            topk_layers=None,
            plasticity=replace(
                plast,
                enabled=True,
                relative_hidden_maturity_error=True,
                positive_support_zscore=True,
            ),
            dendritic=replace(
                dend,
                enabled=True,
                neurogenesis_enabled=True,
                adaptive_threshold=True,
                gated_layers=(1,),
                center_hidden_keys=True,
            ),
        )
    elif variant.startswith("Ablation_"):
        strat_str = variant.removeprefix("Ablation_")
        strat: ImportanceName = strat_str  # type: ignore[assignment]
        cfg = replace(
            base_cfg,
            sparsity_mode="none",
            topk_layers=None,
            plasticity=replace(plast, enabled=True, strategy=strat),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
        )
        policy = AdaptiveKalmanPolicy(
            eta_lambda=plast.eta_lambda,
            lambda_max=plast.lambda_max,
            lambda_f=plast.lambda_f,
            lambda_p=plast.lambda_p,
            tau_m=plast.tau_m,
            tau_z0=plast.tau_z0,
            c_tau=plast.c_tau,
            kappa_floor=plast.kappa_floor,
            eps=plast.eps,
            strategy_name=strat,
            rho_w=plast.rho_w,
        )
    else:
        raise ValueError(f"Unknown Vision variant: {variant!r}")

    return SpringPCVision(cfg, policy=policy, seed=seed, device=device)


@torch.no_grad()
def evaluate_vision_accuracy(
    model: SpringPCVision,
    task: TaskDataset,
    *,
    batch_size: int = 256,
    masked: bool = False,
) -> float:
    """Evaluate classification accuracy on ``task`` with zero relaxation (``T = 0``)."""
    correct = 0
    total = 0
    active_set = list(task.active_classes) if masked else None
    for xb, yb in iter_batches(task.test_x, task.test_y, batch_size, device=model.device):
        logits = model.predict_logits(xb)
        if active_set is not None and len(active_set) < int(logits.shape[-1]):
            mask = torch.full_like(logits, float("-inf"))
            mask[:, active_set] = logits[:, active_set]
            preds = mask.argmax(dim=-1)
        else:
            preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        total += int(yb.numel())
    return float(correct) / float(max(1, total))


def _summarize_accuracy_matrix(acc_matrix: list[list[float]]) -> dict[str, float]:
    n_tasks = len(acc_matrix)
    final_row = acc_matrix[-1]
    final_avg = sum(final_row) / float(max(1, n_tasks))
    forgets: list[float] = []
    peaks: list[float] = []
    for j in range(n_tasks):
        col = [acc_matrix[i][j] for i in range(j, n_tasks)]
        peaks.append(max(col))
        if j < n_tasks - 1:
            forgets.append(max(col) - final_row[j])
    return {
        "final_avg_acc": final_avg,
        "avg_forgetting": sum(forgets) / float(max(1, len(forgets))) if forgets else 0.0,
        "t1_retention": final_row[0],
        "mean_peak_acc": sum(peaks) / float(max(1, len(peaks))),
    }


def run_vision_benchmark(
    config: VisionExperimentConfig,
    *,
    resume: bool = True,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute a multi-seed continual Vision benchmark with resumable checkpoints."""
    dev = resolve_device(config.device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance = compute_provenance_hash(config.to_dict())
    store = CheckpointStore(out_dir / "checkpoints", provenance)

    tasks = build_vision_benchmark_tasks(
        config.benchmark,
        config.num_tasks,
        data_dir=config.data_dir,
        input_norm=config.model.input_norm,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
        raw_tensors=raw_tensors,
    )

    variant_list: list[str] = (
        [f"Ablation_{s}" for s in config.strategies]
        if config.strategies
        else list(config.variants)
    )
    runs: dict[str, list[dict[str, Any]]] = {v: [] for v in variant_list}
    masked = config.eval_masked_heads or config.benchmark in ("split_mnist", "split_fashion_mnist")

    for variant in variant_list:
        for seed in config.seeds:
            cached = store.load(variant, seed) if resume else None
            if cached is not None:
                runs[variant].append(cached)
                continue

            seed_everything(seed)
            reset_peak_vram(dev)
            t0 = time.perf_counter()
            model = build_vision_variant(variant, config.model, seed=seed, device=dev)
            acc_matrix: list[list[float]] = []
            total_awakenings = 0

            for task_idx, task in enumerate(tasks):
                batch_gen = make_generator(seed * 1000 + task_idx, device="cpu")
                for ep in range(config.epochs_per_task):
                    for xb, yb in iter_batches(
                        task.train_x,
                        task.train_y,
                        config.batch_size,
                        shuffle=True,
                        generator=batch_gen,
                        device=dev,
                    ):
                        diag = model.train_step(xb, yb)
                        total_awakenings += len(diag.awakening_events)
                    model.on_epoch_end(ep)

                if variant == "P2_2b_FrozenTrunk_FeatL1" and task_idx == 0:
                    model.freeze_layer_weights(0)

                if not model.policy.is_task_boundary_free:
                    model.on_task_end(
                        lambda t=task: iter_batches(  # type: ignore[misc]
                            t.train_x[:2048], t.train_y[:2048], config.batch_size, device=dev
                        )
                    )

                row = [
                    evaluate_vision_accuracy(
                        model, tasks[j], batch_size=256, masked=masked
                    )
                    for j in range(len(tasks))
                ]
                acc_matrix.append(row)

            elapsed = time.perf_counter() - t0
            metrics = _summarize_accuracy_matrix(acc_matrix)
            run_record: dict[str, Any] = {
                "variant": variant,
                "seed": seed,
                "acc_matrix": acc_matrix,
                **metrics,
                "awake_counts": model.awake_counts(),
                "total_awakenings": total_awakenings,
                "bytes_per_param": model.bytes_per_param,
                "hardware_device": get_hardware_device_name(dev),
                "peak_vram_mb": get_peak_vram_mb(dev),
                "train_time_s": elapsed,
            }
            store.save(variant, seed, run_record)
            runs[variant].append(run_record)

    summary: dict[str, Any] = {}
    for variant, v_runs in runs.items():
        summary[variant] = {
            "final_avg_acc": mean_std([r["final_avg_acc"] for r in v_runs]).to_dict(),
            "avg_forgetting": mean_std([r["avg_forgetting"] for r in v_runs]).to_dict(),
            "t1_retention": mean_std([r["t1_retention"] for r in v_runs]).to_dict(),
            "mean_peak_acc": mean_std([r["mean_peak_acc"] for r in v_runs]).to_dict(),
            "bytes_per_param": float(v_runs[0]["bytes_per_param"]) if v_runs else 0.0,
        }

    tests: dict[str, Any] = {}
    if len(variant_list) >= 2 and len(config.seeds) >= 2:
        anchor = variant_list[-1]
        anchor_vals = [r["final_avg_acc"] for r in runs[anchor]]
        for other in variant_list[:-1]:
            other_vals = [r["final_avg_acc"] for r in runs[other]]
            tests[f"{anchor}_vs_{other}"] = paired_t_test(anchor_vals, other_vals).to_dict()

    payload: dict[str, Any] = {
        "name": config.name,
        "benchmark": config.benchmark,
        "provenance_hash": provenance,
        "seeds": list(config.seeds),
        "variants": variant_list,
        "runs": runs,
        "summary": summary,
        "paired_t_tests": tests,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(format_vision_markdown_table(payload), encoding="utf-8")
    if generate_plots:
        generate_vision_figures(payload, out_dir / "figures")
    return payload
