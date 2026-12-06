"""Unified Spring-PC CLI (`spring-pc vision | lm | figures | audit`)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml

from spring_pc.benchmarks.lm_runner import run_lm_benchmark
from spring_pc.benchmarks.reporting import generate_figures_from_results
from spring_pc.benchmarks.vision_runner import run_vision_benchmark
from spring_pc.config.lm import load_lm_experiment_config
from spring_pc.config.vision import load_vision_experiment_config
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.utils.seeding import seed_everything
from spring_pc.vision.model import SpringPCVision


def build_parser() -> argparse.ArgumentParser:
    """Create the unified ``spring-pc`` command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="spring-pc",
        description="Spring-PC v4.0: Zero-Autograd Elastic Continual Vision & Language Modeling.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vis = sub.add_parser("vision", help="Run a Phase 1/2 continual Vision benchmark.")
    p_vis.add_argument("--config", type=str, required=True, help="Path to Vision YAML config.")
    p_vis.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")

    p_lm = sub.add_parser("lm", help="Run a Phase 3 single-domain or continual LM benchmark.")
    p_lm.add_argument("--config", type=str, required=True, help="Path to LM YAML config.")
    p_lm.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override list of integer seeds.",
    )
    p_lm.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")

    p_fig = sub.add_parser("figures", help="Generate 300-DPI figures & Markdown tables.")
    p_fig.add_argument("--input", type=str, required=True, help="Path to saved results.json.")
    p_fig.add_argument("--output", type=str, required=True, help="Output directory for figures.")

    p_aud = sub.add_parser("audit", help="Run offline PC-vs-BP gradient alignment & memory audit.")
    p_aud.add_argument("--config", type=str, required=True, help="Path to Vision or LM YAML.")
    p_aud.add_argument("--seed", type=int, default=42, help="Deterministic audit seed.")
    return parser


def _run_audit(config_path: str, seed: int) -> dict[str, object]:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed_everything(seed)
    if "benchmark" in raw:
        from spring_pc.diagnostics.vision_oracle import measure_pc_bp_alignment

        v_cfg = load_vision_experiment_config(config_path)
        model = SpringPCVision(v_cfg.model, seed=seed, device="cpu")
        x = torch.rand(16, v_cfg.model.dims[0])
        y = torch.randint(0, v_cfg.model.dims[-1], (16,))
        rep = measure_pc_bp_alignment(model, x, y)
        return {
            "kind": "vision",
            "name": v_cfg.name,
            "bytes_per_param": model.bytes_per_param,
            "min_weight_cosine": rep.min_weight_cosine,
            "mean_weight_cosine": rep.mean_weight_cosine,
        }

    from spring_pc.diagnostics.lm_backprop import measure_seq_pc_bp_alignment

    lm_cfg = load_lm_experiment_config(config_path)
    lm_model = SpringPCSeqLM(lm_cfg.model, seed=seed, device="cpu")
    seq_len = min(16, lm_cfg.model.arch.seq_len)
    tok_x = torch.randint(0, lm_cfg.model.arch.vocab_size, (2, seq_len))
    tok_y = torch.randint(0, lm_cfg.model.arch.vocab_size, (2, seq_len))
    align = measure_seq_pc_bp_alignment(lm_model, tok_x, tok_y, T_values=(1, 2))
    return {
        "kind": "lm",
        "name": lm_cfg.name,
        "bytes_per_param": lm_model.bytes_per_trainable_param,
        "trainable_params": lm_model.trainable_param_count,
        "alignment_T2": {
            k: v for k, v in align[2].items() if "." not in k
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``spring-pc`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "vision":
        cfg = load_vision_experiment_config(args.config)
        res = run_vision_benchmark(cfg, resume=not args.no_resume)
        print(json.dumps(res["summary"], indent=2))
        return 0

    if args.command == "lm":
        lm_cfg = load_lm_experiment_config(args.config)
        seeds_ov = tuple(args.seeds) if args.seeds is not None else None
        res = run_lm_benchmark(lm_cfg, resume=not args.no_resume, seeds_override=seeds_ov)
        print(json.dumps(res["summary"], indent=2))
        return 0

    if args.command == "figures":
        paths = generate_figures_from_results(args.input, args.output)
        print(json.dumps([str(p) for p in paths], indent=2))
        return 0

    if args.command == "audit":
        out = _run_audit(args.config, args.seed)
        print(json.dumps(out, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
