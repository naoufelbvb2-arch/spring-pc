"""Unified 300-DPI publication tables & Matplotlib figures for Vision and LM benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#8c564b",
)


def apply_publication_style() -> None:
    """Apply clean publication Matplotlib defaults (300 DPI, uncluttered grids)."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def format_vision_markdown_table(results: dict[str, Any]) -> str:
    """Format a continual Vision benchmark results dictionary as a Markdown table."""
    summary: dict[str, Any] = results.get("summary", {})
    lines = [
        "| Variant | Final Avg Acc (%) | Avg Forgetting (%) | Task-1 Retention (%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for variant, stats in summary.items():
        fa = stats.get("final_avg_acc", {})
        fg = stats.get("avg_forgetting", {})
        t1 = stats.get("t1_retention", {})
        lines.append(
            f"| `{variant}` "
            f"| {100.0 * fa.get('mean', 0.0):.2f} +/- {100.0 * fa.get('std', 0.0):.2f} "
            f"| {100.0 * fg.get('mean', 0.0):.2f} +/- {100.0 * fg.get('std', 0.0):.2f} "
            f"| {100.0 * t1.get('mean', 0.0):.2f} +/- {100.0 * t1.get('std', 0.0):.2f} |"
        )
    return "\n".join(lines) + "\n"


def format_lm_markdown_table(results: dict[str, Any]) -> str:
    """Format a Phase 3 LM benchmark results dictionary as a Markdown table."""
    summary: dict[str, Any] = results.get("summary", {})
    mode = results.get("mode", "continual_4dom")
    if mode == "single_domain":
        lines = [
            "| Variant | Val BPC | Val PPL | Bytes/Param |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for variant, stats in summary.items():
            bpc = stats.get("final_bpc", {})
            ppl = stats.get("final_ppl", {})
            bpp = stats.get("bytes_per_param", 0.0)
            lines.append(
                f"| `{variant}` "
                f"| {bpc.get('mean', 0.0):.3f} +/- {bpc.get('std', 0.0):.3f} "
                f"| {ppl.get('mean', 0.0):.2f} +/- {ppl.get('std', 0.0):.2f} "
                f"| {bpp:.2f} |"
            )
        return "\n".join(lines) + "\n"

    lines = [
        "| Variant | Final Avg BPC | Forgetting (dBPC) | Remaining Flex (%) | Bytes/Param |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for variant, stats in summary.items():
        fb = stats.get("final_avg_bpc", {})
        fg = stats.get("forgetting_bpc", {})
        fl = stats.get("pct_flexible", {})
        bpp = stats.get("bytes_per_param", 0.0)
        lines.append(
            f"| `{variant}` "
            f"| {fb.get('mean', 0.0):.3f} +/- {fb.get('std', 0.0):.3f} "
            f"| +{fg.get('mean', 0.0):.3f} +/- {fg.get('std', 0.0):.3f} "
            f"| {fl.get('mean', 0.0):.1f}% +/- {fl.get('std', 0.0):.1f}% "
            f"| {bpp:.2f} |"
        )
    return "\n".join(lines) + "\n"


def generate_vision_figures(results: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Generate publication 300-DPI Vision continual benchmark charts from ``results``."""
    apply_publication_style()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = results.get("summary", {})
    if not summary:
        return []

    variants = list(summary.keys())
    means = [100.0 * summary[v]["final_avg_acc"]["mean"] for v in variants]
    stds = [100.0 * summary[v]["final_avg_acc"]["std"] for v in variants]
    forgets = [100.0 * summary[v]["avg_forgetting"]["mean"] for v in variants]
    f_stds = [100.0 * summary[v]["avg_forgetting"]["std"] for v in variants]

    saved: list[Path] = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = list(range(len(variants)))
    colors = [_PALETTE[i % len(_PALETTE)] for i in xs]

    ax1.bar(xs, means, yerr=stds, capsize=4, color=colors, alpha=0.88)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("Final Average Accuracy (%)")
    ax1.set_title(f"{results.get('name', 'Vision')} — Final Accuracy")

    ax2.bar(xs, forgets, yerr=f_stds, capsize=4, color=colors, alpha=0.88)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Average Forgetting (%)")
    ax2.set_title(f"{results.get('name', 'Vision')} — Catastrophic Forgetting")

    fig.tight_layout()
    out_path = dest / "vision_summary.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    saved.append(out_path)
    return saved


def generate_lm_figures(results: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Generate publication 300-DPI Phase 3 LM benchmark charts from ``results``."""
    apply_publication_style()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = results.get("summary", {})
    if not summary:
        return []

    variants = list(summary.keys())
    xs = list(range(len(variants)))
    colors = [_PALETTE[i % len(_PALETTE)] for i in xs]
    saved: list[Path] = []

    if results.get("mode") == "single_domain":
        bpcs = [summary[v]["final_bpc"]["mean"] for v in variants]
        stds = [summary[v]["final_bpc"]["std"] for v in variants]
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        ax.bar(xs, bpcs, yerr=stds, capsize=4, color=colors, alpha=0.88)
        ax.set_xticks(xs)
        ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Validation BPC (lower is better)")
        ax.set_title(f"{results.get('name', 'LM')} — Validation BPC")
        fig.tight_layout()
        p = dest / "lm_single_domain_bpc.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        saved.append(p)
        return saved

    bpcs = [summary[v]["final_avg_bpc"]["mean"] for v in variants]
    b_stds = [summary[v]["final_avg_bpc"]["std"] for v in variants]
    forgets = [summary[v]["forgetting_bpc"]["mean"] for v in variants]
    f_stds = [summary[v]["forgetting_bpc"]["std"] for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(xs, bpcs, yerr=b_stds, capsize=4, color=colors, alpha=0.88)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("Final Average BPC (lower is better)")
    ax1.set_title("4-Domain Continual LM — Final Average BPC")

    ax2.bar(xs, forgets, yerr=f_stds, capsize=4, color=colors, alpha=0.88)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Forgetting Delta-BPC (lower is better)")
    ax2.set_title("4-Domain Continual LM — Catastrophic Forgetting")

    fig.tight_layout()
    out_path = dest / "lm_continual_summary.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    saved.append(out_path)
    return saved


def generate_figures_from_results(results_path: str | Path, out_dir: str | Path) -> list[Path]:
    """Load any saved Vision or LM ``results.json`` and emit figures + Markdown table."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if "benchmark" in data:
        paths = generate_vision_figures(data, dest)
        (dest / "table.md").write_text(format_vision_markdown_table(data), encoding="utf-8")
        return paths
    paths = generate_lm_figures(data, dest)
    (dest / "table.md").write_text(format_lm_markdown_table(data), encoding="utf-8")
    return paths
