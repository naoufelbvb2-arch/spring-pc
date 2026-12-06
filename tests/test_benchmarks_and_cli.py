"""Tests for the 9 canonical YAML configs, exact paired t-tests, checkpoints, runners & CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from spring_pc.benchmarks.checkpoints import CheckpointStore
from spring_pc.benchmarks.lm_runner import run_lm_benchmark
from spring_pc.benchmarks.reporting import generate_figures_from_results
from spring_pc.benchmarks.stats import compute_provenance_hash, mean_std, paired_t_test
from spring_pc.benchmarks.vision_runner import run_vision_benchmark
from spring_pc.cli import build_parser, main
from spring_pc.config.lm import LMExperimentConfig, LMModelConfig, load_lm_experiment_config
from spring_pc.config.vision import (
    VisionExperimentConfig,
    VisionModelConfig,
    load_vision_experiment_config,
)
from spring_pc.data.text_tasks import ContinualDomainCorpus, TokenStreamDataset
from spring_pc.data.vision_tasks import normalize_pixels
from spring_pc.lm.tokenizer import CharTokenizer
from spring_pc.utils.seeding import make_generator

CANONICAL_VISION_CONFIGS: tuple[str, ...] = (
    "p1_split5_mnist.yaml",
    "p1_perm10_mnist.yaml",
    "p1_ablation_importance.yaml",
    "p2_split5_mnist.yaml",
    "p2_split5_fashion.yaml",
    "p2_perm10_mnist.yaml",
    "p2_2_stationary_splits.yaml",
)
CANONICAL_LM_CONFIGS: tuple[str, ...] = (
    "p3_m2_shakespeare.yaml",
    "p3_m3b_continual_4dom.yaml",
)


def test_all_9_canonical_yaml_configs_load_cleanly(configs_root: Path) -> None:
    """Exactly 9 canonical publication configs exist and load cleanly into typed dataclasses."""
    yamls = sorted(p.name for p in configs_root.glob("*.yaml"))
    expected = sorted((*CANONICAL_VISION_CONFIGS, *CANONICAL_LM_CONFIGS))
    assert yamls == expected

    for name in CANONICAL_VISION_CONFIGS:
        cfg = load_vision_experiment_config(configs_root / name)
        assert cfg.name == Path(name).stem
        assert len(cfg.model.dims) >= 3

    for name in CANONICAL_LM_CONFIGS:
        lcfg = load_lm_experiment_config(configs_root / name)
        assert lcfg.name == Path(name).stem
        assert lcfg.model.arch.use_qk_norm is True


def test_paired_t_test_exact_closed_form_df2_and_general_df() -> None:
    """Verify exact closed-form p-value for df=2 and smooth quadrature for df=4."""
    # 3-seed paired test: diffs = [1.0, 2.0, 3.0] -> mean=2.0, std=1.0, t = 2*sqrt(3)
    res2 = paired_t_test([11.0, 12.0, 13.0], [10.0, 10.0, 10.0])
    expected_t = 2.0 * math.sqrt(3.0)
    expected_p = 1.0 - expected_t / math.sqrt(expected_t * expected_t + 2.0)
    assert math.isclose(res2.t_stat, expected_t, rel_tol=1e-9)
    assert math.isclose(res2.p_value, expected_p, abs_tol=1e-12)
    assert math.isclose(res2.cohens_dz, 2.0, rel_tol=1e-9)

    # df=4 known critical value: t_{0.025, 4} = 2.776445105 => two-sided p = 0.05
    diffs = [2.776445105 / math.sqrt(5.0) + d for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    agg = mean_std(diffs)
    scaled = [2.776445105 * (agg.std / math.sqrt(5.0)) + (d - agg.mean) for d in diffs]
    res4 = paired_t_test(scaled, [0.0] * 5)
    assert res4.df == 4
    assert abs(res4.p_value - 0.05) < 1e-6


def test_checkpoint_store_roundtrip_and_provenance_mismatch(tmp_path: Path) -> None:
    h1 = compute_provenance_hash({"a": 1, "b": [2, 3]})
    h2 = compute_provenance_hash({"a": 1, "b": [2, 4]})
    store1 = CheckpointStore(tmp_path / "ckpts", h1)
    store1.save("P3_Spring", 42, {"final_avg_bpc": 3.77})
    loaded = store1.load("P3_Spring", 42)
    assert loaded == {"final_avg_bpc": 3.77}

    store2 = CheckpointStore(tmp_path / "ckpts", h2)
    assert store2.load("P3_Spring", 42, verify_provenance=True) is None


def test_vision_mini_benchmark_end_to_end_and_resume(tmp_path: Path) -> None:
    gen = make_generator(42)
    tr_x = normalize_pixels(torch.randint(0, 256, (64, 16), generator=gen, dtype=torch.uint8))
    te_x = normalize_pixels(torch.randint(0, 256, (32, 16), generator=gen, dtype=torch.uint8))
    tr_y = torch.arange(64, dtype=torch.long) % 4
    te_y = torch.arange(32, dtype=torch.long) % 4

    cfg = VisionExperimentConfig(
        name="mini_vis",
        benchmark="permuted_mnist",
        num_tasks=2,
        epochs_per_task=1,
        batch_size=16,
        seeds=(42, 123),
        variants=("Model_A_Baseline", "P1_Dense_SpringPC"),
        device="cpu",
        output_dir=str(tmp_path / "vis_out"),
        model=VisionModelConfig.from_preset("v2_dense", dims=(16, 8, 4)),
    )
    res1 = run_vision_benchmark(cfg, raw_tensors=(tr_x, tr_y, te_x, te_y))
    assert (tmp_path / "vis_out" / "results.json").exists()
    assert (tmp_path / "vis_out" / "figures" / "vision_summary.png").exists()
    assert "P1_Dense_SpringPC_vs_Model_A_Baseline" in res1["paired_t_tests"]

    # Second run resumes instantaneously from checkpoints with identical summary
    res2 = run_vision_benchmark(cfg, resume=True, raw_tensors=(tr_x, tr_y, te_x, te_y))
    assert res1["summary"] == res2["summary"]


def test_lm_single_domain_and_continual_mini_benchmark_and_resume(tmp_path: Path) -> None:
    tok = CharTokenizer.unified_ascii_97()
    gen = make_generator(7)
    tr_ids = torch.randint(0, tok.vocab_size, (200,), generator=gen)
    va_ids = torch.randint(0, tok.vocab_size, (120,), generator=gen)
    ds = TokenStreamDataset(tok, tr_ids, va_ids, tmp_path / "dummy.txt")

    base_model = LMModelConfig.from_preset(
        "v4_continual",
        vocab_size=tok.vocab_size,
        seq_len=12,
        n_blocks=1,
        d_model=16,
        n_heads=2,
        d_ffn=32,
    )
    cfg_m2 = LMExperimentConfig(
        name="mini_m2",
        mode="single_domain",
        output_dir=str(tmp_path / "m2_out"),
        seeds=(42,),
        device="cpu",
        batch_size=4,
        total_steps=3,
        eval_every=3,
        eval_batches=2,
        gen_tokens=8,
        variants=("Ref_Backprop_AdamW", "P3_iPC_T2_Compressed"),
        model=base_model,
    )
    res_m2 = run_lm_benchmark(cfg_m2, dataset_override=ds)
    assert "Ref_Backprop_AdamW" in res_m2["summary"]
    assert math.isclose(res_m2["summary"]["P3_iPC_T2_Compressed"]["bytes_per_param"], 5.0)

    corpus = ContinualDomainCorpus(
        tokenizer=tok,
        domains={
            "D1_Shakespeare": ds,
            "D2_PythonCode": ds,
        },
        domain_order=("D1_Shakespeare", "D2_PythonCode"),
    )
    cfg_m3 = LMExperimentConfig(
        name="mini_m3",
        mode="continual_4dom",
        output_dir=str(tmp_path / "m3_out"),
        seeds=(42,),
        device="cpu",
        batch_size=4,
        total_steps=3,
        eval_every=3,
        eval_batches=2,
        gen_tokens=8,
        variants=("P3_iPC_OracleEWC", "P3_Spring_iPC_DendriticFFN"),
        model=base_model,
    )
    res_m3 = run_lm_benchmark(cfg_m3, corpus_override=corpus)
    assert (tmp_path / "m3_out" / "figures" / "lm_continual_summary.png").exists()
    res_m3_cached = run_lm_benchmark(cfg_m3, resume=True, corpus_override=corpus)
    assert res_m3["summary"] == res_m3_cached["summary"]


def test_reporting_markdown_tables_and_300dpi_figures(tmp_path: Path) -> None:
    payload = {
        "name": "smoke_lm",
        "mode": "continual_4dom",
        "summary": {
            "A": {
                "final_avg_bpc": {"mean": 5.0, "std": 0.1},
                "forgetting_bpc": {"mean": 2.0, "std": 0.1},
                "pct_flexible": {"mean": 100.0, "std": 0.0},
                "bytes_per_param": 12.0,
            },
            "B": {
                "final_avg_bpc": {"mean": 3.77, "std": 0.08},
                "forgetting_bpc": {"mean": 0.68, "std": 0.12},
                "pct_flexible": {"mean": 29.9, "std": 1.0},
                "bytes_per_param": 5.0,
            },
        },
    }
    res_path = tmp_path / "results.json"
    res_path.write_text(json.dumps(payload), encoding="utf-8")
    out_dir = tmp_path / "figs"
    paths = generate_figures_from_results(res_path, out_dir)
    assert len(paths) == 1 and paths[0].exists()
    assert (out_dir / "table.md").exists()


def test_cli_parser_and_audit_subcommand_vision_and_lm(
    configs_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["lm", "--config", "foo.yaml", "--seeds", "42", "123"])
    assert parsed.command == "lm" and parsed.seeds == [42, 123]

    rc_vis = main(["audit", "--config", str(configs_root / "p1_perm10_mnist.yaml"), "--seed", "42"])
    assert rc_vis == 0
    out_vis = json.loads(capsys.readouterr().out)
    assert out_vis["kind"] == "vision" and out_vis["min_weight_cosine"] > 0.85

    rc_lm = main(
        ["audit", "--config", str(configs_root / "p3_m2_shakespeare.yaml"), "--seed", "42"]
    )
    assert rc_lm == 0
    out_lm = json.loads(capsys.readouterr().out)
    assert out_lm["kind"] == "lm" and out_lm["alignment_T2"]["Block1_Attn"] > 0.95
