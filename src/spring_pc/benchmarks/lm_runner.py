"""Unified Phase 3 (v4.0) Single-Domain (M2.1) & 4-Domain Continual (M3b) LM Runner.

Strictly zero-autograd outside the isolated ``Ref_Backprop_AdamW`` branch, which delegates
lazily to ``spring_pc.diagnostics.BackpropLMTrainer``.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from spring_pc.benchmarks.checkpoints import CheckpointStore
from spring_pc.benchmarks.reporting import format_lm_markdown_table, generate_lm_figures
from spring_pc.benchmarks.stats import compute_provenance_hash, mean_std, paired_t_test
from spring_pc.config.lm import LMExperimentConfig, LMModelConfig
from spring_pc.data.text_tasks import (
    DOMAIN_NAMES,
    DOMAIN_PROMPTS,
    ContinualDomainCorpus,
    TokenStreamDataset,
    load_char_dataset,
    load_continual_4dom_corpus,
)
from spring_pc.lm.head import ce_nats_to_bpc, ce_nats_to_ppl
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.plasticity.policies import OracleEWCPolicy
from spring_pc.utils.seeding import make_generator, resolve_device, seed_everything
from spring_pc.utils.telemetry import get_hardware_device_name, get_peak_vram_mb, reset_peak_vram


def build_lm_variant_config(variant: str, base_cfg: LMModelConfig) -> LMModelConfig:
    """Resolve exact ``LMModelConfig`` for any canonical Phase 3 M2.1 or M3b variant."""
    ipc = base_cfg.ipc
    plast = base_cfg.plasticity
    dend = base_cfg.dendritic
    read = base_cfg.readout

    if variant == "Ref_Backprop_AdamW":
        return replace(
            base_cfg,
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=False),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_iPC_T1_fp32":
        return replace(
            base_cfg,
            ipc=replace(ipc, T_relax=1),
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=False),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_iPC_T2_fp32":
        return replace(
            base_cfg,
            ipc=replace(ipc, T_relax=2),
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=False),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_iPC_T1_Compressed":
        return replace(
            base_cfg,
            ipc=replace(ipc, T_relax=1),
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant in ("P3_iPC_T2_Compressed", "P3_Pure_iPC_Compressed"):
        return replace(
            base_cfg,
            ipc=replace(ipc, T_relax=2),
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_Spring_iPC_Dense":
        return replace(
            base_cfg,
            plasticity=replace(plast, enabled=True, compress_tri_state=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_iPC_OracleEWC":
        return replace(
            base_cfg,
            plasticity=replace(plast, enabled=False, eta_lambda=0.0, compress_tri_state=True),
            dendritic=replace(dend, enabled=False, neurogenesis_enabled=False),
            readout=replace(read, enabled=False),
        )
    if variant == "P3_Spring_iPC_DendriticFFN":
        return replace(
            base_cfg,
            plasticity=replace(plast, enabled=True, compress_tri_state=True),
            dendritic=replace(dend, enabled=True, neurogenesis_enabled=True),
            readout=replace(read, enabled=read.enabled),
        )
    raise ValueError(f"Unknown LM variant: {variant!r}")


@torch.no_grad()
def _eval_dataset_pc(
    model: SpringPCSeqLM,
    ds: TokenStreamDataset,
    *,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    seed: int,
) -> tuple[float, float, float]:
    gen = make_generator(seed, device="cpu")
    ce_sum = 0.0
    for _ in range(eval_batches):
        xb, yb = ds.sample_batch("val", batch_size, seq_len, device=model.device, generator=gen)
        ce, _, _ = model.evaluate_batch(xb, yb)
        ce_sum += ce
    avg_ce = ce_sum / float(max(1, eval_batches))
    return avg_ce, ce_nats_to_bpc(avg_ce), ce_nats_to_ppl(avg_ce)


@torch.no_grad()
def _eval_dataset_bp(
    model: Any,
    ds: TokenStreamDataset,
    *,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float, float]:
    gen = make_generator(seed, device="cpu")
    ce_sum = 0.0
    for _ in range(eval_batches):
        xb, yb = ds.sample_batch("val", batch_size, seq_len, device=device, generator=gen)
        ce, _, _ = model.evaluate_batch(xb, yb)
        ce_sum += ce
    avg_ce = ce_sum / float(max(1, eval_batches))
    return avg_ce, ce_nats_to_bpc(avg_ce), ce_nats_to_ppl(avg_ce)


def _run_single_domain_seed(
    variant: str,
    seed: int,
    config: LMExperimentConfig,
    ds: TokenStreamDataset,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(seed)
    reset_peak_vram(device)
    t0 = time.perf_counter()
    v_cfg = build_lm_variant_config(variant, config.model)
    seq_len = v_cfg.arch.seq_len
    train_gen = make_generator(seed * 997 + 17, device="cpu")
    curve: list[dict[str, float]] = []

    if variant == "Ref_Backprop_AdamW":
        from spring_pc.diagnostics.lm_backprop import BackpropLMTrainer, BackpropSeqLM

        pc_seed = SpringPCSeqLM(v_cfg, seed=seed, device=device)
        bp_model = BackpropSeqLM.from_pc_model(pc_seed)
        trainer = BackpropLMTrainer(
            bp_model, lr=config.bp_lr, weight_decay=config.bp_weight_decay
        )
        for step in range(1, config.total_steps + 1):
            xb, yb = ds.sample_batch(
                "train", config.batch_size, seq_len, device=device, generator=train_gen
            )
            tr_ce, tr_bpc = trainer.train_step(xb, yb)
            if step % config.eval_every == 0 or step == config.total_steps:
                v_ce, v_bpc, v_ppl = _eval_dataset_bp(
                    bp_model,
                    ds,
                    batch_size=config.batch_size,
                    seq_len=seq_len,
                    eval_batches=config.eval_batches,
                    seed=seed + 7777,
                    device=device,
                )
                curve.append(
                    {
                        "step": float(step),
                        "train_bpc": tr_bpc,
                        "val_ce": v_ce,
                        "val_bpc": v_bpc,
                        "val_ppl": v_ppl,
                    }
                )
        final_ce, final_bpc, final_ppl = (
            curve[-1]["val_ce"],
            curve[-1]["val_bpc"],
            curve[-1]["val_ppl"],
        )
        n_params = sum(p.numel() for p in bp_model.parameters())
        bpp = 12.0
        prompt_ids = torch.tensor(ds.tokenizer.encode(config.prompt), dtype=torch.long)
        sample_txt = ds.tokenizer.decode(
            bp_model.generate(
                prompt_ids, config.gen_tokens, temperature=config.gen_temperature, seed=seed
            )[0].tolist()
        )
    else:
        model = SpringPCSeqLM(v_cfg, seed=seed, device=device)
        for step in range(1, config.total_steps + 1):
            xb, yb = ds.sample_batch(
                "train", config.batch_size, seq_len, device=device, generator=train_gen
            )
            m = model.train_step(xb, yb)
            if step % config.eval_every == 0 or step == config.total_steps:
                v_ce, v_bpc, v_ppl = _eval_dataset_pc(
                    model,
                    ds,
                    batch_size=config.batch_size,
                    seq_len=seq_len,
                    eval_batches=config.eval_batches,
                    seed=seed + 7777,
                )
                curve.append(
                    {
                        "step": float(step),
                        "train_bpc": m.init_bpc,
                        "val_ce": v_ce,
                        "val_bpc": v_bpc,
                        "val_ppl": v_ppl,
                    }
                )
        final_ce, final_bpc, final_ppl = (
            curve[-1]["val_ce"],
            curve[-1]["val_bpc"],
            curve[-1]["val_ppl"],
        )
        n_params = model.trainable_param_count
        bpp = model.bytes_per_trainable_param
        prompt_ids = torch.tensor(ds.tokenizer.encode(config.prompt), dtype=torch.long)
        sample_txt = ds.tokenizer.decode(
            model.generate(
                prompt_ids, config.gen_tokens, temperature=config.gen_temperature
            )[0].tolist()
        )

    return {
        "variant": variant,
        "seed": seed,
        "final_ce": final_ce,
        "final_bpc": final_bpc,
        "final_ppl": final_ppl,
        "trainable_params": int(n_params),
        "bytes_per_param": float(bpp),
        "curve": curve,
        "sample": sample_txt,
        "hardware_device": get_hardware_device_name(device),
        "peak_vram_mb": get_peak_vram_mb(device),
        "train_time_s": time.perf_counter() - t0,
    }


def _summarize_bpc_matrix(bpc_matrix: list[list[float]]) -> dict[str, float]:
    n = len(bpc_matrix)
    final_row = bpc_matrix[-1]
    final_avg_bpc = sum(final_row) / float(max(1, n))
    peaks = [min(bpc_matrix[i][j] for i in range(j, n)) for j in range(n)]
    peak_avg_bpc = sum(peaks) / float(max(1, n))
    forgets = [final_row[j] - peaks[j] for j in range(max(0, n - 1))]
    forgetting_bpc = sum(forgets) / float(max(1, len(forgets))) if forgets else 0.0
    final_avg_ppl = sum(2.0**b for b in final_row) / float(max(1, n))
    return {
        "final_avg_bpc": final_avg_bpc,
        "peak_avg_bpc": peak_avg_bpc,
        "forgetting_bpc": forgetting_bpc,
        "final_avg_ppl": final_avg_ppl,
    }


def _run_continual_4dom_seed(
    variant: str,
    seed: int,
    config: LMExperimentConfig,
    corpus: ContinualDomainCorpus,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(seed)
    reset_peak_vram(device)
    t0 = time.perf_counter()
    v_cfg = build_lm_variant_config(variant, config.model)
    seq_len = v_cfg.arch.seq_len
    dom_order = list(corpus.domain_order)
    bpc_matrix: list[list[float]] = []

    if variant == "Ref_Backprop_AdamW":
        from spring_pc.diagnostics.lm_backprop import BackpropLMTrainer, BackpropSeqLM

        pc_seed = SpringPCSeqLM(v_cfg, seed=seed, device=device)
        bp_model = BackpropSeqLM.from_pc_model(pc_seed)
        trainer = BackpropLMTrainer(
            bp_model, lr=config.bp_lr, weight_decay=config.bp_weight_decay
        )
        for d_idx, dom_name in enumerate(dom_order):
            ds = corpus.domains[dom_name]
            tr_gen = make_generator(seed * 1009 + d_idx * 31, device="cpu")
            for _ in range(config.total_steps):
                xb, yb = ds.sample_batch(
                    "train", config.batch_size, seq_len, device=device, generator=tr_gen
                )
                trainer.train_step(xb, yb)
            row = [
                _eval_dataset_bp(
                    bp_model,
                    corpus.domains[ev_name],
                    batch_size=config.batch_size,
                    seq_len=seq_len,
                    eval_batches=config.eval_batches,
                    seed=seed + 5000 + ev_i,
                    device=device,
                )[1]
                for ev_i, ev_name in enumerate(dom_order)
            ]
            bpc_matrix.append(row)
        samples = {
            dn: corpus.tokenizer.decode(
                bp_model.generate(
                    torch.tensor(
                        corpus.tokenizer.encode(DOMAIN_PROMPTS.get(dn, "The ")), dtype=torch.long
                    ),
                    config.gen_tokens,
                    temperature=config.gen_temperature,
                    seed=seed + i,
                )[0].tolist()
            )
            for i, dn in enumerate(dom_order)
        }
        bpp = 12.0
        pct_flex = 100.0
        ffn_events_n = 0
        readout_events_n = 0
    else:
        model = SpringPCSeqLM(v_cfg, seed=seed, device=device)
        oracle: OracleEWCPolicy | None = (
            OracleEWCPolicy(
                ewc_lambda=config.model.plasticity.ewc_lambda,
                lambda_max=config.model.plasticity.lambda_max,
                normalize=True,
            )
            if variant == "P3_iPC_OracleEWC"
            else None
        )
        for d_idx, dom_name in enumerate(dom_order):
            ds = corpus.domains[dom_name]
            tr_gen = make_generator(seed * 1009 + d_idx * 31, device="cpu")
            for _ in range(config.total_steps):
                xb, yb = ds.sample_batch(
                    "train", config.batch_size, seq_len, device=device, generator=tr_gen
                )
                model.train_step(xb, yb)

            if oracle is not None:
                ewc_gen = make_generator(seed + 8888 + d_idx, device="cpu")
                ewc_batches = [
                    ds.sample_batch(
                        "train", config.batch_size, seq_len, device=device, generator=ewc_gen
                    )
                    for _ in range(min(32, config.eval_batches))
                ]
                model.apply_oracle_ewc_consolidation(oracle, ewc_batches)

            row = [
                _eval_dataset_pc(
                    model,
                    corpus.domains[ev_name],
                    batch_size=config.batch_size,
                    seq_len=seq_len,
                    eval_batches=config.eval_batches,
                    seed=seed + 5000 + ev_i,
                )[1]
                for ev_i, ev_name in enumerate(dom_order)
            ]
            bpc_matrix.append(row)

        samples = {
            dn: corpus.tokenizer.decode(
                model.generate(
                    torch.tensor(
                        corpus.tokenizer.encode(DOMAIN_PROMPTS.get(dn, "The ")), dtype=torch.long
                    ),
                    config.gen_tokens,
                    temperature=config.gen_temperature,
                )[0].tolist()
            )
            for dn in dom_order
        }
        bpp = model.bytes_per_trainable_param
        pct_flex = model.flexibility_summary()["pct_flexible"]
        ffn_events_n = len(model.all_ffn_events())
        readout_events_n = len(model.all_readout_events())

    metrics = _summarize_bpc_matrix(bpc_matrix)
    return {
        "variant": variant,
        "seed": seed,
        "domain_order": dom_order,
        "bpc_matrix": bpc_matrix,
        **metrics,
        "bytes_per_param": float(bpp),
        "pct_flexible": float(pct_flex),
        "ffn_events_count": int(ffn_events_n),
        "readout_events_count": int(readout_events_n),
        "samples": samples,
        "hardware_device": get_hardware_device_name(device),
        "peak_vram_mb": get_peak_vram_mb(device),
        "train_time_s": time.perf_counter() - t0,
    }


def run_lm_benchmark(
    config: LMExperimentConfig,
    *,
    resume: bool = True,
    seeds_override: tuple[int, ...] | None = None,
    dataset_override: TokenStreamDataset | None = None,
    corpus_override: ContinualDomainCorpus | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run Phase 3 single-domain (M2.1) or 4-domain continual (M3b) LM benchmark."""
    dev = resolve_device(config.device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = seeds_override if seeds_override is not None else config.seeds
    provenance = compute_provenance_hash(config.to_dict())
    store = CheckpointStore(out_dir / "checkpoints", provenance)

    ds: TokenStreamDataset | None = dataset_override
    corpus: ContinualDomainCorpus | None = corpus_override
    if config.mode == "single_domain" and ds is None:
        ds = load_char_dataset(data_dir=config.data_dir, val_fraction=config.val_fraction)
    elif config.mode == "continual_4dom" and corpus is None:
        corpus = load_continual_4dom_corpus(
            data_dir=Path(config.data_dir) / "continual_4dom", raw_dir=config.data_dir
        )

    runs: dict[str, list[dict[str, Any]]] = {v: [] for v in config.variants}
    for variant in config.variants:
        for seed in seeds:
            cached = store.load(variant, seed) if resume else None
            if cached is not None:
                runs[variant].append(cached)
                continue
            if config.mode == "single_domain":
                assert ds is not None
                rec = _run_single_domain_seed(variant, seed, config, ds, dev)
            else:
                assert corpus is not None
                rec = _run_continual_4dom_seed(variant, seed, config, corpus, dev)
            store.save(variant, seed, rec)
            runs[variant].append(rec)

    summary: dict[str, Any] = {}
    for variant, v_runs in runs.items():
        if config.mode == "single_domain":
            summary[variant] = {
                "final_bpc": mean_std([r["final_bpc"] for r in v_runs]).to_dict(),
                "final_ppl": mean_std([r["final_ppl"] for r in v_runs]).to_dict(),
                "bytes_per_param": float(v_runs[0]["bytes_per_param"]) if v_runs else 0.0,
            }
        else:
            summary[variant] = {
                "final_avg_bpc": mean_std([r["final_avg_bpc"] for r in v_runs]).to_dict(),
                "peak_avg_bpc": mean_std([r["peak_avg_bpc"] for r in v_runs]).to_dict(),
                "forgetting_bpc": mean_std([r["forgetting_bpc"] for r in v_runs]).to_dict(),
                "final_avg_ppl": mean_std([r["final_avg_ppl"] for r in v_runs]).to_dict(),
                "pct_flexible": mean_std([r["pct_flexible"] for r in v_runs]).to_dict(),
                "bytes_per_param": float(v_runs[0]["bytes_per_param"]) if v_runs else 0.0,
            }

    tests: dict[str, Any] = {}
    if len(config.variants) >= 2 and len(seeds) >= 2:
        metric_key = "final_bpc" if config.mode == "single_domain" else "final_avg_bpc"
        anchor = config.variants[-1]
        a_vals = [r[metric_key] for r in runs[anchor]]
        for other in config.variants[:-1]:
            o_vals = [r[metric_key] for r in runs[other]]
            tests[f"{anchor}_vs_{other}"] = paired_t_test(a_vals, o_vals).to_dict()

    payload: dict[str, Any] = {
        "name": config.name,
        "mode": config.mode,
        "domain_order": list(DOMAIN_NAMES) if config.mode == "continual_4dom" else ["single"],
        "provenance_hash": provenance,
        "seeds": list(seeds),
        "variants": list(config.variants),
        "runs": runs,
        "summary": summary,
        "paired_t_tests": tests,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(format_lm_markdown_table(payload), encoding="utf-8")
    if generate_plots:
        generate_lm_figures(payload, out_dir / "figures")
    return payload
