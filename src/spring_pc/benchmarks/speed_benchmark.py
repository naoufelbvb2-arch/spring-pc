"""Stage 2 GPU Speed Acceleration & Parity Benchmarks (strictly zero-autograd).

Provides the 3 standardized Colab Tesla T4 / CUDA benchmark harnesses:
1. ``run_kernel_microbenchmark`` (Cell 2): 1M-parameter Phase B optimizer microbenchmark
   comparing Eager 5.0 B/p, FastEager 5.0 B/p, Triton Fused 5.0 B/p (G_mat=0 & G_mat>0),
   and PyTorch AdamW (12.0 B/p) via isolated ``spring_pc.diagnostics.lm_backprop``.
2. ``run_dual_scale_throughput_benchmark`` (Cell 3): End-to-end T=2 throughput & Peak VRAM
   comparison across Scale A (277k M3b micro) and Scale B (~8.5M-10M medium) for
   ``Ref_Backprop_AdamW`` vs. all 5 Spring-PC backends (``eager``, ``fast_eager``,
   ``triton``, ``compiled``, ``triton_compiled``), plus Dynamo graph-break verification.
3. ``run_continual_parity_verification`` (Cell 4): Full 1-seed (seed=42) 6,000-step
   4-domain continual benchmark on the frozen M3b V=97 corpus verifying quality parity,
   Wave 1/2 survival, and exact 0.000000 locked key/tau/ceiling drift at accelerated speed.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from spring_pc.backends import (
    BackendName,
    EagerBackend,
    FastEagerBackend,
    is_inductor_available,
    is_triton_available,
    resolve_backend_name,
    triton_tri_state_spring_step,
)
from spring_pc.benchmarks.lm_runner import (
    _eval_dataset_pc,
    _summarize_bpc_matrix,
    build_lm_variant_config,
)
from spring_pc.config.lm import (
    LMModelConfig,
    load_lm_experiment_config,
)
from spring_pc.data.text_tasks import (
    DOMAIN_PROMPTS,
    ContinualDomainCorpus,
    load_continual_4dom_corpus,
)
from spring_pc.lm.compiled_ipc import make_pure_ipc_forces_fn
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.synapse.quant import CompressedTriStateTensor
from spring_pc.utils.seeding import make_generator, resolve_device, seed_everything
from spring_pc.utils.telemetry import get_hardware_device_name, get_peak_vram_mb, reset_peak_vram


def configure_strict_fp32_determinism() -> dict[str, Any]:
    """Disable TF32 on CUDA and report host hardware / PyTorch / Triton runtime info."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    triton_ver = "unavailable"
    if is_triton_available():
        try:
            import triton  # type: ignore[import-not-found]

            triton_ver = str(getattr(triton, "__version__", "installed"))
        except ImportError:
            triton_ver = "unavailable"
    dev = resolve_device("auto")
    return {
        "device": str(dev),
        "hardware_device": get_hardware_device_name(dev),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "triton_available": is_triton_available(),
        "triton_version": triton_ver,
        "inductor_available": is_inductor_available(),
        "allow_tf32_matmul": (
            bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False
        ),
        "resolved_auto_backend": resolve_backend_name("auto", device=dev),
    }


def _sync_if_cuda(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _reset_cuda_and_dynamo(dev: torch.device) -> None:
    gc.collect()
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "reset"):
        dynamo.reset()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    reset_peak_vram(dev)


@torch.no_grad()
def run_kernel_microbenchmark(
    n_params: int = 1_000_000,
    *,
    device: torch.device | str = "auto",
    warmup: int = 20,
    iters: int = 100,
    include_adamw: bool = True,
) -> dict[str, Any]:
    """Cell 2: 1M-parameter pure Phase B optimizer-step microbenchmark (ms/step & GB/s)."""
    dev = resolve_device(device)
    seed_everything(42)
    w_init = torch.randn((n_params,), dtype=torch.float32, device=dev) * 0.02
    g_force = torch.randn((n_params,), dtype=torch.float32, device=dev) * 0.01

    results: dict[str, dict[str, float]] = {}

    def _bench_backend(
        label: str,
        backend_obj: EagerBackend | FastEagerBackend,
        g_mat_scale: float,
        hbm_bpp: float,
    ) -> None:
        comp = CompressedTriStateTensor.from_float32(w_init, lambda_max=100.0, device=dev)
        gen = make_generator(42, device="cpu" if isinstance(backend_obj, EagerBackend) else dev)
        for _ in range(warmup):
            backend_obj.fused_tri_state_spring_step_compressed(
                comp.W,
                comp.W0,
                comp.Lambda_q,
                g_force,
                eta_eff=0.002,
                spring_eta=0.05,
                lambda_max=100.0,
                decoupled_decay=2.0e-5,
                g_mat_scale=g_mat_scale,
                tau_z0=1.75,
                c_tau=1.5,
                generator=gen,
            )
        _sync_if_cuda(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            backend_obj.fused_tri_state_spring_step_compressed(
                comp.W,
                comp.W0,
                comp.Lambda_q,
                g_force,
                eta_eff=0.002,
                spring_eta=0.05,
                lambda_max=100.0,
                decoupled_decay=2.0e-5,
                g_mat_scale=g_mat_scale,
                tau_z0=1.75,
                c_tau=1.5,
                generator=gen,
            )
        _sync_if_cuda(dev)
        elapsed = max(time.perf_counter() - t0, 1.0e-9)
        ms = (elapsed / float(max(1, iters))) * 1000.0
        eff_gb_s = (hbm_bpp * float(n_params) * float(iters)) / (elapsed * 1.0e9)
        results[label] = {
            "n_params": float(n_params),
            "bytes_per_param": 5.0,
            "hbm_bytes_per_param_step": hbm_bpp,
            "ms_per_step": ms,
            "effective_gb_s": eff_gb_s,
        }

    eager_b = EagerBackend()
    fast_b = FastEagerBackend()
    _bench_backend("Eager_5B_PlasticOnly", eager_b, 0.0, 11.0)
    _bench_backend("Eager_5B_FullConsolidation", eager_b, 0.35, 19.0)
    _bench_backend("FastEager_5B_PlasticOnly", fast_b, 0.0, 11.0)
    _bench_backend("FastEager_5B_FullConsolidation", fast_b, 0.35, 19.0)

    if is_triton_available() and dev.type == "cuda":
        for label, g_scale, hbm_bpp in (
            ("Triton_5B_PlasticOnly", 0.0, 11.0),
            ("Triton_5B_FullConsolidation", 0.35, 19.0),
        ):
            comp = CompressedTriStateTensor.from_float32(w_init, lambda_max=100.0, device=dev)
            for s in range(warmup):
                triton_tri_state_spring_step(
                    comp.W,
                    comp.W0,
                    comp.Lambda_q,
                    g_force,
                    eta_eff=0.002,
                    spring_eta=0.05,
                    lambda_max=100.0,
                    decoupled_decay=2.0e-5,
                    g_mat_scale=g_scale,
                    tau_z0=1.75,
                    c_tau=1.5,
                    seed_w=100 + s,
                    seed_w0=200 + s,
                    seed_lam=300 + s,
                )
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            for s in range(iters):
                triton_tri_state_spring_step(
                    comp.W,
                    comp.W0,
                    comp.Lambda_q,
                    g_force,
                    eta_eff=0.002,
                    spring_eta=0.05,
                    lambda_max=100.0,
                    decoupled_decay=2.0e-5,
                    g_mat_scale=g_scale,
                    tau_z0=1.75,
                    c_tau=1.5,
                    seed_w=1000 + s,
                    seed_w0=2000 + s,
                    seed_lam=3000 + s,
                )
            _sync_if_cuda(dev)
            elapsed = max(time.perf_counter() - t0, 1.0e-9)
            ms = (elapsed / float(max(1, iters))) * 1000.0
            eff_gb_s = (hbm_bpp * float(n_params) * float(iters)) / (elapsed * 1.0e9)
            results[label] = {
                "n_params": float(n_params),
                "bytes_per_param": 5.0,
                "hbm_bytes_per_param_step": hbm_bpp,
                "ms_per_step": ms,
                "effective_gb_s": eff_gb_s,
            }

    if include_adamw:
        from spring_pc.diagnostics.lm_backprop import benchmark_adamw_optimizer_step

        results["PyTorch_AdamW_12B"] = benchmark_adamw_optimizer_step(
            n_params=n_params, device=dev, warmup=warmup, iters=iters
        )

    eager_p_ms = results["Eager_5B_PlasticOnly"]["ms_per_step"]
    eager_c_ms = results["Eager_5B_FullConsolidation"]["ms_per_step"]
    for label, row in results.items():
        ref_ms = eager_p_ms if "PlasticOnly" in label else eager_c_ms
        row["speedup_vs_eager"] = ref_ms / max(row["ms_per_step"], 1.0e-9)

    return {
        "n_params": n_params,
        "device": str(dev),
        "hardware_device": get_hardware_device_name(dev),
        "kernels": results,
    }


def build_scale_lm_config(scale_name: str) -> tuple[LMModelConfig, int]:
    """Return ``(LMModelConfig, batch_size)`` for Scale A (277k M3b) or Scale B (~8.5M-10M)."""
    if scale_name == "scale_a_277k":
        cfg = LMModelConfig.from_preset(
            "v4_continual",
            vocab_size=97,
            seq_len=64,
            n_blocks=2,
            d_model=128,
            n_heads=4,
            d_ffn=256,
        )
        return cfg, 16
    if scale_name == "scale_b_10m":
        base = LMModelConfig.from_preset(
            "v4_continual",
            vocab_size=97,
            seq_len=128,
            n_blocks=4,
            d_model=512,
            n_heads=8,
            d_ffn=1024,
        )
        cfg = replace(
            base,
            dendritic=replace(
                base.dendritic,
                k_wake=256,
                blackout_k_min=104.0,
            ),
        )
        return cfg, 16
    raise ValueError(f"Unknown scale_name: {scale_name!r}")


@torch.no_grad()
def verify_ipc_zero_graph_breaks(
    model_cfg: LMModelConfig,
    *,
    batch_size: int = 16,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Use ``torch._dynamo.explain`` to verify 0 graph breaks on the pure T=2 iPC graph."""
    dev = resolve_device(device)
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is None or not hasattr(dynamo, "explain"):
        return {"supported": False, "graph_break_count": -1, "graph_count": -1}

    cfg = replace(
        model_cfg,
        arch=replace(model_cfg.arch, use_fused_qkv=True),
        plasticity=replace(model_cfg.plasticity, backend="fast_eager"),
    )
    model = SpringPCSeqLM(cfg, seed=42, device=dev)
    gen = make_generator(7, device="cpu")
    xb = torch.randint(0, cfg.arch.vocab_size, (batch_size, cfg.arch.seq_len), generator=gen).to(
        dev
    )
    yb = torch.randint(0, cfg.arch.vocab_size, (batch_size, cfg.arch.seq_len), generator=gen).to(
        dev
    )
    eff_gates, readout_gate = model._compute_context_gates(xb)
    ffn_g_t = (
        tuple(eff_gates[2 * b + 1] for b in range(cfg.arch.n_blocks))
        if eff_gates is not None
        else ()
    )
    raw_ws = tuple(p.raw_tensors()[0] for p in model.params)
    pure_fn = make_pure_ipc_forces_fn(
        n_blocks=cfg.arch.n_blocks,
        d_model=cfg.arch.d_model,
        n_heads=cfg.arch.n_heads,
        d_ffn=cfg.arch.d_ffn,
        vocab_size=cfg.arch.vocab_size,
        rms_norm_eps=cfg.arch.rms_norm_eps,
        use_qk_norm=cfg.arch.use_qk_norm,
        use_fused_qkv=True,
        T_relax=cfg.ipc.T_relax,
        eta_x=cfg.ipc.eta_x,
        beta_ce=cfg.ipc.beta_ce,
        node_step_damping=cfg.ipc.node_step_damping,
        has_ffn_gates=bool(model.ffn_adapters),
        has_readout=model.readout_adapter is not None,
    )
    _reset_cuda_and_dynamo(dev)
    explanation = dynamo.explain(pure_fn)(
        xb,
        yb,
        model.embeddings.token_table_f32,
        model.embeddings.pos_table_f32,
        model._shared_causal_mask,
        raw_ws,
        ffn_g_t,
        readout_gate,
    )
    return {
        "supported": True,
        "graph_break_count": int(getattr(explanation, "graph_break_count", -1)),
        "graph_count": int(getattr(explanation, "graph_count", -1)),
    }


def run_dual_scale_throughput_benchmark(
    *,
    device: torch.device | str = "auto",
    warmup: int = 12,
    iters: int = 40,
    scales: tuple[str, ...] = ("scale_a_277k", "scale_b_10m"),
    backends: tuple[BackendName, ...] = (
        "eager",
        "fast_eager",
        "triton",
        "compiled",
        "triton_compiled",
    ),
    include_backprop: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Cell 3: Dual-scale end-to-end throughput (steps/s) & Peak VRAM (MB) benchmark."""
    dev = resolve_device(device)
    scale_results: dict[str, Any] = {}

    for scale_name in scales:
        base_cfg, batch_size = build_scale_lm_config(scale_name)
        entries: dict[str, dict[str, Any]] = {}

        if include_backprop:
            from spring_pc.diagnostics.lm_backprop import benchmark_backprop_lm_throughput

            _reset_cuda_and_dynamo(dev)
            bp_res = benchmark_backprop_lm_throughput(
                base_cfg,
                batch_size=batch_size,
                device=dev,
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
            entries["Ref_Backprop_AdamW"] = bp_res

        for b_name in backends:
            if b_name in ("triton", "triton_compiled") and not (
                is_triton_available() and dev.type == "cuda"
            ):
                continue
            if b_name in ("compiled", "triton_compiled") and not (
                is_inductor_available() and dev.type == "cuda"
            ):
                continue

            _reset_cuda_and_dynamo(dev)
            seed_everything(seed)
            use_fused = b_name != "eager"
            cfg = replace(
                base_cfg,
                arch=replace(base_cfg.arch, use_fused_qkv=use_fused),
                plasticity=replace(base_cfg.plasticity, backend=b_name),
            )
            model = SpringPCSeqLM(cfg, seed=seed, device=dev)
            gen = make_generator(seed + 13, device="cpu")
            # Pre-stage 8 batches on GPU to isolate compute/memory speed from host PCIe copies
            batches = [
                (
                    torch.randint(
                        0, cfg.arch.vocab_size, (batch_size, cfg.arch.seq_len), generator=gen
                    ).to(dev),
                    torch.randint(
                        0, cfg.arch.vocab_size, (batch_size, cfg.arch.seq_len), generator=gen
                    ).to(dev),
                )
                for _ in range(8)
            ]

            for s in range(warmup):
                xb, yb = batches[s % 8]
                model.train_step(xb, yb)
            _sync_if_cuda(dev)

            t0 = time.perf_counter()
            for s in range(iters):
                xb, yb = batches[s % 8]
                model.train_step(xb, yb)
            _sync_if_cuda(dev)
            elapsed = max(time.perf_counter() - t0, 1.0e-9)

            steps_per_sec = float(iters) / elapsed
            ms_per_step = (elapsed / float(max(1, iters))) * 1000.0
            entries[b_name] = {
                "trainable_params": float(model.trainable_param_count),
                "bytes_per_param": float(model.bytes_per_trainable_param),
                "use_fused_qkv": use_fused,
                "steps_per_sec": steps_per_sec,
                "ms_per_step": ms_per_step,
                "peak_vram_mb": get_peak_vram_mb(dev),
            }
            del model

        eager_sps = float(entries.get("eager", {}).get("steps_per_sec", 0.0))
        bp_sps = float(entries.get("Ref_Backprop_AdamW", {}).get("steps_per_sec", 0.0))
        bp_vram = float(entries.get("Ref_Backprop_AdamW", {}).get("peak_vram_mb", 0.0))
        for row in entries.values():
            sps = float(row["steps_per_sec"])
            row["speedup_vs_eager"] = sps / eager_sps if eager_sps > 0.0 else 0.0
            row["ratio_vs_backprop"] = sps / bp_sps if bp_sps > 0.0 else 0.0
            if bp_vram > 0.0:
                row["vram_savings_vs_backprop_pct"] = (
                    100.0 * (bp_vram - float(row["peak_vram_mb"])) / bp_vram
                )
            else:
                row["vram_savings_vs_backprop_pct"] = 0.0

        scale_results[scale_name] = {
            "arch": {
                "n_blocks": base_cfg.arch.n_blocks,
                "d_model": base_cfg.arch.d_model,
                "n_heads": base_cfg.arch.n_heads,
                "d_ffn": base_cfg.arch.d_ffn,
                "seq_len": base_cfg.arch.seq_len,
                "batch_size": batch_size,
            },
            "variants": entries,
        }

    # Verify zero Dynamo graph breaks on Scale A pure T=2 iPC graph
    scale_a_cfg, scale_a_bs = build_scale_lm_config("scale_a_277k")
    graph_break_audit = verify_ipc_zero_graph_breaks(
        scale_a_cfg, batch_size=scale_a_bs, device=dev
    )
    _reset_cuda_and_dynamo(dev)

    return {
        "device": str(dev),
        "hardware_device": get_hardware_device_name(dev),
        "warmup": warmup,
        "iters": iters,
        "dynamo_ipc_audit": graph_break_audit,
        "scales": scale_results,
    }


def _snapshot_locked_state(model: SpringPCSeqLM) -> dict[str, Any]:
    """Snapshot all currently committed dendritic keys/taus and ceiling-frozen (q==255) params."""
    keys_snap: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for idx, adp in model.ffn_adapters.items():
        mask = adp.bank.committed.clone()
        keys_snap[f"ffn_{idx}"] = (
            mask,
            adp.bank.keys.clone(),
            adp.bank.adaptive_tau.clone(),
        )
    if model.readout_adapter is not None:
        r_adp = model.readout_adapter
        keys_snap["readout"] = (
            r_adp.bank.committed.clone(),
            r_adp.bank.keys.clone(),
            r_adp.bank.adaptive_tau.clone(),
        )

    ceil_snap: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for p in model.params:
        if p.compressed:
            w_raw, w0_raw, q_raw = p.raw_tensors()
            c_mask = q_raw == 255
            if bool(c_mask.any().item()):
                ceil_snap[p.name] = (
                    c_mask.clone(),
                    w_raw[c_mask].clone(),
                    w0_raw[c_mask].clone(),
                )
    return {"keys": keys_snap, "ceil": ceil_snap}


def _measure_locked_drift(model: SpringPCSeqLM, snap: dict[str, Any]) -> dict[str, float]:
    """Measure exact max absolute drift on previously committed keys/taus & ceiling weights."""
    max_key_drift = 0.0
    max_tau_drift = 0.0
    keys_snap: dict[str, tuple[Tensor, Tensor, Tensor]] = snap["keys"]
    for idx, adp in model.ffn_adapters.items():
        mask, k_ref, t_ref = keys_snap[f"ffn_{idx}"]
        if bool(mask.any().item()):
            kd = float((adp.bank.keys[mask] - k_ref[mask]).abs().max().item())
            td = float((adp.bank.adaptive_tau[mask] - t_ref[mask]).abs().max().item())
            max_key_drift = max(max_key_drift, kd)
            max_tau_drift = max(max_tau_drift, td)
    if model.readout_adapter is not None and "readout" in keys_snap:
        mask, k_ref, t_ref = keys_snap["readout"]
        if bool(mask.any().item()):
            kd = float((model.readout_adapter.bank.keys[mask] - k_ref[mask]).abs().max().item())
            td = float(
                (model.readout_adapter.bank.adaptive_tau[mask] - t_ref[mask]).abs().max().item()
            )
            max_key_drift = max(max_key_drift, kd)
            max_tau_drift = max(max_tau_drift, td)

    max_ceil_w_drift = 0.0
    max_ceil_w0_drift = 0.0
    ceil_snap: dict[str, tuple[Tensor, Tensor, Tensor]] = snap["ceil"]
    for p in model.params:
        if p.name in ceil_snap:
            c_mask, w_ref, w0_ref = ceil_snap[p.name]
            w_raw, w0_raw, _ = p.raw_tensors()
            wd = float((w_raw[c_mask].float() - w_ref.float()).abs().max().item())
            w0d = float((w0_raw[c_mask].float() - w0_ref.float()).abs().max().item())
            max_ceil_w_drift = max(max_ceil_w_drift, wd)
            max_ceil_w0_drift = max(max_ceil_w0_drift, w0d)

    return {
        "max_locked_key_drift": max_key_drift,
        "max_locked_tau_drift": max_tau_drift,
        "max_ceiling_w_drift": max_ceil_w_drift,
        "max_ceiling_w0_drift": max_ceil_w0_drift,
    }


@torch.no_grad()
def run_continual_parity_verification(
    *,
    config_path: str | Path = "configs/p3_m3b_continual_4dom.yaml",
    data_dir: str | Path = "data/text",
    corpus_override: ContinualDomainCorpus | None = None,
    backend: BackendName = "auto",
    use_fused_qkv: bool = True,
    seed: int = 42,
    total_steps_per_domain: int | None = None,
    batch_size: int | None = None,
    eval_batches: int | None = None,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Cell 4: Full 1-seed (seed=42) 6,000-step 4-domain continual parity verification."""
    dev = resolve_device(device)
    _reset_cuda_and_dynamo(dev)
    configure_strict_fp32_determinism()
    seed_everything(seed)

    exp_cfg = load_lm_experiment_config(config_path)
    steps_per_dom = (
        int(total_steps_per_domain)
        if total_steps_per_domain is not None
        else int(exp_cfg.total_steps)
    )
    bsz = int(batch_size) if batch_size is not None else int(exp_cfg.batch_size)
    n_eval = int(eval_batches) if eval_batches is not None else int(exp_cfg.eval_batches)

    corpus = (
        corpus_override
        if corpus_override is not None
        else load_continual_4dom_corpus(
            data_dir=Path(data_dir) / "continual_4dom", raw_dir=data_dir
        )
    )

    base_v_cfg = build_lm_variant_config("P3_Spring_iPC_DendriticFFN", exp_cfg.model)
    resolved_b = cast(BackendName, resolve_backend_name(backend, device=dev))
    v_cfg = replace(
        base_v_cfg,
        arch=replace(base_v_cfg.arch, use_fused_qkv=use_fused_qkv),
        plasticity=replace(base_v_cfg.plasticity, backend=resolved_b),
    )

    model = SpringPCSeqLM(v_cfg, seed=seed, device=dev)
    seq_len = v_cfg.arch.seq_len
    dom_order = list(corpus.domain_order)
    bpc_matrix: list[list[float]] = []

    max_key_drift = 0.0
    max_tau_drift = 0.0
    max_ceil_w_drift = 0.0
    max_ceil_w0_drift = 0.0
    prev_snap: dict[str, Any] | None = None

    _sync_if_cuda(dev)
    t_train_start = time.perf_counter()
    train_elapsed_s = 0.0

    for d_idx, dom_name in enumerate(dom_order):
        ds = corpus.domains[dom_name]
        tr_gen = make_generator(seed * 1009 + d_idx * 31, device="cpu")
        _sync_if_cuda(dev)
        t_dom0 = time.perf_counter()
        for _ in range(steps_per_dom):
            xb, yb = ds.sample_batch("train", bsz, seq_len, device=dev, generator=tr_gen)
            model.train_step(xb, yb)
        _sync_if_cuda(dev)
        train_elapsed_s += time.perf_counter() - t_dom0

        if prev_snap is not None:
            drifts = _measure_locked_drift(model, prev_snap)
            max_key_drift = max(max_key_drift, drifts["max_locked_key_drift"])
            max_tau_drift = max(max_tau_drift, drifts["max_locked_tau_drift"])
            max_ceil_w_drift = max(max_ceil_w_drift, drifts["max_ceiling_w_drift"])
            max_ceil_w0_drift = max(max_ceil_w0_drift, drifts["max_ceiling_w0_drift"])
        prev_snap = _snapshot_locked_state(model)

        row = [
            _eval_dataset_pc(
                model,
                corpus.domains[ev_name],
                batch_size=bsz,
                seq_len=seq_len,
                eval_batches=n_eval,
                seed=seed + 5000 + ev_i,
            )[1]
            for ev_i, ev_name in enumerate(dom_order)
        ]
        bpc_matrix.append(row)

    total_wall_s = time.perf_counter() - t_train_start
    total_steps = steps_per_dom * len(dom_order)
    steps_per_sec = float(total_steps) / max(train_elapsed_s, 1.0e-9)

    ffn_sv, ffn_nb, ffn_pct = model.ffn_survival_summary()
    read_sv, read_nb, read_pct = model.readout_survival_summary()
    tot_sv = ffn_sv + read_sv
    tot_nb = ffn_nb + read_nb
    tot_pct = 100.0 * float(tot_sv) / float(tot_nb) if tot_nb > 0 else 100.0

    ffn_events = [
        {
            "step": int(e.step),
            "module": e.module_name,
            "n_awakened": len(e.newborn_indices),
            "active_count": float(e.active_count),
            "specialized_occupancy": float(e.specialized_occupancy),
        }
        for e in model.all_ffn_events()
    ]
    readout_events = [
        {
            "step": int(e.step),
            "module": e.module_name,
            "n_awakened": len(e.newborn_indices),
            "active_count": float(e.active_count),
            "specialized_occupancy": float(e.specialized_occupancy),
        }
        for e in model.all_readout_events()
    ]

    samples = {
        dn: corpus.tokenizer.decode(
            model.generate(
                torch.tensor(
                    corpus.tokenizer.encode(DOMAIN_PROMPTS.get(dn, "The ")), dtype=torch.long
                ),
                exp_cfg.gen_tokens,
                temperature=exp_cfg.gen_temperature,
            )[0].tolist()
        )
        for dn in dom_order
    }

    metrics = _summarize_bpc_matrix(bpc_matrix)
    flex = model.flexibility_summary()
    return {
        "variant": "P3_Spring_iPC_DendriticFFN",
        "backend": resolved_b,
        "use_fused_qkv": use_fused_qkv,
        "seed": seed,
        "steps_per_domain": steps_per_dom,
        "total_steps": total_steps,
        "domain_order": dom_order,
        "bpc_matrix": bpc_matrix,
        **metrics,
        "trainable_params": int(model.trainable_param_count),
        "bytes_per_param": float(model.bytes_per_trainable_param),
        "pct_flexible": float(flex["pct_flexible"]),
        "pct_ceiling": float(flex["pct_ceiling"]),
        "ffn_events": ffn_events,
        "readout_events": readout_events,
        "ffn_survival": {"survived": ffn_sv, "newborns": ffn_nb, "pct": ffn_pct},
        "readout_survival": {"survived": read_sv, "newborns": read_nb, "pct": read_pct},
        "total_survival": {"survived": tot_sv, "newborns": tot_nb, "pct": tot_pct},
        "drift_audit": {
            "max_locked_key_drift": max_key_drift,
            "max_locked_tau_drift": max_tau_drift,
            "max_ceiling_w_drift": max_ceil_w_drift,
            "max_ceiling_w0_drift": max_ceil_w0_drift,
        },
        "train_time_s": train_elapsed_s,
        "total_wall_s": total_wall_s,
        "steps_per_sec": steps_per_sec,
        "peak_vram_mb": get_peak_vram_mb(dev),
        "hardware_device": get_hardware_device_name(dev),
        "samples": samples,
    }


def format_stage2_markdown_report(payload: dict[str, Any]) -> str:
    """Format a publication-ready Markdown summary of Stage 2 speed & parity results."""
    lines: list[str] = ["# Spring-PC v4.0 — Stage 2 GPU Speed & Parity Report", ""]
    env = payload.get("environment", {})
    if env:
        lines.append(
            f"**Hardware:** `{env.get('hardware_device', 'unknown')}` | "
            f"**PyTorch:** `{env.get('torch_version', '?')}` | "
            f"**Triton:** `{env.get('triton_version', '?')}` | "
            f"**TF32:** `{env.get('allow_tf32_matmul', False)}`"
        )
        lines.append("")

    km = payload.get("kernel_microbenchmark", {})
    if km and km.get("kernels"):
        lines.append(f"## 1. Kernel Microbenchmark ({km.get('n_params', 0):,} params)")
        lines.append("")
        lines.append("| Kernel | State (B/p) | ms/step | Eff. GB/s | Speedup vs Eager |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, row in km["kernels"].items():
            lines.append(
                f"| `{name}` | {row['bytes_per_param']:.1f} | {row['ms_per_step']:.4f} | "
                f"{row['effective_gb_s']:.2f} | {row['speedup_vs_eager']:.2f}x |"
            )
        lines.append("")

    ds = payload.get("dual_scale_throughput", {})
    if ds and ds.get("scales"):
        audit = ds.get("dynamo_ipc_audit", {})
        lines.append("## 2. Dual-Scale End-to-End Throughput & Peak VRAM")
        if audit.get("supported"):
            lines.append(
                f"- **Compiled `T=2` iPC Dynamo Audit:** "
                f"`graph_break_count = {audit['graph_break_count']}`, "
                f"`graph_count = {audit['graph_count']}`"
            )
        lines.append("")
        for s_name, s_data in ds["scales"].items():
            arch = s_data["arch"]
            lines.append(
                f"### `{s_name}` (`{arch['n_blocks']} blk, d={arch['d_model']}, "
                f"h={arch['n_heads']}, d_ffn={arch['d_ffn']}, B={arch['batch_size']}, "
                f"S={arch['seq_len']}`)"
            )
            lines.append("")
            lines.append(
                "| Variant | B/p | steps/s | ms/step | vs Eager | vs Backprop | Peak VRAM (MB) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for v_name, row in s_data["variants"].items():
                lines.append(
                    f"| `{v_name}` | {row['bytes_per_param']:.1f} | {row['steps_per_sec']:.2f} | "
                    f"{row['ms_per_step']:.2f} | {row['speedup_vs_eager']:.2f}x | "
                    f"{row['ratio_vs_backprop']:.2f}x | {row['peak_vram_mb']:.1f} |"
                )
            lines.append("")

    cp = payload.get("continual_parity", {})
    if cp:
        lines.append("## 3. 1-Seed (seed=42) 6,000-Step Continual Parity Verification")
        lines.append("")
        lines.append(f"- **Backend:** `{cp['backend']}` (`use_fused_qkv={cp['use_fused_qkv']}`)")
        lines.append(
            f"- **Final Avg BPC:** `{cp['final_avg_bpc']:.4f}` "
            f"(PPL `{cp['final_avg_ppl']:.2f}`), "
            f"**Peak Avg BPC:** `{cp['peak_avg_bpc']:.4f}`, "
            f"**Forgetting:** `{cp['forgetting_bpc']:+.4f} BPC`"
        )
        lines.append(
            f"- **Throughput:** `{cp['steps_per_sec']:.2f} steps/s` "
            f"(`{cp['train_time_s']:.1f}s` train), "
            f"**Peak VRAM:** `{cp['peak_vram_mb']:.1f} MB`, "
            f"**Resident State:** `{cp['bytes_per_param']:.1f} B/p`, "
            f"**Flexible:** `{cp['pct_flexible']:.1f}%`"
        )
        sv = cp["total_survival"]
        dr = cp["drift_audit"]
        lines.append(
            f"- **Neurogenesis Survival:** `{sv['survived']}/{sv['newborns']} ({sv['pct']:.1f}%)`"
        )
        lines.append(
            f"- **Drift Audit:** key=`{dr['max_locked_key_drift']:.6f}`, "
            f"tau=`{dr['max_locked_tau_drift']:.6f}`, "
            f"ceil_W=`{dr['max_ceiling_w_drift']:.6f}`, "
            f"ceil_W0=`{dr['max_ceiling_w0_drift']:.6f}`"
        )
        lines.append("")

    return "\n".join(lines) + "\n"


def save_stage2_results(payload: dict[str, Any], output_dir: str | Path) -> Path:
    """Save JSON results + Markdown summary to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(format_stage2_markdown_report(payload), encoding="utf-8")
    return json_path
