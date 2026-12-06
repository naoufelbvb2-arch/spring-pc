"""Direct Cross-Repo Numerical Parity Gate: read-only ``spring_pc_v2`` vs new ``spring-pc``.

Runs the original ``spring_pc_v2`` inside an isolated read-only Python subprocess with
``PYTHONPATH=<spring_pc_v2>/src`` to avoid any package-name collision, serializes its exact
float32 outputs/states to ``tmp_path``, and verifies bit-accurate / machine-precision parity
against our unified clean-slate ``spring-pc`` implementation on BOTH:
1. Phase 1/2 ``P2_Dendritic_Full_32`` (20 steps + Wave 1 neurogenesis on orthogonal shift).
2. Phase 3 ``P3_Spring_iPC_DendriticFFN`` (20 steps on D1 + D2 shift at exact 5.0 B/param).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from spring_pc.benchmarks.lm_runner import build_lm_variant_config
from spring_pc.benchmarks.vision_runner import build_vision_variant
from spring_pc.config.lm import load_lm_experiment_config
from spring_pc.config.vision import load_vision_experiment_config
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.utils.seeding import make_generator, seed_everything
from tests.conftest import CONFIGS_ROOT, OLD_REPO_ROOT

pytestmark = pytest.mark.skipif(
    not (OLD_REPO_ROOT / "src" / "spring_pc").exists(),
    reason="Read-only reference repo spring_pc_v2 not present alongside spring-pc",
)


def _run_old_repo_script(script: str, out_file: Path) -> dict[str, Any]:
    """Execute ``script`` against read-only ``spring_pc_v2`` in an isolated subprocess."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(OLD_REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(OLD_REPO_ROOT), str(out_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Reference spring_pc_v2 subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    loaded: dict[str, Any] = torch.load(out_file, weights_only=False)
    return loaded


def test_cross_repo_parity_phase2_dendritic_full_32(tmp_path: Path) -> None:
    """Phase 2 ``P2_Dendritic_Full_32`` (20 steps + Wave 1): logits, F, W, W0, keys < 1e-5."""
    gen = make_generator(2026)
    x_t1 = torch.zeros((10, 16, 784), dtype=torch.float32)
    x_t1[:, :, :392] = torch.rand((10, 16, 392), generator=gen)
    y_t1 = torch.randint(0, 10, (10, 16), generator=gen)

    x_t2 = torch.zeros((10, 16, 784), dtype=torch.float32)
    x_t2[:, :, 392:] = torch.rand((10, 16, 392), generator=gen)
    y_t2 = torch.randint(0, 10, (10, 16), generator=gen)

    probe_x = torch.rand((8, 784), generator=gen)
    in_file = tmp_path / "p2_inputs.pt"
    out_file = tmp_path / "p2_old_out.pt"
    torch.save(
        {"x_t1": x_t1, "y_t1": y_t1, "x_t2": x_t2, "y_t2": y_t2, "probe_x": probe_x}, in_file
    )

    old_script = textwrap.dedent(
        f"""
        import sys
        from dataclasses import replace
        from pathlib import Path
        import torch
        from spring_pc.core.network import SpringPCNetwork
        from spring_pc.data.seeding import make_generator, seed_everything
        from spring_pc.domain.config import load_experiment_config
        from spring_pc.plasticity.policies import AdaptiveKalmanPolicy

        old_root = Path(sys.argv[1])
        out_path = Path(sys.argv[2])
        data = torch.load({str(in_file)!r}, weights_only=False)

        cfg = load_experiment_config(old_root / "configs" / "p2_bench_10task_permuted.yaml")
        ng = replace(cfg.neurogenesis, T_cool=5, T_probe_blackout=3)
        seed_everything(42)
        net = SpringPCNetwork(
            physics=cfg.physics,
            policy=AdaptiveKalmanPolicy(cfg.plasticity),
            sparsity=cfg.sparsity,
            neurogenesis=ng,
            lambda_max=cfg.plasticity.Lambda_max,
            device="cpu",
            generator=make_generator(42, device="cpu"),
        )
        logits_init = net.predict_logits(data["probe_x"]).clone()

        energies = []
        for s in range(10):
            d = net.train_step(data["x_t1"][s], data["y_t1"][s], record_energy=True)
            energies.append(d.free_energy_final)

        with torch.no_grad():
            net.layers[0].state.Lambda_W[:32, :392].fill_(80.0)
            net.layers[0].state.W0[:32, :].copy_(net.layers[0].state.W[:32, :])

        wave_events = 0
        for s in range(10):
            d = net.train_step(data["x_t2"][s], data["y_t2"][s], record_energy=True)
            energies.append(d.free_energy_final)
            wave_events += len(d.awakening_events)

        logits_final = net.predict_logits(data["probe_x"]).clone()
        torch.save({{
            "logits_init": logits_init,
            "logits_final": logits_final,
            "energies": energies,
            "wave_events": wave_events,
            "awake_counts": net.dormant_pool.awake_counts(),
            "W0_layer0": net.layers[0].state.W0.clone(),
            "W_layer0": net.layers[0].state.W.clone(),
            "Lam_layer0": net.layers[0].state.Lambda_W.clone(),
            "keys_layer0": net.dendritic_gate._keys[0].clone(),
            "committed_layer0": net.dendritic_gate.committed_mask(0).clone(),
        }}, out_path)
        """
    )
    old = _run_old_repo_script(old_script, out_file)

    new_exp = load_vision_experiment_config(CONFIGS_ROOT / "p2_perm10_mnist.yaml")
    new_model_cfg = replace(
        new_exp.model,
        dendritic=replace(new_exp.model.dendritic, T_cool=5, T_probe_blackout=3),
    )
    seed_everything(42)
    new_net = build_vision_variant("P2_Dendritic_Full_32", new_model_cfg, seed=42, device="cpu")
    new_logits_init = new_net.predict_logits(probe_x).clone()

    new_energies: list[float] = []
    for s in range(10):
        d = new_net.train_step(x_t1[s], y_t1[s], record_energy=True)
        new_energies.append(d.free_energy_total)

    with torch.no_grad():
        w_buf, w0_buf, lam_buf = new_net.layers[0].W_param.raw_tensors()
        lam_buf[:32, :392].fill_(80.0)
        w0_buf[:32, :].copy_(w_buf[:32, :])

    new_wave_events = 0
    for s in range(10):
        d = new_net.train_step(x_t2[s], y_t2[s], record_energy=True)
        new_energies.append(d.free_energy_total)
        new_wave_events += len(d.awakening_events)

    new_logits_final = new_net.predict_logits(probe_x).clone()

    init_diff = float((new_logits_init - old["logits_init"]).abs().max().item())
    final_diff = float((new_logits_final - old["logits_final"]).abs().max().item())
    w_diff = float((new_net.layers[0].weight_f32() - old["W_layer0"]).abs().max().item())
    w0_diff = float((new_net.layers[0].W_param.anchor_f32() - old["W0_layer0"]).abs().max().item())
    bank0 = new_net.gate_banks[0]
    assert bank0 is not None
    key_diff = float((bank0.keys - old["keys_layer0"]).abs().max().item())
    max_e_diff = max(abs(a - b) for a, b in zip(new_energies, old["energies"], strict=True))

    assert old["wave_events"] >= 1, "Reference Wave 1 did not fire"
    assert new_wave_events == old["wave_events"]
    assert new_net.awake_counts() == old["awake_counts"]
    assert init_diff < 1e-5, f"Initial logits max diff = {init_diff}"
    assert max_e_diff < 1e-5, f"Free Energy max diff = {max_e_diff}"
    assert w_diff < 1e-5, f"Layer0 W max diff = {w_diff}"
    assert w0_diff < 1e-5, f"Layer0 W0 max diff = {w0_diff}"
    assert key_diff < 1e-5, f"Layer0 keys max diff = {key_diff}"
    assert final_diff < 1e-5, f"Final logits max diff = {final_diff}"


def test_cross_repo_parity_phase3_dendritic_ffn_5byte(tmp_path: Path) -> None:
    """Phase 3 ``P3_Spring_iPC_DendriticFFN`` (20 steps D1->D2, 5.0 B/p): exact parity & 0 drift."""
    gen = make_generator(3030)
    x_d1 = torch.randint(0, 48, (10, 4, 32), generator=gen)
    y_d1 = torch.randint(0, 48, (10, 4, 32), generator=gen)
    x_d2 = torch.randint(48, 97, (10, 4, 32), generator=gen)
    y_d2 = torch.randint(48, 97, (10, 4, 32), generator=gen)
    probe_x = torch.randint(0, 97, (2, 32), generator=gen)

    in_file = tmp_path / "p3_inputs.pt"
    out_file = tmp_path / "p3_old_out.pt"
    torch.save(
        {"x_d1": x_d1, "y_d1": y_d1, "x_d2": x_d2, "y_d2": y_d2, "probe_x": probe_x}, in_file
    )

    old_script = textwrap.dedent(
        f"""
        import sys
        from dataclasses import replace
        from pathlib import Path
        import torch
        from spring_pc.data.seeding import seed_everything
        from spring_pc.seq.config import load_seq_experiment_config
        from spring_pc.seq.model import SpringPCSeqLM

        old_root = Path(sys.argv[1])
        out_path = Path(sys.argv[2])
        data = torch.load({str(in_file)!r}, weights_only=False)

        exp_cfg = load_seq_experiment_config(
            old_root / "configs" / "p3_m3b_continual_4dom_3seed.yaml"
        )
        m_cfg = replace(exp_cfg.model, seq_len=32, enable_dendritic_ffn=True)
        seed_everything(42)
        model = SpringPCSeqLM(m_cfg, seed=42, device="cpu")
        logits_init = model.forward_init(data["probe_x"]).clone()
        u_ctx = model.context_signature.compute(data["probe_x"], model.embeddings.token_table_f32)

        ces = []
        f_traces = []
        for s in range(10):
            m = model.train_step(data["x_d1"][s], data["y_d1"][s], record_energy=True)
            ces.append(m.init_ce_nats)
            f_traces.append(m.energy_trace)
        for s in range(10):
            m = model.train_step(data["x_d2"][s], data["y_d2"][s], record_energy=True)
            ces.append(m.init_ce_nats)
            f_traces.append(m.energy_trace)

        logits_final = model.forward_init(data["probe_x"]).clone()
        torch.save({{
            "bytes_per_param": model.bytes_per_trainable_param,
            "param_count": model.trainable_param_count,
            "u_ctx": u_ctx.clone(),
            "logits_init": logits_init,
            "logits_final": logits_final,
            "ces": ces,
            "f_traces": f_traces,
        }}, out_path)
        """
    )
    old = _run_old_repo_script(old_script, out_file)

    new_exp = load_lm_experiment_config(CONFIGS_ROOT / "p3_m3b_continual_4dom.yaml")
    new_cfg = build_lm_variant_config("P3_Spring_iPC_DendriticFFN", new_exp.model)
    new_cfg = replace(new_cfg, arch=replace(new_cfg.arch, seq_len=32))
    seed_everything(42)
    new_model = SpringPCSeqLM(new_cfg, seed=42, device="cpu")
    new_logits_init = new_model.forward_init(probe_x).clone()
    assert new_model.context_signature is not None
    new_u_ctx = new_model.context_signature.compute(probe_x, new_model.embeddings.token_table_f32)

    new_ces: list[float] = []
    new_f_traces: list[list[float]] = []
    for s in range(10):
        m = new_model.train_step(x_d1[s], y_d1[s], record_energy=True)
        new_ces.append(m.init_ce_nats)
        new_f_traces.append(m.energy_trace)
    for s in range(10):
        m = new_model.train_step(x_d2[s], y_d2[s], record_energy=True)
        new_ces.append(m.init_ce_nats)
        new_f_traces.append(m.energy_trace)

    new_logits_final = new_model.forward_init(probe_x).clone()

    assert new_model.trainable_param_count == old["param_count"]
    assert abs(new_model.bytes_per_trainable_param - 5.0) < 1e-9
    assert abs(new_model.bytes_per_trainable_param - float(old["bytes_per_param"])) < 1e-9

    u_ctx_diff = float((new_u_ctx - old["u_ctx"]).abs().max().item())
    init_diff = float((new_logits_init - old["logits_init"]).abs().max().item())
    final_diff = float((new_logits_final - old["logits_final"]).abs().max().item())
    max_ce_diff = max(abs(a - b) for a, b in zip(new_ces, old["ces"], strict=True))
    max_f_diff = max(
        abs(fa - fb)
        for ta, tb in zip(new_f_traces, old["f_traces"], strict=True)
        for fa, fb in zip(ta, tb, strict=True)
    )

    assert u_ctx_diff < 1e-6, f"u_ctx max diff = {u_ctx_diff}"
    assert init_diff < 1e-5, f"Initial logits max diff = {init_diff}"
    assert max_ce_diff < 1e-4, f"CE max diff = {max_ce_diff}"
    assert max_f_diff < 1e-4, f"T=2 iPC Free Energy max diff = {max_f_diff}"
    assert final_diff < 1e-3, f"Post-20-step fp16-SR logits max diff = {final_diff}"

    # Verify exact 0.000000 locked key & adaptive_tau drift post-shift
    adp = next(iter(new_model.ffn_adapters.values()))
    adp.bank.committed[:8] = True
    k_lock = adp.bank.keys[:8].clone()
    t_lock = adp.bank.adaptive_tau[:8].clone()
    new_model.train_step(x_d2[0], y_d2[0])
    assert float((adp.bank.keys[:8] - k_lock).abs().max().item()) == 0.0
    assert float((adp.bank.adaptive_tau[:8] - t_lock).abs().max().item()) == 0.0
