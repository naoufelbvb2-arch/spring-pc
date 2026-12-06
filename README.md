# Spring-PC (`v2.0` → `v3.0` → `v4.0`)

**Zero-Autograd, Task-Boundary-Free Continual Vision & `5.0 B/param` Causal Language Modeling via Tri-State Bayesian Elastic Predictive Coding, Dendritic Neurogenesis, and Fused Triton / `torch.compile` GPU Acceleration**

[![Tests](https://img.shields.io/badge/Invariants-83%2F83%20(81%2F81%20Live%20CUDA%2FTriton)-brightgreen)]()
[![Zero Autograd](https://img.shields.io/badge/Autograd-0%25%20(AST%20Verified)-blue)]()
[![Memory](https://img.shields.io/badge/Resident%20State-5.0%20B%2Fparam%20(2.40%C3%97%20vs%20AdamW)-success)]()
[![Triton Kernel](https://img.shields.io/badge/Triton%205B%20Kernel-185.5%20GB%2Fs%20(5.91%C3%97%20vs%20AdamW)-blueviolet)]()
[![Typing](https://img.shields.io/badge/mypy-strict%200%20errors-informational)]()
[![Lint](https://img.shields.io/badge/ruff-0%20errors-informational)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 30-Second Plain-English Overview

Standard neural networks rely on **Global Backpropagation** (non-local activation graphs + `12.0 B/param` `AdamW` optimizer state) and **single scalar weights** that catastrophically overwrite prior knowledge whenever data distributions shift. **Spring-PC** resolves both bottlenecks inside a single strictly local Free Energy functional running 100% under `torch.no_grad()` (**zero `autograd`, zero `torch.optim`, zero momentum, zero task-boundary labels**):

1. **Phase 1 — Tri-State Bayesian Elastic Springs (`v2.0`):** Every synapse is a physical-Bayesian triad `(W, W0, Lambda)` — a fast weight `W`, a long-term anchor `W0`, and a ceiling-clamped precision/stiffness `Lambda` governed by semi-implicit updates, online Kalman fusion, and a decaying-peak Maturity Gate (`G_mat`), yielding **exact `0.000000` ceiling anchor drift**.
2. **Phase 2 — Dendritic Cosine Context Gating & Zero-Shock Neurogenesis (`v3.0`):** Decouples *context routing* from *somatic credit assignment*. When a novel domain arrives, committed dendritic gates close (`d → 0`), triggering a local blackout cascade that awakens pre-allocated dormant neurons via **Activity-Matched Zero-Shock Imprinting** (exact `0.000000` output shock and locked key drift).
3. **Phase 3 — `5.0 B/param` Compressed Gauss–Seidel Sequential `iPC` (`v4.0`):** Scales Spring-PC to an analytical zero-`autograd` **Causal Transformer** with frozen QR-orthonormal stationary embeddings (`cos = 1.0000`), per-head `QK-Norm`, **`T = 2` top-down Gauss–Seidel `iPC`**, native **`5.0 B/param`** resident storage (`fp16` `W`/`W0` + `Log-uint8` `Lambda` with IEEE-754 Unbiased & Monotonic Stochastic Rounding — **`2.40×` smaller than `Backprop + AdamW`**), Global-CE neuromodulatory maturity, and stationary causal **`bilinear_bigram`** routing for **`Dendritic-FFN`** + **`DendriticReadoutBias`**.
4. **GPU Speed Acceleration (`compiled` & Fused `Triton` `5.0 B/param`):** A clean `SpringBackend` stack (`eager`, `fast_eager`, `triton`, `compiled`, `triton_compiled`, `auto`) eliminates GPU→CPU sync stalls, captures the entire `T = 2` Gauss–Seidel `iPC` + Phase B step with **0 Dynamo graph breaks**, delivers **`185.5 GB/s` (`59.3 µs`, `5.91×` faster than `PyTorch AdamW`)** on `1M`-param `5.0 B/p` Triton kernels, achieves **`4.42×` faster** end-to-end throughput (**`69.09 steps/s` on L4 / `58.71 steps/s` on T4** — reaching `57–67%` of native `Backprop + AdamW`), and cuts Peak GPU VRAM by up to **`-33.1%`** below `Backprop + AdamW` (`59.4 MB` vs. `88.8 MB`).

```mermaid
flowchart LR
    X["Stationary Input / Frozen QR Embeddings"] --> IPC["Analytical Local iPC Relaxation (T=2, Zero Autograd)"]
    X --> CTX["Causal Bilinear-Bigram Context Signature"]
    CTX --> DEND["DendriticGateBank + Blackout Neurogenesis"]
    DEND -->|Context Gate d| IPC
    IPC -->|Local Forces g_W| RMS["Active-Dendritic LayerwiseRMS"]
    RMS --> BACKEND["SpringBackend: compiled (auto) | triton_compiled | triton | fast_eager | eager"]
    BACKEND --> TRI["TriStateParam (12.0 B/p fp32 or 5.0 B/p fp16+Log-u8)"]
    TRI -->|Active-RF Rigidity| DEND
```

---

## Quick Start

```bash
pip install -e ".[dev]"
```

```python
import torch
from spring_pc import SpringPCSeqLM, SpringPCVision, seed_everything

seed_everything(42)

# 1. Continual Vision MLP (Phase 2 v3.0 — also supports compress_tri_state=True at 5.0 B/p!)
vis = SpringPCVision.from_preset("v3_dendritic", backend="auto", seed=42)
vis_diag = vis.train_step(torch.rand(16, 784), torch.randint(0, 10, (16,)))

# 2. Continual 5.0 B/param Causal Transformer (Phase 3 v4.0 — zero autograd!)
#    backend="auto" selects "compiled" on CUDA and "fast_eager" on CPU.
#    Use backend="triton_compiled" for minimal Peak GPU VRAM (-33.1% vs Backprop+AdamW).
lm = SpringPCSeqLM.from_preset(
    "v4_continual",
    vocab_size=97,
    seq_len=64,
    backend="auto",
    use_fused_qkv=True,
    seed=42,
)
assert abs(lm.bytes_per_trainable_param - 5.0) < 1e-6
tok_x = torch.randint(0, 97, (4, 64))
tok_y = torch.randint(0, 97, (4, 64))
lm_diag = lm.train_step(tok_x, tok_y)
print(f"BPC={lm_diag.init_bpc:.3f} | state={lm.bytes_per_trainable_param:.1f} B/param")
```

Run the ready-made scripts under [`examples/`](examples/):

```bash
python examples/quickstart_vision.py
python examples/quickstart_continual_lm.py
python examples/benchmark_backends.py
```

---

## GPU Speed Acceleration Benchmarks (Stage 2 / 2.1 — Live NVIDIA L4 & Tesla T4)

All GPU timings enforce **`allow_tf32 = False`** (`strict fp32` compute), **`0` Dynamo graph breaks** on both `T = 2` `iPC` and `triton_compiled` Phase B, and **`81/81` live CUDA/Triton tests passing (0 skipped)**.

### 1. `1M`-Parameter Phase B Optimizer Microbenchmark (Tesla T4, `Triton 3.8.0`, `PyTorch 2.14.1+cu130`)
| Kernel | Resident State | HBM Traffic | Latency (ms/step) ↓ | Effective Bandwidth ↑ | vs. Eager | vs. `PyTorch AdamW` |
|---|---:|---:|---:|---:|---:|---:|
| `Eager_5B_PlasticOnly` (`G_mat = 0`) | 5.0 B/p | 11 B/p | 7.9183 | 1.39 GB/s | 1.00× | 0.04× |
| `Eager_5B_FullConsolidation` (`G_mat > 0`) | 5.0 B/p | 19 B/p | 23.2005 | 0.82 GB/s | 1.00× | 0.02× |
| `FastEager_5B_PlasticOnly` | 5.0 B/p | 11 B/p | 1.8565 | 5.93 GB/s | 4.27× | 0.19× |
| `FastEager_5B_FullConsolidation` | 5.0 B/p | 19 B/p | 4.7918 | 3.97 GB/s | 4.84× | 0.07× |
| `PyTorch_AdamW_12B` | 12.0 B/p | 28 B/p | 0.3507 | 79.85 GB/s | 66.16× | 1.00× |
| **`Triton_5B_FullConsolidation`** | **5.0 B/p** | **19 B/p** | **`0.1206`** | **`157.57 GB/s`** | **`192.40×`** | **`2.91× faster`** |
| **`Triton_5B_PlasticOnly`** | **5.0 B/p** | **11 B/p** | **`0.0593`** | **`185.46 GB/s`** | **`133.50×`** | **`5.91× faster`** |

### 2. Dual-Scale End-to-End Throughput & Peak GPU VRAM (`T = 2` `Spring-PC v4.0` vs. `Backprop + AdamW`)
| Scale & Hardware | `Ref_Backprop_AdamW` (`12 B/p`) | `eager` (`5 B/p`) | `triton` (`5 B/p`) | **`triton_compiled`** (`5 B/p`) | **`compiled` (`auto`, `5 B/p`)** |
|---|---:|---:|---:|---:|---:|
| **Scale A (`277k`, M3b) — NVIDIA L4** | 103.40 steps/s (`88.8 MB`) | 15.62 (`104.5 MB`) | 17.91 (`108.3 MB`) | 32.75 (**`59.4 MB`, `-33.1%`**) | **`69.09 steps/s` (`4.42×`, `0.67×` BP)** |
| **Scale A (`277k`, M3b) — Tesla T4** | 103.35 steps/s (`88.8 MB`) | 15.05 (`104.6 MB`) | 27.52 (`108.3 MB`) | 46.79 (**`59.4 MB`, `-33.1%`**) | **`58.71 steps/s` (`3.90×`, `74.0 MB`, `-16.7%`)** |
| **Scale B (`8.45M`, 4 blk d=512) — L4** | 44.86 steps/s (`474.9 MB`) | 5.44 (`635.3 MB`) | 10.53 (`684.4 MB`) | 12.60 (`480.0 MB`) | **`18.74 steps/s` (`3.45×`, `485.8 MB`)** |
| **Scale B (`8.45M`, 4 blk d=512) — T4** | 19.82 steps/s (`474.9 MB`) | 3.97 (`635.3 MB`) | 7.21 (`684.4 MB`) | 9.59 (`480.0 MB`) | **`10.45 steps/s` (`2.63×`, `0.53×` BP, `480.0 MB`)** |

- **6,000-Step 4-Domain Continual Parity (`seed = 42`, `compiled`, NVIDIA L4):** **`3.8147` Final Avg BPC** (`18.08` PPL, beating M3b eager `3.8546`), **`+0.7742` ΔBPC forgetting** (sub-1-bit), **`264/264 (100.0%)`** survival, exact **`0.000000`** locked key / $\tau_d$ / ceiling W & W0 drift, **`87.8 MB`** Peak VRAM (`< Backprop 88.8 MB`), in **`200.3s` (`29.95 steps/s` — `3.29×` faster** than M3b's `659.4s`)!

![Spring-PC v4.0 Stage 2 / 2.1 GPU Acceleration — 185.5 GB/s Triton Kernel, Dual-Scale Speedup & Peak VRAM](paper/figures_phase3/p3_stage2_speed_and_vram.png)

---

## Unified Phase 1–3 Scientific Benchmarks (3 Seeds: `[42, 123, 456]`, `Mean ± Std`)

### Phase 3 Flagship (`v4.0`) — 4-Domain Continual Language Modeling (`V = 97`, `6,000` steps/seed)
Sequential frozen ASCII stream (`D1_Shakespeare → D2_PythonCode → D3_WikiProse → D4_StructuredJSON`, `1,500` steps/domain):

| Variant | Boundary Free? | Peak BPC ↓ | Final Avg BPC ↓ | Final Avg PPL ↓ | Forgetting ΔBPC ↓ | D4 JSON BPC ↓ | Final Flex (%) ↑ | Waves (FFN/R) | Resident State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ref_Backprop_AdamW` | Yes | `2.133 ± 0.016` | `7.154 ± 0.154` | `537.08 ± 75.43` | `+6.695 ± 0.223` | `0.484 ± 0.008` | `—` | `0 / 0` | `12.0 B/p` |
| `P3_Pure_iPC_Compressed` | Yes | `2.354 ± 0.056` | `7.712 ± 0.208` | `911.66 ± 252.75` | `+7.144 ± 0.351` | `0.592 ± 0.111` | `100.0 ± 0.0` | `0 / 0` | `5.0 B/p` |
| `P3_Spring_iPC_Dense` | Yes | `3.252 ± 0.055` | `4.439 ± 0.162` | `29.94 ± 4.98` | `+1.582 ± 0.287` | `2.021 ± 0.153` | `13.9 ± 0.8` | `0 / 0` | `5.0 B/p` |
| `P3_iPC_OracleEWC` | **No (Oracle)** | `3.286 ± 0.067` | `3.742 ± 0.047` | `14.92 ± 0.60` | `+0.609 ± 0.034` | `2.678 ± 0.410` | `5.2 ± 1.1` | `0 / 0` | `5.0 B/p` |
| **`P3_Spring_iPC_DendriticFFN`** | **Yes** | **`3.266 ± 0.025`** | **`3.777 ± 0.083`** | **`17.25 ± 1.14`** | **`+0.681 ± 0.127`** | **`1.822 ± 0.060`** | **`29.9 ± 3.3`** | **`3.7 / 2.0`** | **`5.0 B/p`** |

- Two-sided paired Student's $t$-tests (`df = 2`): **`-3.377 BPC`** vs. `Backprop + AdamW` (`31.1×` lower PPL, `p = 0.0002`), **`-3.935 BPC`** vs. `Pure iPC` (`52.9×` lower PPL, `p = 0.0008`), **`-0.662 BPC`** vs. `Spring-Dense` (`p = 0.0212`), and statistically indistinguishable from privileged `OracleEWC` (`p = 0.4569`) with **`-0.857 BPC`** stronger D4 plasticity, **`5.8×` higher remaining flexibility** (`29.9%` vs. `5.2%`, `p = 0.0095`), **`728/728 (100%)`** newborn survival, and exact **`0.000000`** locked key / $\tau_d$ / ceiling drift.

![Phase 3 Milestone 3b — Continual Validation BPC Trajectories (3 Seeds)](paper/figures_phase3/p3_bpc_curves.png)

### Phase 1 (`v2.0`) & Phase 2 (`v3.0`) — Continual Vision Benchmarks (`235,146` Params, 3 Seeds)
| Benchmark | `Pure PC` | `Phase 1 Dense` | `Oracle-EWC` | `P2_TopK_Fix12` | **`Spring-PC v3.0 (Dendritic)`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10-Task Permuted MNIST** | `32.70 ± 6.79%` | `65.33 ± 4.53%` | `70.79 ± 1.39%` | `26.46 ± 1.73%` | **`85.42 ± 3.49%`** (`p = 0.0077` vs EWC, `972/972` survival) |
| **5-Task Split-MNIST (Task-IL)** | `65.65 ± 1.54%` | **`96.84 ± 1.35%`** | `96.10 ± 2.27%` | **`95.99 ± 1.21%`** | `86.46 ± 9.29%` *(Phase 2.2 stationary trunk restores T1 `98.35%`)* |
| **5-Task Split-FashionMNIST** | `82.49 ± 5.23%` | **`94.51 ± 4.54%`** | `92.74 ± 7.32%` | **`93.45 ± 3.88%`** | `89.30 ± 8.57%` *(Phase 2.2 stationary trunk restores T1 `97.35%`)* |

![Phase 2 Milestone 4 — 10-Task Permuted MNIST 8-Model Accuracy & Retention](paper/figures_phase2/p2_perm10_accuracy.png)

---

## Technical Paper Trilogy, Docs & Colab Notebooks

| Resource | Path |
| :--- | :--- |
| **Phase 3 (`v4.0`) Manuscript** | [paper/spring_pc_v4_phase3.md](paper/spring_pc_v4_phase3.md) · [paper/spring_pc_v4_phase3.tex](paper/spring_pc_v4_phase3.tex) |
| **Phase 2 (`v3.0`) Manuscript** | [paper/spring_pc_v3_phase2.md](paper/spring_pc_v3_phase2.md) · [paper/spring_pc_v3_phase2.tex](paper/spring_pc_v3_phase2.tex) |
| **Phase 1 (`v2.0`) Manuscript** | [paper/spring_pc_v2_phase1.md](paper/spring_pc_v2_phase1.md) · [paper/spring_pc_v2_phase1.tex](paper/spring_pc_v2_phase1.tex) |
| **Trilogy Index & LaTeX Build** | [paper/README.md](paper/README.md) |
| **Architecture & Phase 4 Seams** | [docs/architecture.md](docs/architecture.md) |
| **GPU Acceleration Backends Guide** | [docs/backends.md](docs/backends.md) |
| **Turnkey Colab L4/T4 Speed Notebook** | [notebooks/SpringPC_v4_Speed_Benchmark_Colab.ipynb](notebooks/SpringPC_v4_Speed_Benchmark_Colab.ipynb) |

---

## Unified CLI & Repository Structure

```bash
spring-pc vision  --config configs/p2_perm10_mnist.yaml
spring-pc lm      --config configs/p3_m3b_continual_4dom.yaml
spring-pc figures --input outputs/p3_m3b_continual_4dom/results.json --output figures/
spring-pc audit   --config configs/p3_m3b_continual_4dom.yaml
```

```text
spring-pc/
├── .github/workflows/ci.yml   # Automated ruff, strict mypy, pytest & example smoke CI
├── configs/                   # Canonical YAML presets (Phase 1, Phase 2, Phase 3 M2.1 & M3b)
├── data/text/                 # Frozen TinyShakespeare & V=97 4-domain continual ASCII corpus
├── docs/                      # Architecture & GPU backend acceleration guides
├── examples/                  # Runnable quickstarts (vision, continual LM, backend benchmarks)
├── notebooks/                 # Turnkey Colab GPU (L4/T4) speed & parity benchmark notebook
├── outputs/                   # Archived live NVIDIA L4 & Tesla T4 Stage 2 / 2.1 benchmark JSONs
├── paper/                     # Complete Trilogy manuscripts (.tex & .md) + 300-DPI figures
├── src/spring_pc/
│   ├── backends/              # SpringBackend protocol: eager, fast_eager, compiled, triton, triton_compiled
│   ├── synapse/               # Unified TriStateParam (12.0 B/p fp32 & 5.0 B/p fp16+Log-u8) + LayerwiseRMS
│   ├── plasticity/            # DecayingPeakMaturityGate, NoiseFloorZScoreBrake, AdaptiveKalman, OracleEWC
│   ├── dendritic/             # DendriticGateBank, BlackoutNeurogenesisController, ImprintStrategy, Context
│   ├── config/                # Composable nested dataclasses & canonical presets
│   ├── vision/                # SpringPCLayer, RelaxationEngine, SpringPCVision
│   ├── lm/                    # Tokenizer, FrozenQREmbeddings, QK-Norm Attn, FFN, T=2 iPC, Compiled Graphs
│   ├── ablations/             # Quarantined historical ablations (HSpAct, SymSpAct, Hookean/Fisher/V1)
│   ├── data/                  # Deterministic seeding (allow_tf32=False), Vision & Continual Text loaders
│   ├── diagnostics/           # Strictly isolated offline autograd/AdamW oracles (never imported by core)
│   ├── benchmarks/            # Paired t-tests, resumable checkpoints, reporting, Vision, LM & Speed runners
│   └── cli.py                 # Single unified entrypoint: spring-pc vision | lm | figures | audit
└── tests/                     # 83 automated invariants (AST zero-autograd, math, compression, Triton & CUDA)
```

## Verification & Quality Gates

```bash
ruff check src tests examples
mypy src tests
pytest -q
```

## Citation & License

Released under the [MIT License](LICENSE). If you build on Spring-PC (`v2.0`–`v4.0`), please cite this repository via [CITATION.cff](CITATION.cff).
