# Spring-PC GPU Speed Acceleration & Backend Guide

Spring-PC exposes five selectable compute backends plus `"auto"` via `backend=...` in `SpringPCSeqLM.from_preset(...)`, `SpringPCVision.from_preset(...)`, or YAML configs (`model.plasticity.backend`). All backends run strictly under `torch.no_grad()` (**zero `autograd`**) and preserve exact `0.000000` locked key, $\tau_d$, and ceiling weight drift.

---

## 1. Backend Matrix

| Backend | Hardware | Key Technique | Best For |
| :--- | :--- | :--- | :--- |
| `"eager"` | CPU / CUDA | Reference PyTorch implementation | Bit-exact reproduction & unit testing (`0.000e+00` cross-repo parity). |
| `"fast_eager"` | CPU / CUDA | Zero-Sync GPU pipeline (eliminates ~160–200 per-step `.item()` stalls & CPU→GPU RNG copies) + exact `G_mat == 0` consolidation/rigidity skip + optional `use_fused_qkv` | Default on CPU/Windows hosts without Triton/Inductor. |
| `"triton"` | CUDA + Triton | Zero-spill (`BLOCK_SIZE=256, num_warps=4`), `1 KB` L1-cached `Log-uint8` LUT, persistent 64-CTA zero-atomic fused RMS + `5.0 B/param` Triton kernel (`185.5 GB/s`, `59.3 µs` on 1M params) | Fast fused Phase B without `torch.compile` JIT warmup. |
| **`"compiled"`** | **CUDA + Inductor** | **`torch.compile(mode="reduce-overhead", fullgraph=True)`** on pure-tensor `T = 2` `iPC` (`0` graph breaks) + dual static compiled Phase B graphs (`G_mat == 0` vs. `G_mat > 0`, `0` Dynamo recompilations) | **Fastest end-to-end throughput (`"auto"` default on CUDA):** `69.09 steps/s` on L4 (`4.42×`), `58.71 steps/s` on T4 (`3.90×`), `10.45 steps/s` on 8.45M T4 (`0.53×` of Backprop). |
| **`"triton_compiled"`** | **CUDA + Triton + Inductor** | Compiled `T = 2` `iPC` CUDA Graph + `torch.library.custom_op("spring_pc::triton_rms_spring_step")` compiled Phase B CUDA Graph (`0` graph breaks, zero temporary fp32 `W`/`W0`/`Lambda` HBM allocations) | **Lowest Peak GPU VRAM (`-33.1%` vs. `Backprop + AdamW`):** `59.4 MB` vs. `88.8 MB` on Scale A (`277k`), `46.79 steps/s` on T4 (`3.11×` vs. eager). |
| `"auto"` | Any | Resolves to `"compiled"` on CUDA+Inductor, `"triton"` on CUDA+Triton without Inductor, and `"fast_eager"` on CPU/Windows | Recommended default for production training. |

---

## 2. Live GPU Benchmark Summary (`allow_tf32 = False`)

### `1M`-Parameter Pure Phase B Kernel Microbenchmark (Tesla T4, `Triton 3.8.0`)
- **`Triton_5B_PlasticOnly` (`G_mat = 0`, `11 B/p` HBM):** **`0.0593 ms/step`** (`185.46 GB/s`, **`133.5×`** vs. eager, **`5.91×` faster than `PyTorch AdamW`** `0.3507 ms`).
- **`Triton_5B_FullConsolidation` (`G_mat > 0`, `19 B/p` HBM):** **`0.1206 ms/step`** (`157.57 GB/s`, **`192.4×`** vs. eager, **`2.91×` faster than `PyTorch AdamW`**).

### Dual-Scale End-to-End `T = 2` Throughput & Peak VRAM
- **Scale A (`277k`, exact M3b):**
  - NVIDIA L4: `compiled` **`69.09 steps/s`** (`4.42×` vs. eager `15.62`, `0.67×` of `Backprop+AdamW` `103.40`); `triton_compiled` **`59.4 MB`** Peak VRAM (`-33.1%` vs. Backprop `88.8 MB`).
  - Tesla T4: `compiled` **`58.71 steps/s`** (`3.90×`, `74.0 MB` VRAM `-16.7%` vs. Backprop); `triton_compiled` **`46.79 steps/s`** (`3.11×`, **`59.4 MB`** VRAM `-33.1%` vs. Backprop).
- **Scale B (`8.45M`, `4 blk, d=512, h=8, d_ffn=1024, B=16, S=128`):**
  - NVIDIA L4: `compiled` **`18.74 steps/s`** (`3.45×` vs. eager `5.44`, `485.8 MB` vs. eager `635.3 MB`).
  - Tesla T4: `compiled` **`10.45 steps/s`** (`2.63×` vs. eager `3.97`, **`0.53×`** of `Backprop+AdamW` `19.82`, `480.0 MB` VRAM); `triton_compiled` **`9.59 steps/s`** (`2.41×`, `480.0 MB` VRAM).

---

## 3. Reproducing GPU Benchmarks

Run the turnkey Colab notebook [SpringPC_v4_Speed_Benchmark_Colab.ipynb](../notebooks/SpringPC_v4_Speed_Benchmark_Colab.ipynb) or invoke the benchmark harness programmatically:

```python
from spring_pc.benchmarks import (
    configure_strict_fp32_determinism,
    run_dual_scale_throughput_benchmark,
    run_kernel_microbenchmark,
)

env = configure_strict_fp32_determinism()
km = run_kernel_microbenchmark(n_params=1_000_000, device="cuda")
ds = run_dual_scale_throughput_benchmark(device="cuda")
```
