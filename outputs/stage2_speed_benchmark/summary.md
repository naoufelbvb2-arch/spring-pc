# Spring-PC v4.0 — Stage 2 GPU Speed & Parity Report

**Hardware:** `NVIDIA L4` | **PyTorch:** `2.14.1+cu130` | **Triton:** `3.8.0` | **TF32:** `False`

## 1. Kernel Microbenchmark (1,000,000 params)

| Kernel | State (B/p) | ms/step | Eff. GB/s | Speedup vs Eager |
|---|---:|---:|---:|---:|
| `Eager_5B_PlasticOnly` | 5.0 | 7.5169 | 1.46 | 1.00x |
| `Eager_5B_FullConsolidation` | 5.0 | 23.3927 | 0.81 | 1.00x |
| `FastEager_5B_PlasticOnly` | 5.0 | 0.8573 | 12.83 | 8.77x |
| `FastEager_5B_FullConsolidation` | 5.0 | 2.7535 | 6.90 | 8.50x |
| `Triton_5B_PlasticOnly` | 5.0 | 1.8105 | 6.08 | 4.15x |
| `Triton_5B_FullConsolidation` | 5.0 | 4.4491 | 4.27 | 5.26x |
| `PyTorch_AdamW_12B` | 12.0 | 0.3388 | 82.65 | 69.05x |

## 2. Dual-Scale End-to-End Throughput & Peak VRAM
- **Compiled `T=2` iPC Dynamo Audit:** `graph_break_count = 0`, `graph_count = 1`

### `scale_a_277k` (`2 blk, d=128, h=4, d_ffn=256, B=16, S=64`)

| Variant | B/p | steps/s | ms/step | vs Eager | vs Backprop | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `Ref_Backprop_AdamW` | 12.0 | 103.40 | 9.67 | 6.62x | 1.00x | 88.8 |
| `eager` | 5.0 | 15.62 | 64.01 | 1.00x | 0.15x | 104.5 |
| `fast_eager` | 5.0 | 15.09 | 66.26 | 0.97x | 0.15x | 108.3 |
| `triton` | 5.0 | 17.91 | 55.83 | 1.15x | 0.17x | 108.3 |
| `compiled` | 5.0 | 69.09 | 14.47 | 4.42x | 0.67x | 105.2 |
| `triton_compiled` | 5.0 | 32.75 | 30.54 | 2.10x | 0.32x | 59.4 |

### `scale_b_10m` (`4 blk, d=512, h=8, d_ffn=1024, B=16, S=128`)

| Variant | B/p | steps/s | ms/step | vs Eager | vs Backprop | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `Ref_Backprop_AdamW` | 12.0 | 44.86 | 22.29 | 8.25x | 1.00x | 474.9 |
| `eager` | 5.0 | 5.44 | 183.91 | 1.00x | 0.12x | 635.3 |
| `fast_eager` | 5.0 | 7.80 | 128.19 | 1.43x | 0.17x | 684.4 |
| `triton` | 5.0 | 10.53 | 94.99 | 1.94x | 0.23x | 684.4 |
| `compiled` | 5.0 | 18.74 | 53.37 | 3.45x | 0.42x | 485.8 |
| `triton_compiled` | 5.0 | 12.60 | 79.36 | 2.32x | 0.28x | 480.0 |

## 3. 1-Seed (seed=42) 6,000-Step Continual Parity Verification

- **Backend:** `compiled` (`use_fused_qkv=True`)
- **Final Avg BPC:** `3.8147` (PPL `18.08`), **Peak Avg BPC:** `3.2341`, **Forgetting:** `+0.7742 BPC`
- **Throughput:** `29.95 steps/s` (`200.3s` train), **Peak VRAM:** `87.8 MB`, **Resident State:** `5.0 B/p`, **Flexible:** `28.5%`
- **Neurogenesis Survival:** `264/264 (100.0%)`
- **Drift Audit:** key=`0.000000`, tau=`0.000000`, ceil_W=`0.000000`, ceil_W0=`0.000000`

