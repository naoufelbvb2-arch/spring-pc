# Spring-PC v4.0 — Stage 2 GPU Speed & Parity Report

**Hardware:** `Tesla T4` | **PyTorch:** `2.14.1+cu130` | **Triton:** `3.8.0` | **TF32:** `False`

## 1. Kernel Microbenchmark (1,000,000 params)

| Kernel | State (B/p) | ms/step | Eff. GB/s | Speedup vs Eager |
|---|---:|---:|---:|---:|
| `Eager_5B_PlasticOnly` | 5.0 | 7.9183 | 1.39 | 1.00x |
| `Eager_5B_FullConsolidation` | 5.0 | 23.2005 | 0.82 | 1.00x |
| `FastEager_5B_PlasticOnly` | 5.0 | 1.8565 | 5.93 | 4.27x |
| `FastEager_5B_FullConsolidation` | 5.0 | 4.7918 | 3.97 | 4.84x |
| `Triton_5B_PlasticOnly` | 5.0 | 0.0593 | 185.46 | 133.50x |
| `Triton_5B_FullConsolidation` | 5.0 | 0.1206 | 157.57 | 192.40x |
| `PyTorch_AdamW_12B` | 12.0 | 0.3507 | 79.85 | 66.16x |

## 2. Dual-Scale End-to-End Throughput & Peak VRAM
- **Compiled `T=2` iPC Dynamo Audit:** `graph_break_count = 0`, `graph_count = 1`

### `scale_a_277k` (`2 blk, d=128, h=4, d_ffn=256, B=16, S=64`)

| Variant | B/p | steps/s | ms/step | vs Eager | vs Backprop | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `Ref_Backprop_AdamW` | 12.0 | 103.35 | 9.68 | 6.87x | 1.00x | 88.8 |
| `eager` | 5.0 | 15.05 | 66.47 | 1.00x | 0.15x | 104.6 |
| `fast_eager` | 5.0 | 15.53 | 64.39 | 1.03x | 0.15x | 108.3 |
| `triton` | 5.0 | 27.52 | 36.34 | 1.83x | 0.27x | 108.3 |
| `compiled` | 5.0 | 58.71 | 17.03 | 3.90x | 0.57x | 74.0 |
| `triton_compiled` | 5.0 | 46.79 | 21.37 | 3.11x | 0.45x | 59.4 |

### `scale_b_10m` (`4 blk, d=512, h=8, d_ffn=1024, B=16, S=128`)

| Variant | B/p | steps/s | ms/step | vs Eager | vs Backprop | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `Ref_Backprop_AdamW` | 12.0 | 19.82 | 50.44 | 4.99x | 1.00x | 474.9 |
| `eager` | 5.0 | 3.97 | 251.66 | 1.00x | 0.20x | 635.3 |
| `fast_eager` | 5.0 | 5.04 | 198.28 | 1.27x | 0.25x | 684.4 |
| `triton` | 5.0 | 7.21 | 138.65 | 1.82x | 0.36x | 684.4 |
| `compiled` | 5.0 | 10.45 | 95.65 | 2.63x | 0.53x | 480.0 |
| `triton_compiled` | 5.0 | 9.59 | 104.31 | 2.41x | 0.48x | 480.0 |

## 3. 1-Seed (seed=42) 6,000-Step Continual Parity Verification

- **Backend:** `compiled` (`use_fused_qkv=True`)
- **Final Avg BPC:** `3.8147` (PPL `18.08`), **Peak Avg BPC:** `3.2341`, **Forgetting:** `+0.7742 BPC`
- **Throughput:** `29.95 steps/s` (`200.3s` train), **Peak VRAM:** `87.8 MB`, **Resident State:** `5.0 B/p`, **Flexible:** `28.5%`
- **Neurogenesis Survival:** `264/264 (100.0%)`
- **Drift Audit:** key=`0.000000`, tau=`0.000000`, ceil_W=`0.000000`, ceil_W0=`0.000000`

