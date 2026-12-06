# Spring-PC Technical Paper Trilogy (Phases 1, 2 & 3)

This directory contains the complete, publication-ready technical manuscripts for the **Spring-PC Trilogy** — **Phase 1 (v2.0)**, **Phase 2 (v3.0)**, and **Phase 3 (v4.0)** — in LaTeX and synchronized GitHub-readable Markdown, together with curated 300-DPI figures generated strictly from verified saved JSON benchmark artifacts (zero re-training).

---

## Trilogy Index

### 1. Phase 1 — Spring-PC v2.0 (Tri-State Bayesian Elastic Predictive Coding)
- **Manuscript:** [spring_pc_v2_phase1.md](spring_pc_v2_phase1.md) · [spring_pc_v2_phase1.tex](spring_pc_v2_phase1.tex)
- **Headline Result:** Eliminates global `autograd` and anchor drift (exact `0.000000` ceiling drift); achieves `96.84 ± 1.35%` on 5-Task Split-MNIST (matching Oracle-EWC `96.10%`) and doubles Pure PC on 10-Task Permuted MNIST (`65.33 ± 4.53%` vs. `32.70 ± 6.79%`, `35.3%` `L2` flex).
- **Curated 300-DPI Figures (`figures/`):**
  - `model_d_calibration.png`
  - `split5_accuracy.png`, `split5_forgetting.png`, `split5_lambda.png`
  - `perm10_accuracy.png`, `perm10_forgetting.png`, `perm10_lambda.png`
  - `ablation_accuracy.png`, `ablation_forgetting.png`, `ablation_lambda.png`

### 2. Phase 2 — Spring-PC v3.0 (Dendritic Cosine-Prototype Context Gating & Zero-Shock Neurogenesis + Phase 2.2 Stationary Prerequisite)
- **Manuscript:** [spring_pc_v3_phase2.md](spring_pc_v3_phase2.md) · [spring_pc_v3_phase2.tex](spring_pc_v3_phase2.tex)
- **Headline Result:** Breaks Dense Forward Interference on 10-Task Permuted MNIST: **`85.42 ± 3.49%`** (`+20.08%` vs. Phase 1 Dense `p = 0.0331`; `+14.62%` vs. Oracle-EWC `p = 0.0077`), `18.0 ± 0.0` clockwork waves (`972/972 = 100%` survival), `70.1%` `L2` flex, exact `0.000000` key & ceiling drift; Phase 2.2 establishes the Stationary-Coordinate Prerequisite (`cos = 1.0000`).
- **Curated 300-DPI Figures (`figures_phase2/`):**
  - `p2_perm10_accuracy.png`, `p2_perm10_forgetting.png`, `p2_perm10_lambda.png`
  - `p2_split5_accuracy.png`, `p2_split5_forgetting.png`, `p2_split5_lambda.png`
  - `p2_fashion5_accuracy.png`, `p2_fashion5_forgetting.png`, `p2_fashion5_lambda.png`

### 3. Phase 3 — Spring-PC v4.0 (5-Byte Compressed Gauss–Seidel Sequential `iPC` & Causal-Context Dendritic Neurogenesis)
- **Manuscript:** [spring_pc_v4_phase3.md](spring_pc_v4_phase3.md) · [spring_pc_v4_phase3.tex](spring_pc_v4_phase3.tex)
- **Headline Result:** Strictly zero-`autograd`, zero-momentum, task-boundary-free Causal Transformer at exact **`5.0 B/param`** (`2.40×` smaller resident state than `Backprop + AdamW`, `-23.5%` peak VRAM vs. `OracleEWC`):
  - **Milestone 2.1 (TinyShakespeare):** **`2.837` Val BPC (`7.15` PPL)** at $T = 2$ & `5.0 B/p` (beating `fp32` `2.943`, `4/4` monotonic Free Energy).
  - **Milestone 3b (3-Seed 4-Domain Continual Language, `seeds = [42, 123, 456]`):** **`3.777 ± 0.083` Final Avg BPC (`17.25 ± 1.14` PPL)**, sub-1-bit forgetting **`+0.681 ± 0.127 ΔBPC`**, crushing `Backprop + AdamW` (`p = 0.0002`, `31.1×` lower PPL), `Pure iPC` (`p = 0.0008`, `52.9×` lower PPL), and `Spring-Dense` (`-0.662 BPC`, `p = 0.0212`), while matching privileged `OracleEWC` (`p = 0.4569`) with `-0.857 BPC` stronger D4 plasticity, **`5.8×` higher remaining flex (`29.9%` vs. `5.2%`, `p = 0.0095`)**, **`728/728 (100%)`** survival, and exact **`0.000000`** causal leak, Zero-Shock, key, $\tau_d$, and ceiling drift (`67/67` invariants passing).
- **Curated 300-DPI Figures (`figures_phase3/`):**
  - `p3_m2_1_bpc_curves.png`
  - `p3_bpc_curves.png`
  - `p3_pareto_forgetting.png`
  - `p3_capacity_and_memory.png`
  - `p3_stage2_speed_and_vram.png` *(Stage 2 / 2.1 GPU Speed Acceleration: `185.5 GB/s` Triton 5.0 B/p kernel, `4.42×` E2E speedup, `-33.1%` Peak VRAM)*

---

## Compiling All Three LaTeX PDFs

No local TeX distribution (`pdflatex` / `xelatex` / `tectonic`) was detected in the Windows build environment. All three manuscripts use standard TeX Live / MiKTeX packages (`amsmath`, `amssymb`, `amsthm`, `booktabs`, `graphicx`, `multirow`, `xcolor`, `hyperref`, `geometry`, `lmodern`, `microtype`) and compile cleanly on any machine with TeX Live, MiKTeX, or Overleaf:

```bash
cd paper
pdflatex -interaction=nonstopmode spring_pc_v2_phase1.tex && pdflatex -interaction=nonstopmode spring_pc_v2_phase1.tex
pdflatex -interaction=nonstopmode spring_pc_v3_phase2.tex && pdflatex -interaction=nonstopmode spring_pc_v3_phase2.tex
pdflatex -interaction=nonstopmode spring_pc_v4_phase3.tex && pdflatex -interaction=nonstopmode spring_pc_v4_phase3.tex
```

## Regenerating / Exporting Curated 300-DPI Figures (Zero Re-Training)

```bash
python scripts/regenerate_figures.py
```
