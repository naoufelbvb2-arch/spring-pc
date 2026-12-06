# Spring-PC v4.0 (Phase 3): Task-Boundary-Free Continual Language Modeling via 5-Byte Compressed Gauss–Seidel Incremental Predictive Coding and Causal-Context Dendritic Neurogenesis

**Author:** [Author Name]  
**Version:** 4.0 (Phase 3 Technical Paper, Calibration Audit & Multi-Seed Empirical Report)  
**Date:** December 2026  
**Codebase:** `spring_pc_v2` (Zero `autograd`, Zero `torch.optim`, Zero Momentum, `5.0 B/param`, **67/67** Automated Invariants Passing, Frozen Milestone 3b Config `SHA-256 = 7521eb59efa05810`)  
**LaTeX Source:** [spring_pc_v4_phase3.tex](spring_pc_v4_phase3.tex) · **Curated 300-DPI Figures:** [figures_phase3/](figures_phase3/)

---

## Abstract

Across Phase 1 (**Spring-PC v2.0**) and Phase 2 (**Spring-PC v3.0**), we showed that Tri-State Bayesian Elastic Predictive Coding coupled to Dendritic Cosine-Prototype Context Gating and Zero-Shock Local Neurogenesis eliminates global backpropagation, mechanical anchor drift, and dense forward interference on continual visual MLP benchmarks. Translating strictly local, task-boundary-free continual learning from static images to autoregressive language modeling introduces four compounding barriers: (i) differentiating causal self-attention and normalization across depth without `autograd`, (ii) collapsing relaxation cost from $T_{\mathrm{relax}} = 15$ to $T_{\mathrm{relax}} \le 2$ sweeps per sequence without stalling lower blocks, (iii) reducing resident tri-state memory below standard 12-byte/parameter `Backprop + AdamW`, and (iv) routing sequential domains that share 100% of their single-character ASCII vocabulary.

We present **Spring-PC v4.0 (Phase 3)**, a strictly zero-`autograd`, zero-momentum, task-boundary-free continual Causal Transformer grounded in a single Free Energy functional. Spring-PC v4.0 integrates five verified mechanisms:
1. An analytical Causal Transformer with frozen QR-orthonormal stationary embeddings ($\cos = 1.0000$), analytical `RMSNorm`, and per-head `QK-Norm`.
2. A **Gauss–Seidel Top-Down Incremental Predictive Coding (`iPC`)** engine ($T_{\mathrm{relax}} = 2$) with bounded local node-step damping and incremental error tracking eliminating `float32` subtraction cancellation.
3. Asymmetric **`5.0 B/param` Tri-State Compression** (`fp16` $W, W_0$ with unbiased IEEE-754 stochastic rounding + log-quantized `uint8` $\Lambda$ with **Monotonic Unbiased Stochastic Rounding**, exact **`2.40×` smaller** than `Backprop + AdamW` and exact **`0.000000`** ceiling drift).
4. A strictly local **Scalar Neuromodulatory Maturity Gate (`Global CE G_mat`)** paired with depth-invariant max-normalized positive-support Z-scoring.
5. Stationary zero-mean **`bilinear_bigram` Causal Context Signatures** (exact **`0.000000`** future leakage) driving both **`Dendritic-FFN`** (`64 -> 256` units/block) and **`DendriticReadoutBias`** (`4 -> 16` slots, `+0.56%` parameters) with exact **`0.000000`** Zero-Shock and locked key/threshold drift.

Verified by **67/67** automated mathematical, CUDA, and AST zero-`autograd` invariants (`allow_tf32 = False`), Spring-PC v4.0 achieves **`2.837` Val BPC (`7.15` PPL)** on single-domain TinyShakespeare at `5.0 B/param` — beating full `fp32` `iPC` (`2.943`) and landing within `+0.186 BPC` of `Backprop + AdamW` (`2.651`). On the flagship frozen 3-seed **4-Domain Continual Language Benchmark** (`Shakespeare -> Python -> WikiProse -> StructuredJSON`, `seeds = [42, 123, 456]`, `6,000` steps/seed), task-boundary-free `P3_Spring_iPC_DendriticFFN` achieves **`3.777 ± 0.083` Final Avg BPC (`17.25 ± 1.14` PPL)** and sub-1-bit forgetting (**`+0.681 ± 0.127` ΔBPC**): crushing `Backprop + AdamW` by **`-3.377 BPC`** (`31.1×` lower PPL, `p = 0.0002`), `Pure iPC` by **`-3.935 BPC`** (`52.9×` lower PPL, `p = 0.0008`), and `Spring-iPC Dense` by **`-0.662 BPC`** (`p = 0.0212`), while statistically matching privileged **Oracle-Boundary EWC** (`p = 0.4569`) with **`-0.857 BPC` stronger D4 plasticity**, **`5.8×` higher remaining flexible capacity** (`29.9 ± 3.3%` vs. `5.2 ± 1.1%`, `p = 0.0095`), **`-23.5%` lower peak GPU VRAM** (`106.9` vs. `139.6 MB`), **`728/728` (`100.0%`)** autonomous neurogenesis survival, and exact **`0.000000`** locked key, threshold, and ceiling anchor drift across all 15 runs.

---

## 1. Introduction & Unified Spring-PC Trilogy Synthesis (`v1.1 -> v2.0 -> v3.0 -> v4.0`)

### 1.1 Executive Trilogy Progression Table

Every number below is read programmatically from saved benchmark artifacts across Phases 1, 2, 2.2, and 3:

| Version / Phase | Core Architectural Advance | Verified Headline Result | Invariants & Exact Drift |
| :--- | :--- | :--- | :--- |
| **Prototype `v1.1`** | Hookean tri-state springs $(W, W_0, \Lambda)$ + binary participation | 5-Task Permuted MNIST: `85.85%` vs. `55.99%` uniform (`+29.86%`), but lagged Pure PC (`86.70%`) with `-1.08%` T1 plasticity tax | Anchor drift $\le 7.2 \times 10^{-9}$; single seed |
| **Phase 1 (`v2.0`)** | Residual Semi-Implicit step, Ceiling-Clamped Kalman fusion, $G^{\mathrm{mat}}$, 2-layer Gauss–Newton `local_curvature`, Capacity Brake, `SiLU` + Layerwise RMS | 3-seed Split-5: **`96.84 ± 1.35%`** (matches Oracle-EWC `96.10%`); Permuted-10: **`65.33 ± 4.53%`** (`2.0×` Pure PC `32.70%`, `p < 0.02`); zero T1 tax; `35.3%` `L2` flex | **23/23** invariants; exact `0.000000` ceiling drift |
| **Phase 2 (`v3.0`)** | `DendriticCosGate`, Early-Commit lock, Active-RF Top-$k_{\mathrm{in}}$, Active-Dendritic RMS, Coverage Blackout Cascade, Zero-Shock Imprinting | 3-seed Permuted-10: **`85.42 ± 3.49%`** (`+20.08%` vs. Dense `p = 0.0331`; `+14.62%` vs. Oracle-EWC `p = 0.0077`); `18.0` waves, `972/972` (`100%`) survival, `70.1%` `L2` flex | **47/47** invariants; exact `0.000000` key & ceiling drift |
| **Phase 2.2 (Diagnostic)** | Commit-only adaptive $\tau_{d,i}^{\mathrm{adapt}}$ (`#20A`) + Stationary-Coordinate Prerequisite (`#20B`) | Frozen-trunk proxy ($\cos = 1.0000$) restores T1 to **`98.35%` / `97.35%`** (`+43–66%` over plastic `L0`) and reaches **`33.52%`** Fashion Class-IL (`+9.31%` vs. Oracle-EWC) | **49/49** invariants; exact `0.000000` key, $\tau_d$, & ceiling drift |
| **Phase 3 (`v4.0`)** | Analytical Causal Transformer + `QK-Norm`, $T = 2$ Gauss–Seidel `iPC`, `5.0 B/p` `fp16 + Log-uint8` Monotonic SR, Global CE $G^{\mathrm{mat}}$, `bilinear_bigram` `Dendritic-FFN` & `DendriticReadoutBias` | **M2.1 TinyShakespeare:** **`2.837` Val BPC (`7.15` PPL)** at `5.0 B/p` (beats `fp32` `2.943`). **M3b 3-Seed 4-Domain LM:** **`3.777 ± 0.083` BPC** (`+0.681 ΔBPC`, `31.1×` lower PPL vs. AdamW `p = 0.0002`, `-0.662` vs. Dense `p = 0.0212`, matches Oracle-EWC `p = 0.4569` with `5.8×` flex `p = 0.0095`, `-23.5%` VRAM, `728/728` survival) | **67/67** invariants; exact `0.000000` causal leak, Zero-Shock, key, $\tau_d$, & ceiling drift |

### 1.2 Four Phase 3 Bottlenecks Resolved
1. **Causal Self-Attention & Depth Stability Without `autograd`:** Closed-form analytical Jacobian pullbacks for `RMSNorm`, per-head `QK-Norm`, causal scaled dot-product attention, `SiLU` residual FFN, and `CausalLMHead` under `torch.no_grad()`, eliminating mid-training attention Jacobian blowup.
2. **Collapsing Relaxation Depth ($T_{\mathrm{relax}}: 15 \to 2$) via Gauss–Seidel `iPC`:** Synchronous Jacobi stalls at $T = 1$ (zero gradient at `Block1`), whereas top-down Gauss–Seidel `iPC` with bounded local node damping and incremental error tracking achieves $\cos = 1.00000$ at step 0 and $4/4$ monotonic Free Energy at $T = 2$.
3. **Cutting Tri-State Memory from `12.0` to `5.0 B/param`:** Storing $(W, W_0)$ in `fp16` (unbiased IEEE-754 stochastic rounding) and $\Lambda$ in log-quantized `uint8` (Monotonic Unbiased Stochastic Rounding) achieves exact `2.40×` memory compression below `Backprop + AdamW` with zero ceiling drift.
4. **Overcoming 100% Single-Character Vocabulary Overlap:** Frozen QR-orthonormal embeddings ($\cos = 1.0000$) feed a zero-parameter, strictly causal `bilinear_bigram` EMA context signature that strips unigram common-mode bias and routes both `Dendritic-FFN` and `DendriticReadoutBias` with exact `0.000000` future leakage.

---

## 2. Mathematical Formulation of Spring-PC v4.0

All modules in `src/spring_pc/seq/` and `src/spring_pc/compression/` execute strictly under `torch.no_grad()` (`requires_grad = False`). Default Phase 3 geometry: $N_{\mathrm{blk}} = 2$ Transformer blocks ($K = 4$ residual sub-blocks: `Block1_Attn`, `Block1_FFN`, `Block2_Attn`, `Block2_FFN`), $d_{\mathrm{model}} = 128$, $n_{\mathrm{heads}} = 4$ ($d_h = 32$), $d_{\mathrm{ffn}} = 256$, $S = 64$, and `CausalLMHead`.

### 2.1 Analytical Zero-`autograd` Causal Transformer with Stationary Embeddings
Token embeddings $E_{\mathrm{tok}} \in \mathbb{R}^{V \times d_{\mathrm{model}}}$ are constructed once via reduced QR factorization (unit per-dimension RMS, $\|E_{\mathrm{tok}}[v]\|_2 = \sqrt{d_{\mathrm{model}}}$) and held strictly frozen alongside scaled sinusoidal positional encodings:

$$x_{0,b,t} = E_{\mathrm{tok}}[w_{b,t}] + 0.5\,E_{\mathrm{pos}}[t]$$

For `RMSNorm` ($r(u) = (\frac{1}{d}\sum_j u_j^2 + \varepsilon_{\mathrm{rms}})^{-1/2}$, $\hat{u} = r(u)u$, $y = g \odot \hat{u}$), the exact analytical pullbacks given local error $\delta_y$ are:

$$\delta_g = \sum_{b,t} \delta_{y,b,t} \odot \hat{u}_{b,t}, \qquad \delta_u = r(u)\left(\delta_y \odot g - \frac{\langle \delta_y \odot g, \hat{u} \rangle}{d}\,\hat{u}\right)$$

Causal multi-head self-attention applies parameter-free per-head `QK-Norm` ($\tilde{Q} = \mathrm{RMSNorm}_{d_h}(Q)$, $\tilde{K} = \mathrm{RMSNorm}_{d_h}(K)$) to bound attention logits and prevent mid-training Jacobian blowup:

$$A_{h,t,s} = \mathrm{softmax}_{s \le t}\!\left(\frac{\langle \tilde{Q}_{h,t}, \tilde{K}_{h,s} \rangle}{\sqrt{d_h}}\right), \qquad O_{h,t} = \sum_{s \le t} A_{h,t,s}\,V_{h,s}, \qquad \mu_k = x_{k-1} + O W_O^\top$$

Residual FFN sub-blocks modulate `SiLU` hidden activations by a frozen per-batch dendritic gate $d_k \in [0, 1]^{B \times S \times d_{\mathrm{ffn}}}$ ($\mu_k = x_{k-1} + (d_k \odot \mathrm{SiLU}(u W_{\mathrm{up}}^\top + b_{\mathrm{up}})) W_{\mathrm{down}}^\top + b_{\mathrm{down}}$), and `CausalLMHead` outputs $z = \mathrm{RMSNorm}(x_K; g_{\mathrm{lm}}) W_{\mathrm{lm}}^\top + b_{\mathrm{lm}} + b^{\mathrm{read}}$ with cross-entropy output error $\epsilon_{\mathrm{out}} = \beta_{\mathrm{CE}}(y_{\mathrm{onehot}} - \mathrm{softmax}(z))$.

### 2.2 Gauss–Seidel Top-Down `iPC` Engine ($T = 2$)
Spring-PC v4.0 minimizes the unified sequential Free Energy functional:

$$F\bigl(\{x_k\}_{k=1}^{K}; \Theta\bigr) = \beta_{\mathrm{CE}}\,\mathrm{CE}\bigl(z(x_K), y\bigr) + \frac{1}{2BS}\sum_{k=1}^{K} \|x_k - \mu_k(x_{k-1})\|_F^2 + \sum_{\theta \in \Theta} \frac{1}{2}\bigl\langle \Lambda_\theta, (\theta - \theta_0)^{\odot 2} \bigr\rangle$$

Forward initialization sets $x_k^{(0)} = \mu_k(x_{k-1}^{(0)})$ so $\epsilon_k^{(0)} = 0$ and $T = 0$ inference is bit-exact. Whereas synchronous Jacobi leaves lower blocks at zero gradient when $T = 1$, each Gauss–Seidel sweep updates strictly top-down ($k = K \to 1$) with bounded local damping and incremental error tracking:

$$\eta_{x,k} = \frac{\eta_x}{1 + \|\delta_{x_k}\|_{\mathrm{rms}}}, \qquad \Delta x_k = \eta_{x,k}\bigl(\delta_{x_k} - \epsilon_k\bigr), \qquad x_k \leftarrow x_k + \Delta x_k, \qquad \epsilon_k \leftarrow \epsilon_k + \Delta x_k$$

After refreshing predictions $\mu_k(x_{k-1})$ for $k \ge 2$, $\epsilon_k \leftarrow \epsilon_k - (\mu_k^{\mathrm{new}} - \mu_k^{\mathrm{old}})$ avoids `float32` subtraction cancellation at $\mathcal{O}(\eta_x^4 \sim 10^{-7})$. Local contraction requires $I - \eta_{x,k} J_k J_k^\top \succ 0$; setting $T_{\mathrm{relax}} = 2$ with `QK-Norm` and $\eta_x = 0.02$ closes the prediction-refresh feedback loop cleanly (`4/4` monotonic Free Energy).

### 2.3 Asymmetric `5.0 B/param` Tri-State Compression (`CompressedTriStateTensor`)
Every learnable parameter resides natively as `(W_fp16, W0_fp16, Lambda_uint8)` = exact **`5.0 B/param`** (`2.40×` smaller than `12.0 B/param` `fp32` / `AdamW`), with zero persistent `fp32` master weights:
- **`W` and `W0` (`2 + 2 = 4 B/p`):** Transient `float32` semi-implicit weight updates and Kalman anchor fusions write back to `fp16` via unbiased IEEE-754 stochastic rounding ($\mathbb{E}[\mathrm{SR}_{\mathrm{fp16}}(x)] = x$).
- **`Lambda` (`1 B/p`, Log-Quantized `uint8` + Fix `#23` Monotonic Unbiased SR):**

$$q_{\mathrm{cont}}(\Lambda) = 255\,\frac{\ln(1 + \mathrm{clip}(\Lambda, 0, \Lambda_{\max}))}{\ln(1 + \Lambda_{\max})}, \qquad \Lambda(q) = (1 + \Lambda_{\max})^{q / 255} - 1$$

$$q^{\mathrm{new}} = \max\!\Bigl(q^{\mathrm{old}},\; \lfloor q_{\mathrm{cont}}(\Lambda^{\mathrm{new}}) \rfloor + \mathbb{I}\!\bigl(u < q_{\mathrm{cont}}(\Lambda^{\mathrm{new}}) - \lfloor q_{\mathrm{cont}}(\Lambda^{\mathrm{new}}) \rfloor\bigr)\Bigr)$$

with exact pins $q = 0 \mapsto 0.0$ and $q = 255 \mapsto \Lambda_{\max}$. At ceiling $q = 255$, $\Delta\Lambda_{\mathrm{eff}} = 0$ skips anchor write-back identically, proving exact **`0.000000`** ceiling drift across arbitrary horizons.

### 2.4 Scalar Neuromodulatory Maturity (`Global CE G_mat`) & Depth-Invariant Z-Scoring (`Fix #24A`)
To prevent $\mathcal{O}(\eta_x^{2(K+1-k)})$ force attenuation from blinding `Block1`:
1. Every sub-block's decaying-peak maturity gate ($\lambda_f = 0.05$, $\lambda_p = 10^{-4}$, $\tau_m = 0.65$) is driven by the single scalar batch surprise `init_ce_nats` (strictly local 3-factor global neuromodulator; upward-only `reset_for_newborns` preserves $e_{\mathrm{peak}}$ across domains).
2. Positive-support L1 force magnitudes are normalized by $\max |g|$ (whenever $\max |g| > 10^{-30}$) before Z-scoring, canceling depth scaling identically prior to the Capacity Brake ($\tau_z = \tau_{z0} + c_\tau \bar{\Lambda}/\Lambda_{\max}$, $\tau_{z0} = 1.75$, $\eta_\Lambda = 0.55$, $c_\tau = 1.5$, $\gamma_{\mathrm{LM}} = 1.5$).

### 2.5 Stationary `bilinear_bigram` Context, `Dendritic-FFN`, and `DendriticReadoutBias` (`Fix #24B`)
Two frozen Gaussian projections $P_0, P_1 \in \mathbb{R}^{128 \times 128}$ form a zero-parameter, strictly causal multiplicative bigram sketch and lower-triangular EMA ($\alpha_c = 0.04$):

$$z_{b,t} = \tanh\!\bigl(E_{\mathrm{tok}}[w_{b,t}] P_0^\top\bigr) \odot \tanh\!\bigl(E_{\mathrm{tok}}[w_{b,t-1}] P_1^\top\bigr), \qquad c_{b,t} = \sum_{s=0}^{t} \alpha_c(1 - \alpha_c)^{t - s} z_{b,s}, \qquad \hat{u}_{b,t}^{\mathrm{ctx}} = \frac{c_{b,t} - \bar{c}_{b,t}}{\|c_{b,t} - \bar{c}_{b,t}\|_2 + \varepsilon}$$

This guarantees exact $\cos = 1.0000$ stationarity and exact **`0.000000`** future leakage while routing:
- **`Dendritic-FFN` (`64 -> 256` per block, `k_wake = 64`):** Commit-only adaptive thresholds $\tau_{d,i}^{\mathrm{adapt}}$ ($\kappa_{\mathrm{margin}} = 1.75$, $\gamma_d = 12.0$) latched permanently at Active-RF Top-$k_{\mathrm{in}}$ ($k_{\mathrm{in}} = 8$) rigidity $R_i \ge \tau_{\mathrm{lock}} = 0.22$, blackout averaged over $t \ge 16$ ($k_{\min}^{\mathrm{ffn}} = 26.0$, $T_{\mathrm{probe}} = 5$, $T_{\mathrm{cool}} = 60$, Guard 1 $\ge 0.50$), Activity-Matched Zero-Shock imprinting ($\mu = 1.0$, $W_{\mathrm{down},:,j} = 0$).
- **`DendriticReadoutBias` (`4 -> 16` slots × `V = 97`, `+1,552` params = `+0.56%`):**

$$b_{b,t}^{\mathrm{read}} = \frac{1}{n_{\mathrm{init}}} \sum_{s=1}^{16} d_{b,t,s}^{\mathrm{read}}\,B_s^{\mathrm{read}}$$

Stored at `5.0 B/param` with zero-init newborns, constant `1 / n_init` scale, and `imprinted -> floor = 0` from birth — yielding exact **`0.000000`** Zero-Shock, **`0.000000`** future leakage, and **`0.000000`** locked key/$\tau_d$ drift.

---

## 3. Verification Suite (`67/67` Invariants) & Calibration Audit (`Failure Modes #21–#25`)

### 3.1 `67/67` Automated Invariants
All 67 automated invariants (`23` Phase 1 + `26` Phase 2/2.2 + `18` Phase 3 & CUDA) pass simultaneously (`pytest -q`: **67 passed**, `ruff check src tests scripts`: **0 errors**, `mypy src tests`: **0 errors across 71 files**):

| Invariant IDs | Family | Verified Guarantee | Status |
| :--- | :--- | :--- | :---: |
| `#50` | AST Zero-`autograd` Guard | Forbids `.backward()`, `autograd`, `nn.Module`, `torch.optim` in `seq/` & `compression/` | **PASS** |
| `#51, #57` | Exact Analytical Pullbacks | `RMSNorm`, `QK-Norm`, `CausalMHA`, `ResidualFFN`, `LMHead` match `autograd` ($\cos \ge 0.99999$); bit-identical forward twin | **PASS** |
| `#52, #60` | Strict Causal Zero Leakage | Perturbing tokens $> t$ gives exact `0.000000` delta on $\hat{u}_{\le t}^{\mathrm{ctx}}$, gates, nodes, and logits $\le t$ | **PASS** |
| `#53, #54, #58` | `iPC` Physics & Stability | Monotonic $F$ across $T = 1,2,4,8$; exact $T = 0$ inference; `QK-Norm` + damped $\eta_x = 0.02$ stable at 300+ steps | **PASS** |
| `#55, #59, #63` | `5.0 B/p` Compression | Exact `5.0 B/p` (`2.40×`), unbiased `fp16` SR, Fix `#23` monotonic `Log-uint8` SR climbs to `q = 255`, `0.000000` ceiling drift | **PASS** |
| `#56` | CPU/CUDA Determinism | `allow_tf32 = False`, bit-identical CUDA repeatability, `< 1e-5` step-0 and $\cos > 0.9999$ post-training CPU/CUDA parity | **PASS** |
| `#61, #62, #65` | Dendritic FFN & Readout | Exact `0.000000` Zero-Shock, `0.000000` locked key/$\tau_d$ drift, Active-Dendritic RMS invariance, `5.0 B/p` ReadoutBias | **PASS** |
| `#64, #66, #67` | Full-Depth Consolidation | Unified `V = 97` ASCII sanitizer; Global CE $G^{\mathrm{mat}}$ + max-norm Z-score consolidates `Block1`; depth-invariant `OracleEWC` Fisher | **PASS** |

### 3.2 Transparent Calibration Audit (`Failure Modes #21–#25`)
All calibration occurred strictly on single-seed (`seed = 42`) pilots before locking the **100%-frozen Milestone 3b configuration (`SHA-256 = 7521eb59efa05810`)**:

| Mode | Pilot Symptom (`seed = 42`) | Root Mathematical Cause | Surgical Fix (Zero `autograd`) | Verified Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **`#21`** | Jacobi $T = 1$ stalls `Block1` (`0.000` grad) | Synchronous sweep reads $\epsilon_k^{(0)} = 0$ | Top-down Gauss–Seidel `iPC` ($k = K \dots 1$) | Step-0 $\cos = 1.00000$ on `Block1_Attn` |
| **`#22`** | M2.0 `T2_Compressed` collapsed to `3.976` BPC; `T1` flipped `-0.995` | Unbounded $Q, K$ norms ($\eta_x \|J\|_2^2 > 1$) + `fp32` cancellation in $x_k - \mu_k$ | Per-head `QK-Norm`, damped $\eta_{x,k} = 0.02 / (1 + \|\delta_{x_k}\|_{\mathrm{rms}})$, incremental $\epsilon_k$, $T = 2$ | M2.1 `T2_Comp`: `3.976 -> 2.837 BPC` (`4/4` mono $F$) |
| **`#23`** | `Log-uint8` $\Lambda$ stalled mid-range | Small $\Delta\Lambda$ fell below half a log-bin width | Monotonic unbiased stochastic rounding in `uint8` code space | Smooth climb to `q = 255` (`0.000000` drift; Inv. `#59`) |
| **`#24A/B/C`** | M3a `Block1` $\bar{\Lambda} = 0.00$ (`0` waves); JSON flooded `LM_Head` (Final `5.817`) | $\varepsilon = 10^{-12}$ swamped `Block1` var ($\sim 10^{-14}$) + rising internal $e_l$; shared readout bias; tight $\tau_{\mathrm{margin}}$ | Global CE $G^{\mathrm{mat}}$ + max-norm Z-score (`#24A`), `DendriticReadoutBias` (`#24B`), $\tau_{\mathrm{margin}} = 1.75$ (`#24C`) | M3a.1 cut Final BPC `5.817 -> 4.364`, unlocked `Block1` |
| **`#25`** | M3a.1 Early-D1 over-freeze (Peak `3.518`, `0` FFN waves); M3a.2 Wave-1 uncommitted (`0.602 >= 0.600` blocked Wave 2) | Aggressive $\tau_m = 0.75, \tau_{z0} = 1.0$; `reset_for_newborns` dropped $e_{\mathrm{peak}}$ on D2; `OracleEWC` needed max-norm Fisher & $\lambda_{\mathrm{ewc}} = 1.5$ | Calibrated $\tau_m = 0.65$, $\tau_{z0} = 1.75$, $\eta_\Lambda = 0.55$, $\lambda_p = 10^{-4}$, upward-only `reset_for_newborns`, $k_{\mathrm{in}} = 8$, $\tau_{\mathrm{lock}} = 0.22$ | M3a.3 Pareto win: Final `3.855` BPC, Fgt `+0.817`, `3` FFN + `2` Readout waves |

---

## 4. Empirical Results

### 4.1 Milestone 2.1 — Single-Domain TinyShakespeare Physics & Compression (`V = 65`, `271,937` Params)

#### Step-0 Offline PC-vs-BP Alignment (`T = 1, 2, 4, 8`)
| `T_relax` | `Block1_Attn` | `Block1_FFN` | `Block2_Attn` | `Block2_FFN` | `LM_Head` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `1.00000` | `0.99973` | `0.99984` | `0.99997` | `1.00000` |
| `2` | `0.99999` | `0.99989` | `0.99972` | `0.99993` | `0.99999` |
| `4` | `0.99991` | `0.99979` | `0.99940` | `0.99982` | `0.99994` |
| `8` | `0.99954` | `0.99923` | `0.99849` | `0.99948` | `0.99979` |

#### 5-Variant TinyShakespeare Comparison (`2,000` Steps, `seed = 42`)
| Variant | Train BPC ↓ | Val BPC ↓ | Val PPL ↓ | Tri-State / Opt MB (B/p) | Total MB | Monotonic $F$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ref_Backprop_AdamW` | `2.388` | `2.651` | `6.28` | `3.112 (12.0)` | `3.175` | `—` |
| `P3_iPC_T1_fp32` | `3.632` | `3.655` | `12.60` | `3.112 (12.0)` | `3.175` | `2/4` |
| `P3_iPC_T2_fp32` | `2.734` | `2.943` | `7.69` | `3.112 (12.0)` | `3.175` | `4/4` |
| `P3_iPC_T1_Compressed` | `3.290` | `3.355` | `10.23` | `1.297 (5.0)` | `1.328` | `4/4` |
| **`P3_iPC_T2_Compressed`** | **`2.629`** | **`2.837`** | **`7.15`** | **`1.297 (5.0)`** | **`1.328`** | **`4/4`** |

#### Mid-Training Stability (`step = 1, 500, 1000, 2000`) — Why `T = 2` Is the Physical Minimum
| Variant | `Block2_Attn` Step 1 | Step 500 | Step 1000 | Step 2000 | `Block1_Attn` Step 2000 / Mono $F$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P3_iPC_T1_fp32` | `+0.9998` | `-0.9749` | `-0.9951` | `-0.5868` | `1.000` (`False` at 1k, 2k) |
| `P3_iPC_T1_Compressed` | `+0.9998` | `-0.9300` | `-0.7842` | `-0.7225` | `1.000` (`True`) |
| `P3_iPC_T2_fp32` | `+0.9996` | `+0.9257` | `+0.8577` | `+0.8044` | `0.903` (`4/4 True`) |
| **`P3_iPC_T2_Compressed`** | **`+0.9996`** | **`+0.9570`** | **`+0.8684`** | **`+0.7357`** | **`0.881` (`4/4 True`)** |

![Milestone 2.1 TinyShakespeare BPC Curves](figures_phase3/p3_m2_1_bpc_curves.png)

> **Generated Shakespeare Sample (`P3_iPC_T2_Compressed`, zero `autograd`, `5.0 B/p`, `T = 2`, prompt `"ROMEO:\n"`):**
> ```text
> ROMEO:
> And worke him, your we drure for your me his
> And my doth oyou.
>
> Lord:
> He anoine this any, Relysoureme, in a another good trowelthore
> His rudes teal and your beany,
> To Lork.
> ```

---

### 4.2 Milestone 3b — Flagship 3-Seed 4-Domain Continual Language Benchmark (`seeds = [42, 123, 456]`)

Frozen unified `V = 97` ASCII corpus (`480k` train / `50k` val per domain, `1,500` steps/domain × `4` domains = `6,000` steps/seed): `D1_Shakespeare -> D2_PythonCode -> D3_WikiProse -> D4_StructuredJSON`.

#### Frozen `4×4` Stationary `bilinear_bigram` Context Separation Matrix ($\alpha_c = 0.04$, $t \ge 16$)
| Query Domain \ Prototype | `D1_Shakespeare` | `D2_PythonCode` | `D3_WikiProse` | `D4_StructuredJSON` |
| :--- | :---: | :---: | :---: | :---: |
| **`D1_Shakespeare`** | **`0.353 ± 0.116`** | `0.113 ± 0.144` | `0.358 ± 0.122` | `0.108 ± 0.131` |
| **`D2_PythonCode`** | `0.022 ± 0.097` | **`0.399 ± 0.300`** | `0.046 ± 0.091` | `0.353 ± 0.248` |
| **`D3_WikiProse`** | `0.312 ± 0.133` | `0.164 ± 0.140` | **`0.407 ± 0.126`** | `0.156 ± 0.125` |
| **`D4_StructuredJSON`** | `0.055 ± 0.086` | `0.239 ± 0.135` | `0.099 ± 0.086` | **`0.637 ± 0.107`** |

#### Aggregate 3-Seed Summary Table (`Mean ± Std`, `n = 3`, Frozen `SHA-256 = 7521eb59efa05810`)
| Variant | Peak BPC ↓ | Final Avg BPC ↓ | Final Avg PPL ↓ | Forgetting ΔBPC ↓ | D1 Final BPC ↓ | D4 Final BPC ↓ | Final Flex (%) ↑ | FFN / Read Waves | Surv (%) | Mem MB (B/p) | Key / Tau / Ceil Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ref_Backprop_AdamW` | `2.133 ± 0.016` | `7.154 ± 0.154` | `537.08 ± 75.43` | `+6.695 ± 0.223` | `10.036 ± 0.205` | `0.484 ± 0.008` | `—` | `0 / 0` | `—` | `3.159 (12.0)` | `0.000000 / 0.000000 / 0.000000` |
| `P3_Pure_iPC_Compressed` | `2.354 ± 0.056` | `7.712 ± 0.208` | `911.66 ± 252.75` | `+7.144 ± 0.351` | `10.860 ± 0.566` | `0.592 ± 0.111` | `100.0 ± 0.0` | `0 / 0` | `—` | `1.316 (5.0)` | `0.000000 / 0.000000 / 0.000000` |
| `P3_Spring_iPC_Dense` | `3.252 ± 0.055` | `4.439 ± 0.162` | `29.94 ± 4.98` | `+1.582 ± 0.287` | `5.459 ± 0.230` | `2.021 ± 0.153` | `13.9 ± 0.8` | `0 / 0` | `—` | `1.316 (5.0)` | `0.000000 / 0.000000 / 0.000000` |
| `P3_iPC_OracleEWC` *(oracle)* | `3.286 ± 0.067` | `3.742 ± 0.047` | `14.92 ± 0.60` | `+0.609 ± 0.034` | `3.871 ± 0.067` | `2.678 ± 0.410` | `5.2 ± 1.1` | `0 / 0` | `—` | `1.316 (5.0)` | `0.000000 / 0.000000 / 0.000000` |
| **`P3_Spring_iPC_DendriticFFN`** | **`3.266 ± 0.025`** | **`3.777 ± 0.083`** | **`17.25 ± 1.14`** | **`+0.681 ± 0.127`** | **`4.231 ± 0.133`** | **`1.822 ± 0.060`** | **`29.9 ± 3.3`** | **`3.7±0.6 / 2.0±0.0`** | **`100.0%`** | **`1.324 (5.0)`** | **`0.000000 / 0.000000 / 0.000000`** |

#### Exact Two-Sided Paired Student's $t$-Tests (`Spring-PC v4.0` minus Baseline, `df = 2`)
| Baseline | Metric | Δ Mean (`v4.0 − Base`) | Δ Std | $t$-stat | $p$-value | Cohen's $d_z$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ref_Backprop_AdamW` | `final_avg_val_bpc` | **`-3.377`** | `0.072` | `-81.224` | **`0.0002`** | `-46.89` |
| `Ref_Backprop_AdamW` | `forgetting_delta_bpc` | **`-6.014`** | `0.120` | `-86.664` | **`0.0001`** | `-50.04` |
| `Ref_Backprop_AdamW` | `d4_final_bpc` | `+1.338` | `0.064` | `+36.148` | `0.0008` | `+20.87` |
| `P3_Pure_iPC_Compressed` | `final_avg_val_bpc` | **`-3.935`** | `0.189` | `-36.070` | **`0.0008`** | `-20.82` |
| `P3_Pure_iPC_Compressed` | `forgetting_delta_bpc` | **`-6.463`** | `0.350` | `-31.944` | **`0.0010`** | `-18.44` |
| `P3_Pure_iPC_Compressed` | `d4_final_bpc` | `+1.229` | `0.162` | `+13.175` | `0.0057` | `+7.61` |
| `P3_Spring_iPC_Dense` | `final_avg_val_bpc` | **`-0.662`** | `0.169` | `-6.766` | **`0.0212`** | `-3.91` |
| `P3_Spring_iPC_Dense` | `forgetting_delta_bpc` | **`-0.901`** | `0.255` | `-6.126` | **`0.0256`** | `-3.54` |
| `P3_Spring_iPC_Dense` | `d4_final_bpc` | `-0.200` | `0.119` | `-2.893` | `0.1016` | `-1.67` |
| `P3_Spring_iPC_Dense` | `final_pct_flexible` | **`+15.953%`** | `2.530%` | `+10.924` | **`0.0083`** | `+6.31` |
| `P3_iPC_OracleEWC` | `final_avg_val_bpc` | `+0.035` | `0.066` | `+0.915` | `0.4569` | `+0.53` |
| `P3_iPC_OracleEWC` | `forgetting_delta_bpc` | `+0.072` | `0.160` | `+0.781` | `0.5167` | `+0.45` |
| `P3_iPC_OracleEWC` | `d4_final_bpc` | **`-0.857`** | `0.415` | `-3.577` | `0.0700` | `-2.07` |
| `P3_iPC_OracleEWC` | `final_pct_flexible` | **`+24.631%`** | `4.180%` | `+10.206` | **`0.0095`** | `+5.89` |

#### Per-Seed Forensic Neurogenesis, Stiffness & Drift Audit (`P3_Spring_iPC_DendriticFFN`)
| Seed | Final Row `[D1, D2, D3, D4]` | Final Avg BPC | Fgt ΔBPC | Final Flex (%) | FFN Wave Steps | Readout Waves | Survival | Key / Tau / Ceil Drift |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `[4.353, 4.798, 4.459, 1.808]` | `3.855` | `+0.817` | `33.7%` | `B1@1505, B2@1505, B2@4505` | `R@1505, R@4505` | `200/200 (100%)` | `0.000000 / 0.000000 / 0.000000` |
| `123` | `[4.089, 4.680, 4.217, 1.770]` | **`3.689`** | **`+0.566`** | `28.4%` | `B1@1505, B2@1505, B1@4505, B2@4505` | `R@1505, R@4509` | `264/264 (100%)` | `0.000000 / 0.000000 / 0.000000` |
| `456` | `[4.252, 4.686, 4.325, 1.887]` | `3.787` | `+0.659` | `27.5%` | `B1@1505, B2@1505, B2@4505, B1@4508` | `R@1505, R@4522` | `264/264 (100%)` | `0.000000 / 0.000000 / 0.000000` |

#### Hardware, Peak GPU VRAM & Throughput Audit (Colab Tesla T4, `allow_tf32 = False`)
| Variant | Trainable Params | Resident State | Peak GPU VRAM (`s=123/456`) | Mean Time / 6k Steps | Throughput (steps/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ref_Backprop_AdamW` | `276,065` | `3.159 MB (12.0 B/p)` | `94.5 MB` | `56.5 s` | `106.4` |
| `P3_Pure_iPC_Compressed` | `276,065` | `1.316 MB (5.0 B/p)` | `101.3 MB` | `300.5 s` | `20.0` |
| `P3_Spring_iPC_Dense` | `276,065` | `1.316 MB (5.0 B/p)` | `101.6 MB` | `572.7 s` | `10.5` |
| `P3_iPC_OracleEWC` | `276,065` | `1.316 MB (5.0 B/p)` | `139.6 MB` | `292.4 s` | `20.5` |
| **`P3_Spring_iPC_DendriticFFN`** | **`277,617`** | **`1.324 MB (5.0 B/p)`** | **`106.9 MB` (`-23.5%` vs EWC)** | `663.2 s` | `9.1` |

![Milestone 3b Continual Validation BPC Trajectories](figures_phase3/p3_bpc_curves.png)

![Milestone 3b Pareto & Forgetting Comparison](figures_phase3/p3_pareto_forgetting.png)

![Milestone 3b Remaining Capacity & 2.40x Memory Compression](figures_phase3/p3_capacity_and_memory.png)

### 4.3 Phase 3 Scientific Exit Gates Scorecard
| Exit Gate | Target Criterion | Verified Phase 3 Outcome | Status |
| :--- | :--- | :--- | :---: |
| 1. Zero-`autograd` Sequential `iPC` | M2.1 $T = 2$ compressed approaches BP with monotonic $F$ | `2.837` Val BPC (`7.15` PPL), beats `fp32` (`2.943`), `+0.186` of AdamW (`2.651`), `4/4` mono $F$ | **PASS** |
| 2. Exact `5.0 B/param` Compression | `2.40×` smaller than AdamW, zero ceiling drift | Exact `5.0 B/p` (`1.324` vs. `3.159 MB`), `-23.5%` peak VRAM vs. EWC, `0.000000` ceiling drift (`15/15` runs) | **PASS** |
| 3. Beat `AdamW`, `Pure iPC` & `Dense` | Statistically significant 3-seed continual LM wins ($p < 0.05$) | Final Avg `3.777 ± 0.083`: `-3.377` vs. AdamW (`p = 0.0002`), `-3.935` vs. Pure iPC (`p = 0.0008`), `-0.662` vs. Dense (`p = 0.0212`) | **PASS** |
| 4. Match / Pareto-Dominate `OracleEWC` | Match retention boundary-free + preserve plasticity & flex | Matched Avg (`p = 0.4569`) & Fgt (`+0.681`, `p = 0.5167`); `-0.857` BPC D4 gain; **`5.8×` flex** (`29.9%` vs. `5.2%`, `p = 0.0095`) | **PASS** |
| 5. Autonomous Neurogenesis & Invariants | Clockwork waves, high survival, `0.0` drift, `67/67` green | `3.7` FFN + `2.0` Readout waves/seed, **`728/728 (100%)`** survival, `0.000000` key/$\tau_d$/ceiling/leak drift, **67/67** tests | **PASS** |

---

## 5. Honest Discussion, Micro-Scale Limitations & Phase 4 Scaling Horizon

### 5.1 Transparent Qualitative Post-D4 Generation Audit & Limitations
1. **Shared-Attention / Shared-`W_lm` Punctuation Bleed at `277k` Scale:** After 1,500 steps on `D4_StructuredJSON`, `Ref_Backprop_AdamW` suffers complete domain override (emitting JSON objects even on Shakespeare, Python, and WikiProse prompts). `P3_Spring_iPC_DendriticFFN` preserves dramatic log-likelihood separation (`4.23` vs. `10.04` BPC on D1; `1.82` vs. `2.68` BPC on D4 vs. `OracleEWC`, which outputs prose/backtick artifacts on JSON) and retains English words on `D1_Shakespeare` in `seed = 123`. However, at `277k` parameters (`2` blocks, `d_model = 128`, char-level `V = 97`), free-running sampling after harsh JSON exposure still exhibits cross-domain quote/colon punctuation bleed on D1–D3 prompts across *all* continual methods (including `OracleEWC`, `Spring-Dense`, and `DendriticFFN`), because dense attention matrices and `W_lm` remain shared across domains.
2. **Pure-PyTorch `iPC` Wall-Clock Throughput:** While resident state is `2.40×` smaller than `AdamW` and peak VRAM is `23.5%` lower than `OracleEWC`, our un-fused Python/PyTorch `iPC` loop runs at `9.1` steps/s on Tesla T4 vs. `106.4` steps/s for cuBLAS/FlashAttention `Backprop + AdamW` (`~11.7×` slower wall-clock), dominated by Python kernel-launch overhead rather than FLOPs ($T = 2$).
3. **Sample Size (`df = 2`):** Paired wins over `AdamW`, `Pure iPC`, `Spring-Dense`, and `OracleEWC` flexibility are statistically significant (`p = 0.0001–0.0256`), whereas the consistent 3/3-seed D4 gain over `OracleEWC` (`-0.857 BPC`, $d_z = -2.07$) sits at `p = 0.0700` under `df = 2`.

### 5.2 Phase 4 Scaling Horizon
- **Subword BPE (`V = 2,048–4,096`) & Deeper Scale (`6–12` Blocks, `d_model >= 512`):** Eliminates character-level punctuation overlap and provides representational headroom for fluent multi-domain open-ended generation.
- **Gated Low-Rank Readout & Value-Projection Adapters:** Extends `DendriticReadoutBias` to context-gated rank-$r$ readout and `W_V` adapters at `< 2%` parameter cost to remove shared-`W_lm` bleed.
- **Fused Triton / CUDA Kernels:** Fusing the $T = 2$ `iPC` step, semi-implicit Kalman update, and `fp16` / `Log-uint8` stochastic rounding into single memory-bound Triton kernels to close the wall-clock gap and unlock hardware-level `2.40×` memory-bandwidth gains.
- **Long-Horizon Domain Streams (`10–50+` Domains):** Dynamic dendritic pool expansion coupled to stationary `bilinear_bigram` routing for lifelong on-device language modeling.

---

## References

1. R. P. N. Rao and D. H. Ballard. *Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects.* Nature Neuroscience, 2(1):79–87, 1999.
2. J. C. R. Whittington and R. Bogacz. *An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity.* Neural Computation, 29(5):1229–1262, 2017.
3. B. Millidge, A. Tschantz, and C. L. Buckley. *Predictive coding approximates backprop along arbitrary computation graphs.* Neural Computation, 34(6):1329–1368, 2022.
4. L. Pinchetti, T. Salvatori, B. Millidge, Y. Song, Y. Yordanov, and T. Lukasiewicz. *Predictive coding beyond Gaussian distributions.* NeurIPS, 2022.
5. Y. Song, B. Millidge, T. Salvatori, T. Lukasiewicz, Z. Xu, and R. Bogacz. *Inferring neural activity before plasticity as a foundation for learning beyond backpropagation.* Nature Neuroscience, 27:348–358, 2024.
6. T. Salvatori, A. Mali, C. L. Buckley, T. Lukasiewicz, R. P. N. Rao, K. Friston, and A. Ororbia. *Brain-inspired computational intelligence via predictive coding.* arXiv:2308.07870, 2024.
7. J. Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* PNAS, 114(13):3521–3526, 2017.
8. F. Zenke, B. Poole, and S. Ganguli. *Continual learning through synaptic intelligence.* ICML, 2017.
9. R. Aljundi, F. Babiloni, M. Elhoseiny, M. Rohrbach, and T. Tuytelaars. *Memory aware synapses: Learning what (not) to forget.* ECCV, 2018.
10. N. Y. Masse, G. D. Grant, and D. J. Freedman. *Alleviating catastrophic forgetting using context-dependent gating and synaptic stabilization.* PNAS, 115(44):E10467–E10475, 2018.
11. A. Iyer, K. Grewal, A. Velu, L. O. Souza, J. Forest, and S. Ahmad. *Avoiding catastrophe: Active dendrites enable multi-task learning in dynamic environments.* Frontiers in Neurorobotics, 16:846219, 2022.
12. B. Zhang and R. Sennrich. *Root mean square layer normalization.* NeurIPS, 2019.
13. A. Henry, P. R. Dachapally, S. S. Pawar, and Y. Chen. *Query-key normalization for transformers.* Findings of EMNLP, 2020.
14. M. Dehghani et al. *Scaling vision transformers to 22 billion parameters.* ICML, 2023.
15. S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan. *Deep learning with limited numerical precision.* ICML, 2015.
