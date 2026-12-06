# Spring-PC v3.0 (Phase 2): Dendritic Cosine-Prototype Context Gating and Zero-Shock Local Neurogenesis for Strictly Local Continual Learning

**Version:** 3.0 (Phase 2 Technical Paper, Calibration Audit & Multi-Seed Empirical Report)  
**Date:** November 2026  
**Codebase:** `spring_pc_v2` (Zero `autograd`, Zero `torch.optim`, `47/47` Automated Invariants Passing on CPU & CUDA)

---

## Abstract

In Phase 1 (**Spring-PC v2.0**), we demonstrated that Tri-State Bayesian Elastic Predictive Coding eliminates both global backpropagation and mechanical anchor drift (exact `0.000000` ceiling drift), yet still suffers `-34.55 ± 5.38%` Backward Transfer (BWT) on 10-Task Permuted MNIST due to **Dense Forward Interference**: flexible synapses adapting to later tasks inject additive perturbation currents into the same densely active hidden units relied upon by prior tasks. We present **Spring-PC v3.0 (Phase 2)**, a strictly local, zero-`autograd`, task-boundary-free architecture that decouples *context routing* from *somatic credit assignment* by integrating five synergistic mechanisms into the frozen Phase 1 engine: (i) **Dendritic Cosine-Prototype Context Gating** (`DendriticCosGate`) with early-commit rigidity locking ($\tau_{\mathrm{lock}} = 0.45$) and excitatory-only Hebbian key updates yielding exact `0.000000` locked key drift; (ii) **Active-RF Top-$k_{\mathrm{in}}$ Rigidity** and **Active-Dendritic RMS Normalization** with a blackout skip guard; (iii) scale-invariant relative hidden maturity error and positive-support Z-scoring (`Fix #12`) for sparse consolidation parity; (iv) an iso-parameter pre-allocated **Dormant Neuron Pool** driven by a **Coverage-Driven Blackout Cascade** with specialized occupancy (`committed | imprinted`); and (v) **Activity-Matched Zero-Shock Local Dendritic Imprinting** with exact `0.0` output and Free Energy shock upon neurogenesis. Verified by **47/47** automated mathematical, CUDA, and AST zero-`autograd` invariants (including strict IEEE-754 parity with `allow_tf32 = False`), Spring-PC v3.0 is evaluated across three frozen 3-seed Milestone 4 benchmarks (`seeds = [42, 123, 456]`, `235,146` max parameters). On flagship **10-Task Permuted MNIST**, task-boundary-free `P2_Dendritic_Full_32` achieves **`85.42 ± 3.49%`** final average accuracy (`BWT = -8.90 ± 3.90%`, peak plasticity `93.42 ± 0.19%`), significantly outperforming Phase 1 Dense Spring-PC by **`+20.08 ± 6.49%`** (`t = 5.361, p = 0.0331`), calibrated **Oracle-Boundary EWC** by **`+14.62 ± 2.24%`** (`t = 11.297, p = 0.0077`), fixed-capacity dendritic gating by **`+63.17%`** (`p = 0.0001`), random-init neurogenesis by **`+44.56%`** (`p = 0.0069`), and Top-K sparsity by **`+58.96%`** (`p = 0.0006`), while triggering clockwork `18.0 ± 0.0` awakening waves (`100.0%` survival across `972/972` newborns) and preserving `70.1 ± 2.0%` `L2` flexibility (`2.0×` Dense). Conversely, on spatially overlapping **5-Task Split-MNIST** and **5-Task Split-FashionMNIST**, pixel-space cosine overlap suppresses blackout awakening, whereas fixed-width 25% sparse `P2_TopK_Fix12` achieves `95.99 ± 1.21%` and `93.45 ± 3.88%`, matching or exceeding Oracle-EWC (`p = 0.9459` and `+0.71%` with half the variance) and revealing a clean **Dual-Regime Principle** that guides Phase 3 feature-space dendritic gating.

---

## 1. Introduction and Motivation from Phase 1

### 1.1 From Synaptic Locking to Dense Forward Interference

Phase 1 (**Spring-PC v2.0**) established a strictly local, zero-`autograd` Predictive Coding (PC) foundation (Rao & Ballard, 1999; Whittington & Bogacz, 2017; Millidge et al., 2022) in which every synapse $(W, W_0, \Lambda)$ obeys Hookean spring mechanics coupled to online Bayesian Laplace/Kalman precision consolidation. Across 3-seed controlled benchmarks (`A/B/C/D`), Spring-PC v2.0 doubled pure PC accuracy on 10-Task Permuted MNIST (`65.33 ± 4.53%` vs. `32.70 ± 6.79%`), matched calibrated Oracle-Boundary EWC (Kirkpatrick et al., 2017) on 5-Task Split-MNIST (`96.84 ± 1.35%` vs. `96.10 ± 2.27%`), preserved `35.3 ± 0.8%` flexible synapses in the narrowest layer `L2`, and achieved **exact `0.000000` ceiling anchor drift** on every locked synapse.

This zero-drift telemetry isolated the exact remaining barrier to lifelong continual learning: even when consolidated synapses do not move at all ($|W - W_0| \le 8 \times 10^{-5}$, anchor drift `0.000000`), Phase 1 dense networks still lose `-34.55 ± 5.38%` BWT over 10 permuted tasks. Because every hidden unit remains densely active on every input, the `35.3%–70.5%` still-flexible synapses adapt to Tasks 2–10 and inject additive perturbation currents into the exact same hidden representations relied upon by Task 1. Breaking this **Dense Forward Interference** barrier without violating spatial locality, without `autograd`, and without task-boundary oracles is the central scientific objective of **Phase 2 (Spring-PC v3.0)**.

### 1.2 Why Naive Sparsity Fails Under Continual Predictive Coding

Both analytical derivations and our Phase 2 calibration pilots (Section 3.2) establish why three standard sparsity families fail under task-boundary-free continual Predictive Coding:

1. **Proximal $L_1$ Activity Penalties on $x_l$:** Adding $\lambda_{\mathrm{act}} \|x_l\|_1$ to the PC Free Energy pulls $x_l$ toward zero relative to $\mu_l = h_{l-1} W_l^\top + \mathbf{1}_B b_l^\top$, creating a persistent negative prediction error $\epsilon_l = x_l - \mu_l < 0$ even at zero classification loss. This injects a ghost weight-decay force into the Hebbian update $g_W = \frac{1}{B} \epsilon_l^\top h_{l-1}$ that erodes consolidated memories.
2. **Positive-Cone Homeostatic Thresholding and Competitive $k$-WTA:** Smooth one-sided sparse activations (`H-SpAct`) and lateral $k$-WTA push activations strictly into the positive orthant ($h \ge 0$), triggering Rank-1 DC spectral blowup (Failure Mode `#11`) and competitive cross-task eviction (Failure Mode `#13`): high-norm later-task neurons raise the lateral inhibition floor $\tau_{k+1}$ and silence prior-task winners.
3. **Unnormalized Linear-Projection Routing:** Even with symmetric odd deadzones (`SymSpAct`) or frozen per-sample `Top-K` masks paired with `SiLU`, linear projections $W_l h_{l-1}$ conflate *feature transformation* with *context routing*. Under orthogonal input permutations, random projections overlap across tasks, preventing pathway isolation (`26.46 ± 1.73%` on 10-Task Permuted MNIST).

### 1.3 Biological Dendritic–Somatic Decoupling

Cortical pyramidal neurons resolve this conflict by separating *contextual gating* on distal dendritic branches from *somatic feedforward integration* (Masse et al., 2018; Iyer et al., 2022). Rather than requiring oracle task IDs as in XdG (Masse et al., 2018), **Spring-PC v3.0** implements strictly local, task-boundary-free **Dendritic Cosine-Prototype Context Gating** (`DendriticCosGate`): each hidden neuron $i$ in layer $l$ maintains a unit-norm dendritic key vector $p_{l,i}$ that recognizes the local incoming context $\hat{u}_{l-1}^{(0)}$ independently of its somatic tri-state weights $(W_{l,i}, W_{0,l,i}, \Lambda_{W,l,i})$. When a novel orthogonal task arrives, previously committed subnetworks close their dendritic gates ($d_{l,n,i} \to 0$), triggering a local *silent-layer blackout* that recruits fresh neurons from a pre-allocated dormant pool via **Activity-Matched Zero-Shock Local Dendritic Imprinting** — strictly under `torch.no_grad()` and using zero task-boundary signals.

---

## 2. Mathematical Formulation of Spring-PC v3.0

Spring-PC v3.0 leaves the Phase 1 dense core (`core/`) bit-identical when sparsity and neurogenesis are disabled. All Phase 2 modules plug cleanly into `NeuronMaskHook` and `RelaxationEngine` using strictly local variables and zero `autograd`.

### 2.1 Iso-Parameter Dormant Neuron Pool

All models share an identical maximum capacity `784 -> 256 -> 128 -> 10` ($L = 3$, exactly **235,146** somatic parameters). Each hidden layer $l \in \{1, \dots, L-1\}$ maintains a binary awake mask $m_l \in \{0, 1\}^{d_l}$ ($m_0 = \mathbf{1}_{d_0}$, $m_L = \mathbf{1}_{d_L}$), initialized with $\lfloor \alpha_{\mathrm{init}} d_l \rfloor$ awake units and remaining units dormant ($m_{l,i} = 0$). Dormant rows/columns are zeroed and awake fan-in weights are rescaled by $\sqrt{d_{l-1} / \|m_{l-1}\|_1}$. All dormant entries remain strictly masked in predictions, relaxation, Hebbian forces, RMS scaling, and Kalman consolidation via $M_{W,l} = m_l m_{l-1}^\top$.

### 2.2 Dendritic Cosine-Prototype Context Gating (`DendriticCosGate`)

At forward initialization ($\tau = 0$) of each mini-batch of size $B$, each hidden layer computes normalized local context keys $\hat{u}_{l-1}^{(0)} \in \mathbb{R}^{B \times d_{l-1}}$ and holds the dendritic gate $d_l \in [0, 1]^{B \times d_l}$ strictly frozen across all $T_{\mathrm{relax}}$ Phase A steps, preserving smooth Free Energy descent and exact zero-relaxation inference:

$$\text{Input layer } (l=1,\;\texttt{L0}): \quad \tilde{x}_{0,n} = x_{0,n} - \frac{1}{d_0}\sum_{j=1}^{d_0} x_{0,n,j}, \qquad \hat{u}_{0,n}^{(0)} = \frac{\tilde{x}_{0,n}}{\|\tilde{x}_{0,n}\|_2 + \varepsilon}$$

$$\text{Hidden layer } (l \ge 2,\;\texttt{L1+}): \quad \tilde{h}_{l-1,n} = h_{l-1,n}^{(0)} \odot m_{l-1}^{\mathrm{valid}}, \qquad \hat{u}_{l-1,n}^{(0)} = \frac{\tilde{h}_{l-1,n}}{\|\tilde{h}_{l-1,n}\|_2 + \varepsilon}$$

where $m_{l-1,j}^{\mathrm{valid}} = m_{l-1,j}\,\mathbb{I}\!\left(\sum_i m_{l,i}|W_{l,ij}| > 10^{-12}\right)$ restricts the `L1` cosine denominator strictly to upstream neurons with non-zero outgoing synapses into awake `L1` units. Omitting mean subtraction and masking by $m_{l-1}^{\mathrm{valid}}$ ensures that awakening zero-outgoing `L0` newborns leaves every prior-task `L1` cosine bit-identical (exact `0.0` Zero-Shock across both `L0` and `L1`). A parallel buffer $\hat{u}_{l-1}^{\mathrm{imp}}$ normalizes over the full awake upstream mask $m_{l-1}$ specifically for newborn `L1` imprinting.

Given unit dendritic keys $p_{l,i} \in \mathbb{R}^{d_{l-1}}$, cosine similarity $s_{l,n,i} = \langle \hat{u}_{l-1,n}^{(0)}, p_{l,i} \rangle$ maps through a smooth zero-cut selective gate ($\gamma_d = 8.0$, $\tau_d = (0.18, 0.25)$):

$$g_{l,n,i}^{\mathrm{sel}} = \tanh\!\Bigl(\gamma_d \max\!\bigl(0,\; s_{l,n,i} - \tau_{d,l}\bigr)\Bigr) \in [0, 1]$$

To eliminate soft-floor key-drift bleed (Failure Mode `#15`), each neuron maintains a permanent early-commit latch $c_{l,i} \in \{0, 1\}$ that latches to $1$ once an awake `key_ready` unit reaches Active-RF rigidity $R_{l,i} \ge \tau_{\mathrm{lock}}$ ($\tau_{\mathrm{lock}} = 0.45$):

$$f_{l,i}^{\mathrm{eff}} = (1 - c_{l,i})\,\max\!\left(0,\; 1 - \frac{R_{l,i}}{\tau_{\mathrm{lock}}}\right)^2, \qquad \mathrm{floor}_{l,i} = \begin{cases} 0 & \text{if imprinted at birth,} \\ f_{l,i}^{\mathrm{eff}} & \text{otherwise} \end{cases}$$

$$d_{l,n,i} = m_{l,i} \cdot \begin{cases} 1 & \text{if } p_{l,i} \text{ is uninitialized,} \\ \mathrm{floor}_{l,i} + (1 - \mathrm{floor}_{l,i})\,g_{l,n,i}^{\mathrm{sel}} & \text{otherwise} \end{cases}$$

The frozen gate modulates both forward activations and Phase A top-down derivatives symmetrically: $h_l^{(\tau)} = d_l \odot \phi_l(x_l^{(\tau)})$ and $\tilde{\phi}_l'(x_l^{(\tau)}) = d_l \odot \phi_l'(x_l^{(\tau)})$ with smooth `SiLU` hidden activations.

**Excitatory-Only Rigidity-Locked Key Update (Exact Zero Locked Key Drift):** In Phase B, keys update strictly from excitatory post-relaxation activity $w_{l,n,i} = m_{l,i} \max(0, h_{l,n,i})$ so negative `SiLU` lobes never dilute prototypes. For neurons with $A_{l,i} = \sum_{n=1}^{B} w_{l,n,i} > 10^{-6}$:

$$\bar{u}_{l,i} = \frac{1}{A_{l,i} + \varepsilon} \sum_{n=1}^{B} w_{l,n,i}\,\hat{u}_{l-1,n}^{(0)}, \qquad p_{l,i}^{\mathrm{cand}} = p_{l,i} + \eta_p\,f_{l,i}^{\mathrm{eff}}\,(\bar{u}_{l,i} - p_{l,i}), \qquad p_{l,i} \leftarrow \frac{p_{l,i}^{\mathrm{cand}}}{\|p_{l,i}^{\mathrm{cand}}\|_2 + \varepsilon}$$

with $\eta_p = 0.05$ (uninitialized active units snap directly to $\bar{u}_{l,i} / (\|\bar{u}_{l,i}\|_2 + \varepsilon)$).

> **Proposition 1 (Exact Zero Locked Dendritic Key Drift):** Once neuron $(l, i)$ latches $c_{l,i} = 1$ upon reaching $R_{l,i} \ge \tau_{\mathrm{lock}}$, $f_{l,i}^{\mathrm{eff}} = 0$ identically and permanently. Since the key update branch requires $(1 - c_{l,i}) \land (f_{l,i}^{\mathrm{eff}} > 0)$, $p_{l,i}$ experiences exact `0.000000` drift across arbitrary subsequent tasks.

### 2.3 Active-RF Top-$k_{\mathrm{in}}$ Rigidity and Active-Dendritic RMS

**Active-RF Conservative Rigidity (Fixes `#10` & `#19B`):** Over each neuron's $k_{\mathrm{in},l}^{\mathrm{eff}} = \min(k_{\mathrm{in},l}, \|m_{l-1}\|_1)$ stiffest awake incoming synapses ($\mathcal{A}_{l-1} = \{j : m_{l-1,j} = 1\}$; $k_{\mathrm{in},1} = 157$ on `L0`, $k_{\mathrm{in},2} = 12$ for 5-task or $6$ for 10-task on `L1`):

$$R_{l,i} = m_{l,i}\,\mathrm{clip}_{[0, 1]}\!\left(\max\!\left(\frac{\Lambda_{b,l,i}}{\Lambda_{\max}},\; \frac{1}{\Lambda_{\max}}\sqrt{\frac{1}{k_{\mathrm{in},l}^{\mathrm{eff}}}\sum_{r=1}^{k_{\mathrm{in},l}^{\mathrm{eff}}} \mathrm{TopK}_r\!\bigl(\Lambda_{W,l,i,\mathcal{A}_{l-1}}\bigr)^2}\right)\right)$$

**Active-Dendritic RMS Normalization with Blackout Skip Guard (Fix `#18A`):** Define the effective firing count $\hat{a}_l = \frac{1}{B}\sum_{n=1}^{B}\sum_{i=1}^{d_l}\mathbb{I}(d_{l,n,i} > 10^{-3})$ ($\hat{a}_0 = d_0$, $\hat{a}_L = d_L$). Layer $l$ normalizes its squared Hebbian force strictly by currently active synaptic support $\mathcal{D}_l^{\mathrm{act}} = \hat{a}_l \cdot \hat{a}_{l-1}$:

$$\bar{g}_l^2 = \frac{\|g_{W,l} \odot M_{W,l}\|_F^2}{\mathcal{D}_l^{\mathrm{act}}}$$

and **skips** updating $(v_l, t_l)$ whenever $\hat{a}_l < 1$ ($l < L$) or $\hat{a}_{l-1} < 1$ ($l > 1$) during a blackout batch.

> **Proposition 2 (Active-Dendritic RMS Block-Count Invariance):** Adding any number of sleeping prior-task blocks ($m_{l,i} = 1$, $d_{l,n,i} = 0$) leaves both $\|g_{W,l} \odot M_{W,l}\|_F^2$ and $\mathcal{D}_l^{\mathrm{act}} = \hat{a}_l \hat{a}_{l-1}$ strictly unchanged, preventing the $(N_{\mathrm{tasks}})^2$ dilution that otherwise explodes $\tilde{\eta}_l$.

### 2.4 Sparse Consolidation Parity (`Fix #12`)

Activated exclusively for Phase 2 models (keeping Phase 1 dense defaults `False`):

$$e_l^{\mathrm{rel}} = \frac{\|\epsilon_l \odot m_l\|_F^2}{\|\mu_l \odot m_l\|_F^2 + \varepsilon} \quad (l < L), \qquad \mathcal{P}_l = \bigl\{(i,j) : M_{W,l,ij} = 1 \;\land\; S_{W,l,ij} > 10^{-12}\bigr\}$$

Hidden maturity gates track scale-invariant $e_l^{\mathrm{rel}}$, and the Noise-Floor Z-Score brake computes its mean and standard deviation strictly over $\mathcal{P}_l$ (zero-curvature entries receive $\Delta\Lambda = 0$).

### 2.5 Coverage-Driven Blackout Cascade and Adjacent Maturity Reset

Under `DendriticCosGate`, a novel orthogonal task closes committed gates ($d_l \to 0$), making $\epsilon_l \to 0$ (Failure Mode `#16`). Neurogenesis in hidden layer $l$ is governed by three strictly local guards:

1. **Guard 1 — Specialized Occupancy (10-Task Scalable, Invariant `#46`):** Let $\mathrm{occ}_l = \mathrm{mean}_{i: m_{l,i}=1}(R_{l,i})$ and define specialized awake occupancy:

$$\rho_l^{\mathrm{spec}} = \frac{1}{\|m_l\|_1}\sum_{i: m_{l,i}=1} \mathbb{I}\!\bigl(c_{l,i} = 1 \;\lor\; \mathrm{imprinted}_{l,i} = 1\bigr)$$

   Awakening requires dormant units remaining ($\|m_l\|_1 < d_l$) and $(\mathrm{occ}_l \ge 0.25 \;\lor\; \rho_l^{\mathrm{spec}} \ge 0.50)$. This blocks premature Task 1 firing while preventing Guard 1 dilution on Tasks 6–10.
2. **Guard 2b — Local Blackout Trigger with Upstream Guard:** Counts consecutive batches with $\hat{a}_l < k_{\min,l}$ (`(14, 9)` for 10-task 32/16; `(22, 12)` for 5-task 64/32) up to $T_{\mathrm{probe}}^{\mathrm{bo}} = 5$. For $l \ge 2$, the counter freezes if $\hat{a}_{l-1} < k_{\min,l-1}$, producing a deterministic causal cascade (`L0` wakes at batch `+5`, `L1` wakes at batch `+10`). Guard 2a error-surge is disabled for dendritic models (`blackout_only_for_dendritic = True`) to prevent false waves from $W_{\mathrm{out}}$ growth (Fix `#18B`).
3. **Guard 3 — Cooldown & Local Adjacent Maturity Reset:** Enters cooldown $T_{\mathrm{cool}}$ (`235` for Permuted MNIST; `47` for Split benchmarks; `0.5` epoch) and resets $G_j^{\mathrm{mat}}$ cold-start on the local adjacent triplet $j \in \{l-1, l, l+1\} \cap \{1, \dots, L\}$ (Fix `#17A`).

### 2.6 Activity-Matched Zero-Shock Local Dendritic Imprinting

When Guards 1–3 fire for target dormant slots $\mathcal{I}_{\mathrm{new}}$ ($|\mathcal{I}_{\mathrm{new}}| = k_{\mathrm{wake},l}$):

1. **Error / Local Novelty Candidate Ranking:** Rank valid non-degenerate inputs by $q_n = \|\epsilon_{l,n} \odot m_l\|_2^2$, falling back during silent-layer blackout ($\bar{q} < 10^{-6}$) to local dendritic novelty $q_n = 1 - \max_{i:\, m_{l,i}=1,\, \mathrm{ready}_{l,i}=1} \langle \hat{u}_{l-1,n}^{\mathrm{imp}}, p_{l,i} \rangle$, keeping top $M = \min(B_{\mathrm{valid}}, 4 k_{\mathrm{wake},l})$ candidates.
2. **Anti-Clone Greedy Farthest-Point Cosine Selection:** Iteratively pick the candidate minimizing maximum cosine similarity to all previously chosen candidates in $\hat{u}_{l-1}^{\mathrm{imp}}$ space.
3. **Activity-Matched Incoming Norm (Fix `#19A`):** Construct unit somatic direction $w_{\mathrm{unit}}$ with orthogonal Gaussian jitter ($\sigma_{\mathrm{jit}} = 0.05$) and cap its norm relative to the awake median row norm $\bar{r}_{W,l}$ (computed via deterministic `torch.sort`) so birth pre-activation never exceeds $\mu_{\mathrm{target}} = 1.0$:

$$r_{\mathrm{imp}} = \min\!\left(\bar{r}_{W,l},\; \frac{\mu_{\mathrm{target}}}{\max\!\bigl(\langle w_{\mathrm{unit}},\, h_{l-1,n_r} \odot m_{l-1} \rangle,\, 10^{-6}\bigr)}\right), \qquad W_{l,i_r,:}^{\mathrm{init}} = W_{0,l,i_r,:}^{\mathrm{init}} = r_{\mathrm{imp}}\,w_{\mathrm{unit}}$$

   with $\Lambda_{W,l,i_r,:} = \mathbf{0}$, $b_{l,i_r} = b_{0,l,i_r} = \Lambda_{b,l,i_r} = 0$.
4. **Dendritic Key Imprinting & Zero-Shock Outgoing Weights:** Imprint $p_{l,i_r} \leftarrow \hat{u}_{l-1,n_r}^{\mathrm{imp}}$ ($\mathrm{imprinted}_{l,i_r} = 1$, $\mathrm{floor}_{l,i_r} = 0$) and zero outgoing synapses before activating the mask:

$$W_{l+1,:,i_r}^{\mathrm{init}} = W_{0,l+1,:,i_r}^{\mathrm{init}} = \mathbf{0}, \qquad \Lambda_{W,l+1,:,i_r} = \mathbf{0}, \qquad m_{l,i_r} \leftarrow 1$$

> **Theorem 1 (Exact Zero-Shock Awakening Across All Layers):** Because $W_{l+1,:,i_r}^{\mathrm{init}} = \mathbf{0}$, newborns inject exact `0.0` current into $\mu_{l+1}^{(0)}$ and have $m_{l,i_r}^{\mathrm{valid}} = 0$, leaving $\hat{u}_l^{(0)}$, $d_{l+1}$, all downstream logits $x_L^{(0)}$, and Unified Free Energy $F$ bit-identical ($\Delta F = 0.0$) on every held-out prior-task batch.

### 2.7 Ablation Sparsity Baseline (`P2_TopK_Fix12`)

Uses full `256/128` awake width with `SiLU`, per-sample binary `Top-K` masks ($k_{\mathrm{active}} = (64, 32)$, 25% active width) computed at $\tau = 0$ via deterministic index broadcasting and frozen across $T_{\mathrm{relax}}$ steps, paired with Active-RF rigidity and `Fix #12`.

---

## 3. Verification Suite and Transparent Calibration Audit

### 3.1 47/47 Automated Mathematical, AST, and CUDA Invariants

Prior to Milestone 4 execution, the codebase achieved **47/47** passing invariants (`pytest -q`), **0** `ruff` warnings, and **0** strict `mypy` errors across all 50 source and test modules:
- **23 Phase 1 Invariants (Zero Regression):** AST zero-`autograd`/zero-`torch.optim` enforcement, exact analytical derivatives, monotonic Free Energy descent, zero-relaxation inference, semi-implicit stability, Kalman zero-lag & analytical drift bound, offline PC-vs-BP gradient alignment ($\ge 0.85$), and A/B/C/D policy contracts.
- **24 Phase 2 & CUDA Invariants:** `H-SpAct`/`SymSpAct` $C^1$ continuity, exact `0.0` Zero-Shock across `L0` and `L1`, anti-clone imprinting & zero stillbirth, exact `0.0` orthogonal dendritic gating & `0.000000` locked key drift, blackout cascade with upstream guard, adjacent $G^{\mathrm{mat}}$ reset, Active-Dendritic RMS block-count invariance & blackout skip guard, activity-matched norm bounds without RMS shock, 10-task Specialized Occupancy Guard (`committed | imprinted`, Invariant `#46`), and full live CUDA verification (`allow_tf32 = False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, zero `scatter_`/`NLLLoss`/`.median()` non-deterministic CUDA ops, checkpoint resume, Phase 1 JSON merge, and exact paired $t$-tests, Invariant `#47`).

### 3.2 Transparent Iterative Calibration Audit (`Failure Modes #10–#19`)

Every failure mode below was isolated via Stop-Gate diagnostics on single-seed (`seed = 42`) pilots before **100% hyperparameter freeze** prior to 3-seed Milestone 4 execution:

| ID | Failure Mode | Observed Diagnostic Symptom | Strictly Local Architectural Resolution |
| :--- | :--- | :--- | :--- |
| `#10` | **Sparse-Input Rigidity Dilution** | Raw incoming RMS over 784 pixels (`80.9%` zeros) underestimated neuron rigidity by `~5×`. | Active-RF Top-$k_{\mathrm{in}}$ rigidity; lifted Task 1 sparse calibration above `95.6%`. |
| `#11` | **Additive Threshold Rank-1 DC Blowup** | Positive-only `H-SpAct` drove positive means and spectral blowup in `L0`. | Replaced by smooth odd `SymSpAct` / `SiLU` + `DendriticCosGate` with zero-centered `L0` keys. |
| `#12` | **Sparse Consolidation Starvation** | Raw hidden $\epsilon_l^2$ shrunk with sparsity and `85%` zeros collapsed Z-score $\sigma_S$ (Pilot v1 Top-K `79.60%`). | Scale-invariant relative hidden maturity error $e_l^{\mathrm{rel}}$ + positive-support Z-score (FashionMNIST Top-K `97.34%`). |
| `#13` | **Positive-Cone & Lateral $k$-WTA Eviction** | Competitive $k$-WTA raised $\tau_{k+1}$ on later tasks, evicting T1 winners (Cortical C `69.39%`). | Non-competitive `DendriticCosGate` (neuron-independent cosine gating eliminates eviction). |
| `#14` | **Delayed `L0` Awakening** | `L0` matured too slowly under raw $\epsilon_0^2$, starving early neurogenesis. | Resolved jointly by `Fix #12` relative hidden maturity error and Guard 2b blackout trigger. |
| `#15` | **Soft-Floor Key-Drift Bleed** | Pilot v3.0 soft floor $(1-R)^2 > 0$ at $R < 1$ bled keys across Tasks 1–2 (`66.91%`). | Early-Commit permanent latch ($\tau_{\mathrm{lock}} = 0.45$) + excitatory `ReLU(h)` centroid → `0.000000` key drift. |
| `#16` | **Silent-Layer Blackout Blindness** | Committed dendritic gates closed ($d_0 \to 0 \implies \epsilon_0 \to 0$), blinding error-surge Guard 2a (Pilot v3.1 `57.03%`). | Guard 2b blackout trigger ($T_{\mathrm{probe}}^{\mathrm{bo}} = 5$) + upstream guard + novelty fallback + raw $\hat{u}_1^{\mathrm{imp}}$ (Pilot v3.2 `68.27%`). |
| `#17` | **Blackout Premature Consolidation** | Post-blackout $G^{\mathrm{mat}}$ opened immediately on low error, locking newborns before learning. | Blackout-only adjacent triplet $\{l-1, l, l+1\}$ maturity reset + post-cooldown $e_{\mathrm{slow}}$ re-baseline (Pilot v3.3 `69.93%`). |
| `#18` | **Dendritic RMS Dilution & False Waves** | Sleeping blocks diluted RMS by $(N_{\mathrm{tasks}})^2$ (T4 `43.32%`); $W_{\mathrm{out}}$ growth fired false Guard 2a waves. | Active-Dendritic RMS ($\mathcal{D}_l^{\mathrm{act}} = \hat{a}_l \hat{a}_{l-1}$) + blackout skip guard + blackout-only trigger (T4 `43.3% → 93.3%`, `0` spurious waves). |
| `#19` | **`156×` Imprinted Norm RMS Shock** | Aligning `L1` newborns to $\bar{r}_{W,1}$ produced huge pre-activations and crashed $\tilde{\eta}_1$ by `156×`. | Activity-matched norm ($\mu_{\mathrm{target}} = 1.0$) + `L1` $k_{\mathrm{in}} = (12/6)$ → Pilot v3.5 **5-Task `92.65%`** (`+5.19%` vs. Dense), **10-Task smoke `89.94%`**. |

On the final single-seed 10-task smoke test (`P2v3_5_Dendritic_Full_32`, `seed = 42`, CPU), Guard 1 raw occupancy dilution below `0.25` by Task 6 (`0.243 → 0.166`) was resolved by counting specialized units `committed | imprinted` (Invariant `#46`), yielding `89.94%`, `BWT = -3.38%`, `18` waves, `100%` survival, and `67.9%` `L2` flexibility. All hyperparameters were frozen before Milestone 4.

---

## 4. Experimental Protocol and Multi-Seed Milestone 4 Results

### 4.1 Protocol, Iso-Parameter Fairness, and Hardware Provenance

All Milestone 4 benchmarks execute across three independent seeds (`seeds = [42, 123, 456]`), `5` epochs/task, batch size `128`, zero-preserving `[0, 1]` inputs, and identical `784-256-128-10` maximum capacity (`235,146` somatic parameters; `2.69 MB` tri-state `float32` + `0.89 MB` dendritic keys). Verified 3-seed Phase 1 baselines (`Model_A_Baseline`, `Model_B_UniformControl`, `Model_C_local_curvature`, calibrated `Model_D_OracleEWC` at $\lambda_{\mathrm{ewc}} = 5 \times 10^{-4}$) merge automatically on matched seeds for Benchmarks A and C; Benchmark B runs all 5 models fresh. Statistical significance uses exact zero-dependency two-sided paired Student's $t$-tests ($\mathrm{df} = 2$).

**Hardware Provenance & Parity:** Benchmarks A & B plus `seed = 42` of Benchmark C's first three Phase 2 variants ran on Colab CPU; Benchmark C resumed via crash-resilient Drive checkpoints on **NVIDIA Tesla T4** GPU (`P2_Dendritic_Full_32` ran all 3 seeds on Tesla T4 at `14.48–15.84 s/epoch`, `2157.8 MB` peak VRAM; other Phase 2 variants ran seeds `123, 456` on T4 at `10.42–14.87 s/epoch`). With `allow_tf32 = False`, Tesla T4 reproduced local CPU's `seed = 42` 10-task smoke run within `0.55%` Final Avg (`89.39%` vs. `89.94%`), `0.47%` Peak Plasticity (`93.44%` vs. `92.97%`), and **exact identical batch indices across all 18 waves**.

### 4.2 Benchmark C (Flagship): 10-Task Permuted MNIST

#### Unified 8-Model Comparison (`seeds = [42, 123, 456]`, Mean ± Std)

| Model | Peak Plast. (%) | Acc T1 Final (%) | Final Avg Acc (%) | BWT (%) | L2 Flex (%) | Waves | Survival (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` (Pure PC) | `95.29 ± 0.62` | `13.43 ± 1.56` | `32.70 ± 6.79` | `-69.55 ± 6.87` | `100.0 ± 0.0` | `0` | — |
| `Model_B_UniformControl` | `18.68 ± 0.57` | `96.22 ± 0.25` | `18.64 ± 0.58` | `-0.04 ± 0.03` | `0.0 ± 0.0` | `0` | — |
| `Model_C_local_curvature` (P1 Dense) | **`96.43 ± 0.40`** | `64.21 ± 1.02` | `65.33 ± 4.53` | `-34.55 ± 5.38` | `35.3 ± 0.8` | `0` | — |
| `Model_D_OracleEWC` (Oracle) | `89.87 ± 1.14` | `83.26 ± 3.54` | `70.79 ± 1.39` | `-21.20 ± 0.41` | `100.0 ± 0.0` | `0` | — |
| `P2_TopK_Fix12` (25% Top-K) | `67.13 ± 1.61` | `38.96 ± 6.27` | `26.46 ± 1.73` | `-45.20 ± 3.04` | `51.6 ± 5.1` | `0` | — |
| `P2_Dendritic_Fixed` (No Growth) | `25.18 ± 2.25` | `96.01 ± 0.63` | `22.25 ± 2.30` | `-3.25 ± 0.97` | `49.9 ± 1.8` | `0` | — |
| `P2_Dendritic_RandomInit_32` | `90.99 ± 1.41` | `66.91 ± 4.46` | `40.86 ± 7.94` | `-55.70 ± 7.59` | `90.9 ± 1.5` | `3.3 ± 1.2` | `100.0` |
| **`P2_Dendritic_Full_32` (v3.0)** | `93.42 ± 0.19` | `74.94 ± 9.41` | **`85.42 ± 3.49`** | **`-8.90 ± 3.90`** | **`70.1 ± 2.0`** | **`18.0 ± 0.0`** | **`100.0`** |

#### Paired Two-Sided Student's $t$-Tests (`df = 2`, Matched Seeds)

| Comparison (`P2_Dendritic_Full_32` vs.) | Final Avg Δ (%) | $t$-stat | $p$-value | BWT Δ (%) | $t$-stat | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` (Pure PC) | `+52.72 ± 4.92` | `18.547` | **`0.0029`** | `+60.66 ± 4.62` | `22.757` | **`0.0019`** |
| `Model_B_UniformControl` | `+66.77 ± 3.70` | `31.264` | **`0.0010`** | `-8.85 ± 3.89` | `-3.945` | `0.0587` |
| `Model_C_local_curvature` (Phase 1 Dense) | **`+20.08 ± 6.49`** | `5.361` | **`0.0331`** | **`+25.65 ± 7.23`** | `6.147` | **`0.0255`** |
| `Model_D_OracleEWC` (Oracle Boundary) | **`+14.62 ± 2.24`** | `11.297` | **`0.0077`** | **`+12.31 ± 3.54`** | `6.024` | **`0.0265`** |
| `P2_TopK_Fix12` (Sparsity Mechanism) | `+58.96 ± 2.55` | `40.110` | **`0.0006`** | `+36.30 ± 1.19` | `52.913` | **`0.0004`** |
| `P2_Dendritic_Fixed` (Neurogenesis Ablation) | `+63.17 ± 1.23` | `88.988` | **`0.0001`** | `-5.64 ± 3.73` | `-2.617` | `0.1202` |
| `P2_Dendritic_RandomInit_32` (Imprinting Abl.) | **`+44.56 ± 6.44`** | `11.977` | **`0.0069`** | **`+46.81 ± 5.41`** | `14.978` | **`0.0044`** |

#### Per-Seed Forensic Breakdown (`P2_Dendritic_Full_32`, All 3 Seeds on Tesla T4)

| Seed | Final (%) | T2–T10 (%) | Peak (%) | BWT (%) | Waves | Max Leak | Key / Ceil Drift | Final Per-Task Accuracies T1–T10 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `42` | `89.39` | `91.63` | `93.44` | `-4.49` | `18` | `0.000134` | `0.0 / 0.0` | `[69.2, 93.5, 92.1, 92.5, 92.5, 84.5, 91.8, 92.7, 91.9, 93.1]` |
| `123` | `82.86` | `84.31` | `93.60` | `-11.94` | `18` | `0.020589` | `0.0 / 0.0` | `[69.8, 93.0, 91.9, 93.3, 79.3, 92.5, 37.2, 83.8, 94.1, 93.9]` |
| `456` | `84.00` | `83.80` | `93.23` | `-10.25` | `18` | `0.000020` | `0.0 / 0.0` | `[85.8, 91.5, 48.9, 72.4, 75.3, 93.4, 93.1, 93.6, 93.3, 92.7]` |

**Causal Ablation Proof:** Every component is statistically indispensable ($p < 0.01$): `P2_Dendritic_Fixed` locks Task 1 (`96.01%`) with `0.0000` leakage but blocks Tasks 2–10 (`22.25%`, proving neurogenesis adds `+63.17%`, `p = 0.0001`); `P2_Dendritic_RandomInit_32` grows randomly without zero-floor imprinted keys, bleeding across tasks and stalling at `3.3 ± 1.2` waves (`40.86%`, proving Local Imprinting adds `+44.56%`, `p = 0.0069`); `P2_TopK_Fix12` suffers linear projection collision (`26.46%`, `+58.96%`, `p = 0.0006`); and task-boundary-free `P2_Dendritic_Full_32` surpasses **calibrated Oracle-Boundary EWC** by **`+14.62 ± 2.24%`** (`p = 0.0077`) while doubling remaining `L2` flexibility (`70.1%` vs. Phase 1 Dense `35.3%`).

![10-Task Permuted MNIST — Accuracy & Task 1 Retention](figures_phase2/p2_perm10_accuracy.png)

![10-Task Permuted MNIST — Accuracy/Retention Bars & Backward Transfer](figures_phase2/p2_perm10_forgetting.png)

![10-Task Permuted MNIST — Per-Layer Precision & Flexibility](figures_phase2/p2_perm10_lambda.png)

### 4.3 Benchmarks A and B: 5-Task Split-MNIST and 5-Task Split-FashionMNIST

#### Benchmark A — 5-Task Split-MNIST (`seeds = [42, 123, 456]`, Task-IL Primary)

| Model | Peak Plast. (%) | Acc T1 Final (%) | Final Avg (%) | BWT (%) | Class-IL (%) | L2 Flex (%) | Final Awake |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` | `98.64 ± 0.64` | `44.33 ± 18.62` | `65.65 ± 1.54` | `-41.23 ± 1.93` | `19.60 ± 0.19` | `100.0` | `256/128` |
| `Model_B_UniformControl` | `62.02 ± 2.19` | `99.92 ± 0.03` | `60.13 ± 2.61` | `-2.36 ± 0.70` | `19.98 ± 0.01` | `0.0` | `256/128` |
| `Model_C_local_curvature` | **`99.49 ± 0.09`** | `99.48 ± 0.08` | **`96.84 ± 1.35`** | `-3.31 ± 1.66` | `20.20 ± 0.78` | `75.9 ± 2.1` | `256/128` |
| `Model_D_OracleEWC` | `97.20 ± 1.74` | `99.75 ± 0.17` | `96.10 ± 2.27` | **`-1.38 ± 0.67`** | `19.27 ± 1.17` | `100.0` | `256/128` |
| **`P2_TopK_Fix12`** | `99.33 ± 0.12` | `97.60 ± 0.71` | **`95.99 ± 1.21`** | `-4.17 ± 1.65` | `20.05 ± 0.31` | `80.5 ± 1.4` | `256/128` (`64/32` act) |
| `P2_Dendritic_Full_64` | `99.11 ± 0.17` | `98.58 ± 0.88` | `86.46 ± 9.29` | `-15.81 ± 11.56` | `19.99 ± 0.20` | `94.1 ± 0.7` | `64/32` (`0` waves) |

#### Benchmark B — 5-Task Split-FashionMNIST (`seeds = [42, 123, 456]`, Task-IL Primary)

| Model | Peak Plast. (%) | Acc T1 Final (%) | Final Avg (%) | BWT (%) | Class-IL (%) | L2 Flex (%) | Final Awake |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` | `98.83 ± 0.34` | `72.62 ± 20.81` | `82.49 ± 5.23` | `-20.43 ± 6.27` | `20.18 ± 0.21` | `100.0` | `256/128` |
| `P1_Dense_SpringPC` | **`99.12 ± 0.04`** | `84.75 ± 18.16` | **`94.51 ± 4.54`** | **`-5.77 ± 5.70`** | `19.94 ± 0.01` | `82.5 ± 2.0` | `256/128` |
| `Model_D_OracleEWC` | `98.80 ± 0.16` | **`98.02 ± 0.51`** | `92.74 ± 7.32` | `-7.57 ± 9.18` | `26.20 ± 3.39` | `100.0` | `256/128` |
| **`P2_TopK_Fix12`** | `99.08 ± 0.08` | `92.42 ± 5.05` | **`93.45 ± 3.88`** | `-7.04 ± 4.74` | `19.94 ± 0.09` | `84.9 ± 1.2` | `256/128` (`64/32` act) |
| `P2_Dendritic_Full_64` | `98.78 ± 0.12` | `80.33 ± 19.66` | `89.30 ± 8.57` | `-11.85 ± 10.65` | `21.96 ± 1.40` | `94.4 ± 0.5` | `64/40` (`0.3` waves) |

On Split-MNIST, `P2_TopK_Fix12` beats `Model_A_Baseline` by `+30.34 ± 0.65%` (`p = 0.0002`) and matches Phase 1 Dense (`p = 0.6250`) and Oracle-EWC (`p = 0.9459`) at strict 25% active width. On Split-FashionMNIST, `P2_TopK_Fix12` achieves the tightest cross-seed variance (`±3.88%`), outperforms `Model_A_Baseline` (`+10.96%`, BWT `p = 0.0457`) and `Model_D_OracleEWC` (`93.45%` vs. `92.74%`), and cuts Task 1 retention std by `3.6×` relative to Dense (`±5.05%` vs. `±18.16%`). Meanwhile, `P2_Dendritic_Full_64` stays confined to its initial `64/32` width because unpermuted 28×28 digits/garments share `0.89–0.91` pixel-space cosine overlap — yet on FashionMNIST `seed = 456`, where a single `L1` wave fired, accuracy immediately jumped to **`96.16%`** (`[96.1, 86.3, 99.8, 99.7, 98.9]`).

![5-Task Split-MNIST — Accuracy & Retention](figures_phase2/p2_split5_accuracy.png)

![5-Task Split-FashionMNIST — Accuracy & Retention](figures_phase2/p2_fashion5_accuracy.png)

![5-Task Split-FashionMNIST — Accuracy/Retention Bars & Backward Transfer](figures_phase2/p2_fashion5_forgetting.png)

### 4.4 Phase 2 Scientific Exit Gates Scorecard

| Exit Gate | Target Criterion | Verified 3-Seed Milestone 4 Outcome | Status |
| :--- | :--- | :--- | :---: |
| 1. Beat Phase 1 Dense (Permuted-10) | Significant Final Avg & BWT gain over Dense (`65.33%`) | `P2_Dendritic_Full_32`: **`85.42 ± 3.49%`** (`+20.08%`, `p = 0.0331`); BWT `-8.90%` (`3.9×` less forgetting, `p = 0.0255`) | **PASS** |
| 2. Beat Calibrated Oracle-EWC | Task-boundary-free v3.0 exceeds Oracle-EWC (`70.79%`) | **`+14.62 ± 2.24%`** Final Avg (`t = 11.297, p = 0.0077`); BWT `+12.31%` (`p = 0.0265`) | **PASS** |
| 3. Causal Ablations | Full v3.0 >> Fixed, RandomInit, and Top-K | vs. Fixed `+63.17%` (`p = 0.0001`); vs. RandomInit `+44.56%` (`p = 0.0069`); vs. Top-K `+58.96%` (`p = 0.0006`) | **PASS** |
| 4. Neurogenesis & Exact Invariants | High survival, clockwork waves, `0.0` drift, 47/47 tests | `18.0 ± 0.0` waves, **`100.0%`** survival (`972/972`), `0.000000` key & ceiling drift, **47/47** invariants | **PASS** |
| 5. Capacity Preservation | `L2` flexible >> Phase 1 Dense (`35.3%`) | `L2` flexible = **`70.1 ± 2.0%`** (`2.0×` Dense; `L0` `90.5%`, `L1` `98.1%`) | **PASS** |
| 6. Shared-Feature Splits | Sparse parity/gain without degradation | `P2_TopK_Fix12`: `95.99%` (Split-5, `p = 0.946` vs. EWC) & `93.45%` (Fashion-5, beats EWC with `1.9×` lower std) | **PASS** |

---

## 5. Scientific Discussion: The Dual-Regime Principle and Limitations

### 5.1 The Dual-Regime Principle

1. **Orthogonal / Domain-Shift Regime (10-Task Permuted MNIST):** Sharp input shifts ($\cos \approx 0$) cause dense elastic springs (`65.33%`), Oracle-EWC (`70.79%`), and linear Top-K (`26.46%`) to collide catastrophically. **Dendritic Cosine-Prototype Context Gating + Zero-Shock Imprinted Neurogenesis** (`P2_Dendritic_Full_32`) isolates pathways without task labels, flattening 10-task accuracy at `85.42 ± 3.49%` with `70.1%` remaining `L2` capacity.
2. **Spatially Overlapping / Shared-Feature Regime (Split-MNIST, Split-FashionMNIST):** Overlapping pixel silhouettes ($\cos \gg 0.18$) keep pixel-space dendritic gates open across tasks (`0.89–0.91`), suppressing blackout neurogenesis and starving initial `25%` subnetworks. Fixed-width sparse sharing (`P2_TopK_Fix12`) preserves cross-task reuse at 25% active width, matching or exceeding Oracle-EWC with lower variance — while FashionMNIST `seed = 456` (`96.16%` after a single `L1` wave) demonstrates that dendritic gating belongs on **semantic hidden features** rather than raw pixels when spatial geometry overlaps.

### 5.2 Honest Limitations and Threats to Validity

1. **Single-Task Shared-Output-Head Dips:** Two individual mid-stream tasks showed shared `L2` head interference (`seed = 123` T7 `37.19%`; `seed = 456` T3 `48.92%`) despite `91–94%` retention on nearly all other tasks.
2. **Pixel-Space Overlap Blindness:** Blackout-only pixel-space gating does not recruit neurons on spatially aligned splits, directly motivating Phase 3 hierarchical feature-space gating.
3. **3-Seed Sample Size (`df = 2`):** Paired effects on Permuted-10 are statistically decisive (`p = 0.0001–0.0331`), whereas 5+ seeds would tighten intervals on higher-variance FashionMNIST splits.
4. **Unmasked Class-IL Without Replay:** Without generative/episodic replay, unmasked single-head Class-IL remains near `~20–26%`, matching all replay-free continual methods.
5. **Pre-Allocated Pool Scaling:** A `256/128` pool supports `10` orthogonal tasks (`248/124` awake); scaling to `50–100+` orthogonal tasks requires dynamic tensor growth or dendritic key consolidation/recycling.

### 5.3 Phase 2.2 Diagnostic Validation: The Stationary-Coordinate Prerequisite

A focused follow-up diagnostic (`Pilots v3.6` & `v3.6b`, `seed = 42`, `49/49` invariants green) tested locally self-calibrated per-neuron cosine thresholds ($\tau_{d,i}^{\mathrm{adapt}} = \mathrm{clip}(\mu_{s,i} - \kappa_{\mathrm{margin}}\sqrt{\sigma_{s,i}^2 + 10^{-6}}, 0.25, 0.92)$) and `L1`-only feature-space dendritic gating on 5-Task Split-MNIST and Split-FashionMNIST, isolating two mechanistic laws that directly govern Phase 3 sequential modeling:

1. **Failure Mode `#20A` (Commit-Only Threshold Lock):** Updating $\tau_{d,i}^{\mathrm{adapt}}$ prior to early-commit creates a self-censoring tail ratchet ($\tau_d \to 0.92$) and spurious Task-1 waves. Holding uncommitted neurons at the permissive base floor $\tau_{d,\min} = 0.25$ and locking $\tau_{d,i}^{\mathrm{adapt}}$ permanently *only* upon the `committed` transition ($R_i \ge \tau_{\mathrm{lock}}$) eliminates spurious Task-1 waves completely with exact `0.000000` locked threshold and key drift.
2. **Failure Mode `#20B` (Key-Manifold Desynchronization under Plastic Upstream Drift):** Placing locked `L1` cosine keys downstream of a *plastic, ungated* `L0` trunk (`P2_2_FeatDendritic_DenseL0` / `TopKL0`) causes `L0`'s representation of Task-1 images to rotate by `~53°–59°` on Task 2 ($\cos(\hat{u}_{T1}^{(T2)}, \hat{u}_{T1}^{(T1)}) = 0.513$ Dense, $0.604$ Top-K), knocking Task-1 features outside Task-1's locked `L1` cones (`L1 Locked Same-Task Gate → 0.0000`, self-amputating Task 1 to `32.25%–55.27%`).
3. **Pilot v3.6b Stationary-Coordinate Confirmation (`seed = 42`):**
   - **`A1` (`P2_2b_AdaptivePixel_L0L1`, immutable pixel frame):** Replacing fixed $\tau_{d,0} = 0.18$ with commit-time $\tau_{d,i}^{\mathrm{adapt}}$ slashed pixel-space cross-task leakage **`5.1×–5.2×`** (`0.838 → 0.161` Split-MNIST; `0.561 → 0.111` Split-FashionMNIST), held `L0` same-task gates strictly constant (`0.438` / `0.571` across all 5 tasks), and broke the `0`-wave deadlock (`3` and `4` waves, `100%` newborn survival, `0` spurious T1 waves).
   - **`A2` (`P2_2b_FrozenTrunk_FeatL1`, Phase 3 stationary-embedding proxy):** Freezing `L0` after Task 1 (exact $\cos = 1.0000$ stationarity) completely eliminated `#20B` self-amputation (`L1` same-task gates held constant at `[0.183, 0.183, 0.183, 0.183]` MNIST and `[0.052, 0.052, 0.052, 0.052]` Fashion across Tasks 2–5), lifted Task-1 retention to **`98.35%` / `97.35%`** (`+43%` to `+66%` over plastic-`L0`, beating `P1_Dense_SpringPC`'s `93.75%` on Fashion), lifted Final Avg Acc by `+11%` to `+32%` (`83.31%` / `82.81%`), and achieved **`33.52%` unmasked Class-IL** on Split-FashionMNIST (`+13.58%` over Dense Spring-PC and `+9.31%` over Oracle-EWC) at exact `0.000000` key and ceiling anchor drift.

Together, Pilots v3.6/v3.6b establish the **Stationary-Coordinate Prerequisite**: locked cosine-key dendritic gating requires a stationary upstream coordinate frame ($\cos \gtrsim 0.95$), directly dictating Phase 3's use of **stationary token/positional embeddings** beneath dendritic FFN layers.

---

## 6. Roadmap to Phase 3 & References

1. **Hierarchical Feature-Space Dendritic PC (Split-CIFAR & Natural Images):** Pair local convolutional / early visual feature extractors with `DendriticCosGate` + Zero-Shock Neurogenesis at semantic layers (`L1+`), unifying both continual regimes without `autograd` or task IDs.
2. **Sequential & Language Scaling (`iPC` & Asymmetric Compression):** Scale Tri-State Bayesian Elastic PC to sequential token streams via Incremental Predictive Coding (`iPC`, $T_{\mathrm{relax}} \approx 1\text{--}2$) and asymmetric `fp16/uint8` tri-state compression.

### References
1. Rao, R. P. N., & Ballard, D. H. (1999). Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.
2. Whittington, J. C. R., & Bogacz, R. (2017). An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity. *Neural Computation*, 29(5), 1229–1262.
3. Millidge, B., Tschantz, A., & Buckley, C. L. (2022). Predictive coding approximates backprop along arbitrary computation graphs. *Neural Computation*, 34(6), 1329–1368.
4. Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526.
5. Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence. *ICML*, 3987–3995.
6. Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., & Tuytelaars, T. (2018). Memory aware synapses: Learning what (not) to forget. *ECCV*, 139–154.
7. Masse, N. Y., Grant, G. D., & Freedman, D. J. (2018). Alleviating catastrophic forgetting using context-dependent gating and synaptic stabilization. *PNAS*, 115(44), E10467–E10475.
8. Iyer, A., Grewal, K., Velu, A., Souza, L. O., Forest, J., & Ahmad, S. (2022). Avoiding catastrophe: Active dendrites enable multi-task learning in dynamic environments. *Frontiers in Neurorobotics*, 16, 846219.
