# Spring-PC v2.0 (Phase 1): Tri-State Bayesian Elastic Predictive Coding Networks for Task-Boundary-Free Continual Local Learning

**Version:** 2.0 (Phase 1 Technical Paper & Empirical Verification Report)  
**Date:** November 2026  
**Codebase:** `spring_pc_v2` (Zero `autograd`, Zero `torch.optim`, 23/23 Automated Invariants Passing)

---

## Abstract

Standard artificial neural networks face two coupled structural constraints that impede biologically plausible, lifelong on-device learning: reliance on **Global Backpropagation**, which breaks spatial and temporal locality, and reduction of each synapse to a single scalar weight $W$, which forces rapid task adaptation and long-term retention into direct conflict (**catastrophic forgetting**). We present **Spring-PC v2.0 (Phase 1)**, a clean, strictly local, zero-`autograd` Predictive Coding architecture grounded in a single unified Free Energy functional. Each synapse is modeled as a **Tri-State Bayesian Elastic Element** $(W, W_0, \Lambda)$ uniting Hookean spring mechanics with online Laplace/Kalman precision inference. Spring-PC v2.0 integrates six synergistic mechanisms: (i) unconditionally stable Residual Semi-Implicit integration, (ii) Ceiling-Clamped Kalman Consolidation with analytically bounded anchor drift and exact zero ceiling drift, (iii) a strictly task-boundary-free Decaying-Peak Maturity Gate ($G^{\mathrm{mat}}$), (iv) exact 2-layer local Gauss–Newton curvature (`local_curvature`) paired with noise-floor stabilized Z-scoring and a Dynamic Capacity Brake, (v) bias-corrected zero-momentum Layerwise RMS equalization with smooth `SiLU` hidden activations, and (vi) zero-preserving $[0, 1]$ input normalization. Verified by **23/23** automated mathematical and AST zero-`autograd` invariants (including `0.9943–0.9985` offline PC-vs-BP gradient cosine alignment), Spring-PC v2.0 passes all five Phase 1 scientific exit gates across 3-seed controlled comparisons (`A/B/C/D`) with frozen hyperparameters: on 5-Task Split-MNIST (Task-IL), task-boundary-free Model C achieves **`96.84 ± 1.35%`** final average accuracy (vs. `65.65 ± 1.54%` pure PC baseline, `60.13 ± 2.61%` matched-budget uniform control, and `96.10 ± 2.27%` calibrated Oracle-Boundary EWC); on 10-Task Permuted MNIST, Model C doubles pure PC baseline (**`65.33 ± 4.53%`** vs. `32.70 ± 6.79%`, paired $t = 9.07$, $\mathrm{df} = 2$), eliminates the plasticity tax (Task-1 peak gap `+0.10%`, overall peak plasticity `96.43 ± 0.40%` vs. `95.29 ± 0.62%`), preserves **`35.3 ± 0.8%`** flexible capacity in the narrowest layer `L2` after 10 tasks (`2.35×` above the `>= 15%` gate), and achieves exact **`0.000000`** ceiling anchor drift.

---

## 1. Introduction and Scientific Problem Statement

### 1.1 The Stability–Plasticity Dilemma and the Single-Scalar Bottleneck

Modern deep learning systems almost universally operate under two coupled assumptions that hinder continual, resource-constrained learning:

1. **Single-Scalar Synaptic Compression ($W \in \mathbb{R}$):** A single scalar must simultaneously adapt rapidly to novel data distributions (**plasticity**) and remain fixed to preserve prior representations (**stability**). Under sequential task streams, overwriting shared weights causes **catastrophic forgetting**.
2. **Global Backpropagation (BP):** Credit assignment requires synchronized global backward passes over stored activation graphs, breaking both spatial and temporal locality and complicating streaming on-device training.

**Spring-PC v2.0** breaks both limitations simultaneously by embedding a tri-state Bayesian elastic memory $(W, W_0, \Lambda)$ directly inside the unified Free Energy functional of a strictly local Predictive Coding (PC) network running exclusively under `torch.no_grad()`.

### 1.2 Comparative Justification of Predictive Coding as the Local Engine

With long-term scalability toward sequential and language modeling (Phases 2.5 and 3) explicitly in scope, we evaluated three candidate local learning engines:

| Candidate Engine | Primary Strengths | Adoption Decision |
| :--- | :--- | :--- |
| **Pure / 3-Factor Hebbian Learning** | 100% local; naturally compatible with sparsity, associative memory, and dormant neurons. | **Rejected as sole engine:** Lacks directed multi-layer credit assignment required for deep compositional or sequential structure. |
| **Direct Feedback Alignment (DFA)** | Direct parallel error projection to every layer without weight transpose. | **Rejected:** Imposes severe $V \times d$ memory bottlenecks for large vocabularies and degrades in deep alignment. |
| **Predictive Coding (PC)** | Energy-based and 100% local; propagates directed prediction errors strictly between adjacent layers; exposes per-layer error $\epsilon_l$. | **Adopted:** Unifies mathematically with elastic spring potential inside one Free Energy $F$ and extends naturally to generative/sequential tasks. |

### 1.3 Evolution from Spring-PC v1.1 to v2.0

While prototype v1.1 validated mechanical anchor locking ($\le 7.2 \times 10^{-9}$ drift) and strong selectivity over uniform freezing (`+29.86%` on 5-Task Permuted MNIST, `85.85%` vs. `55.99%`), critical auditing revealed six foundational limitations that v2.0 resolves cleanly from scratch:

| Dimension | Observed v1.1 Limitation | Spring-PC v2.0 Resolution & Verified Outcome |
| :--- | :--- | :--- |
| **Absolute Accuracy & Plasticity Tax** | Model C trailed Model A in final accuracy (`85.85%` vs. `86.70%`) and lost `-1.08%` on Task-1 peak (`90.98%` vs. `92.06%`). | Decaying-Peak Maturity Gate + Zero-Lag Kalman Consolidation ($\omega = 1$ at $\Lambda = 0$). Model C beats Model A by **`+32.64%`** (Permuted-10) and **`+31.19%`** (Split-5) with **zero plasticity tax** (`+0.10%` / `+0.00%` T1 peak gap). |
| **Zero-Weight Loophole** | Binary participation $\|x_l\|^\top \|h_{l-1}\|$ failed to protect near-zero weights keeping downstream units silent. | Exact 2-layer Gauss–Newton `local_curvature` adds **`+6.94%`** over `v11_participation` on Permuted-10 with `9.4×` lower T1 standard deviation (`~88×` lower variance). |
| **Narrow Layer (`L2`) Saturation** | `L2` flexibility dropped from `68.0%` (T1) to `20.9%` (T5), risking 10-task paralysis. | Dynamic Capacity Brake ($\tau_{z,l}^{\mathrm{eff}}$) + long-horizon peak decay ($\lambda_p$). `L2` stabilizes at **`40.2%`** (T5) and **`35.3 ± 0.8%`** after 10 tasks. |
| **Input Normalization** | Standardization mapped `80.88%` black MNIST pixels to `-0.4242` ($h_0^2 = 0.180$), injecting false stiffening and forward noise. | Default zero-preserving $x_0 \in [0, 1]$ keeps background strictly `0.0`, eliminating synthetic background interference. |
| **Core PC Engine Capacity** | Model A plateaued at `92.63%` due to `Tanh` saturation and `100×` `L0`–`L2` force scale disparity. | Smooth analytical `SiLU` + bias-corrected zero-momentum Layerwise RMS lifts single-task Model A to **`97.77%`** (`+5.14%`). |
| **Experimental Rigor** | Single seed (`42`), 5 tasks only, no Oracle-EWC ceiling, no runtime/memory telemetry. | 3 seeds (`[42, 123, 456]`), 10-Task Permuted + 5-Task Split-MNIST + 4-strategy ablation, calibrated Oracle-EWC (Model D), 23/23 automated invariants. |

**Methodological Isolation Decision (Phase 1):** Spring-PC v2.0 remains intentionally *purely dense* throughout Phase 1 ($\lambda_{\mathrm{act}} = 0$, no neuron masking) so we isolate the physics of the Bayesian elastic synapse and measure the exact residual magnitude of **Dense Forward Interference** prior to Phase 2 sparsity.

---

## 2. Bottom-Up Architecture (Cell → Synapse → Layer → Network)

### 2.1 Level 1: The Continuous Predictive Coding Cell

Non-differentiable step perceptrons break local derivative transport across layers. Instead, every neuron $i$ in layer $l \in \{1, \dots, L\}$ pairs two continuous scalar nodes:
1. **Value Node ($x_{l,i} \in \mathbb{R}$):** Internal pre-activation state dynamically relaxed during Phase A to minimize Free Energy.
2. **Prediction Error Node ($\epsilon_{l,i} \in \mathbb{R}$):** Local mismatch between state and incoming prediction:

$$\epsilon_{l,i} = x_{l,i} - \mu_{l,i}$$

Local activations $\phi_l$ are assigned cleanly by layer role:
- **Input layer ($l = 0$):** Strictly Linear: $\phi_0(x_0) = x_0$, $\phi_0'(x_0) = 1$.
- **Hidden layers ($l = 1, \dots, L-1$):** Smooth, non-saturating `SiLU` ($C^\infty$) with closed-form analytical derivative:

$$h_l = \phi_l(x_l) = x_l \odot \sigma(x_l), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$

$$\phi_l'(x_l) = \sigma(x_l) \odot \Bigl(1 + x_l \odot \bigl(1 - \sigma(x_l)\bigr)\Bigr)$$

(`Tanh` remains available via config strictly for v1.1 ablations.)
- **Output layer ($l = L$):** Linear raw logits $x_L \in \mathbb{R}^{d_L}$ mapped to probabilities via $p = \mathrm{softmax}(x_L)$.

### 2.2 Level 2: The Tri-State Bayesian Elastic Synapse

Every synapse connecting neuron $j$ in layer $l-1$ to neuron $i$ in layer $l$ (and identically every bias $b_{l,i}$) is a tri-state physical entity:

$$\mathcal{S}_{l,ij} = \bigl(W_{l,ij},\; W_{0,l,ij},\; \Lambda_{W,l,ij}\bigr), \qquad \Lambda_{W,l,ij} \in [0, \Lambda_{\max}]$$

- $W_{l,ij} \in \mathbb{R}$: fast synaptic weight responding immediately to local Hebbian forces.
- $W_{0,l,ij} \in \mathbb{R}$: long-term equilibrium anchor.
- $\Lambda_{W,l,ij} \ge 0$: unified Bayesian precision / Hookean stiffness.

**Physical–Bayesian Duality:** The Hookean spring potential

$$u_{l,ij}(W_{l,ij}) = \frac{1}{2}\Lambda_{W,l,ij}\bigl(W_{l,ij} - W_{0,l,ij}\bigr)^2$$

matches (up to an additive constant) the negative log-density of an independent Gaussian prior $\mathcal{N}(W_{0,l,ij}, \Lambda_{W,l,ij}^{-1})$, directly grounding online consolidation in Bayesian Laplace / Kalman updates.

### 2.3 Level 3: The Spring-PC Layer and Phase 2 Extension Hooks

Layer $l$ stores $W_l, W_{0,l}, \Lambda_{W,l} \in \mathbb{R}^{d_l \times d_{l-1}}$ and $b_l, b_{0,l}, \Lambda_{b,l} \in \mathbb{R}^{d_l}$ (all `requires_grad=False`). For a batch of size $B$:

$$\mu_l = h_{l-1} W_l^\top + \mathbf{1}_B b_l^\top \in \mathbb{R}^{B \times d_l}, \qquad \epsilon_l = x_l - \mu_l \in \mathbb{R}^{B \times d_l}$$

Only four scalar trackers $(v_l, t, \bar{e}_{l,\mathrm{fast}}, \hat{e}_{l,\mathrm{peak}})$ are maintained per layer (zero auxiliary parameter matrices). Both `SpringPCLayer` and `RelaxationEngine` expose Phase 2 extension protocols disabled by default in Phase 1: `ActivityRegularizer` ($\lambda_{\mathrm{act}} = 0.0$) and `NeuronMaskHook` (`None`).

### 2.4 Level 4: Topology and Zero-Preserving Input Normalization

The Phase 1 dense topology (`784 -> 256 -> 128 -> 10`, $L = 3$) contains exactly **235,146** learnable parameters (`200,704 + 256` in `L0`, `32,768 + 128` in `L1`, `1,280 + 10` in `L2`).

In MNIST, **80.88%** of pixels are black background (`0`). Standardization maps every background pixel to $h_{0,j} = -0.4242$ ($h_{0,j}^2 = 0.180$), causing background weights to falsely stiffen and inject $-0.4242\,\Delta W_{1,ij}$ interference across Permuted MNIST tasks. Default **zero-preserving normalization** ($x_0 = \text{pixel}/255.0 \in [0, 1]$) preserves $h_{0,j} = 0.0$ strictly on all background pixels.

---

## 3. Mathematical and Physical Formulation

### 3.1 Unified Free Energy Functional

$$F = \underbrace{\frac{1}{2B}\sum_{l=1}^{L}\|x_l - \mu_l\|_F^2 + \frac{\beta_{\mathrm{ce}}}{B}\sum_{n=1}^{B}\mathcal{L}_{\mathrm{CE}}(x_{L,n}, y_n)}_{F_{\mathrm{data}}} + \underbrace{\frac{1}{2}\sum_{l=1}^{L}\Bigl(\langle\Lambda_{W,l}, (W_l - W_{0,l})^{\odot 2}\rangle + \langle\Lambda_{b,l}, (b_l - b_{0,l})^{\odot 2}\rangle\Bigr)}_{U_{\mathrm{spring}}} + \lambda_{\mathrm{act}}\sum_{l=1}^{L-1}\Omega(x_l)$$

with $\beta_{\mathrm{ce}} = 1.0$ and $\lambda_{\mathrm{act}} = 0.0$ throughout Phase 1.

### 3.2 Phase A: Synchronous Relaxation and Zero-Relaxation Exact Inference

Forward initialization sets predictive equilibrium $x_l^{(0)} = \mu_l^{(0)} = \phi_{l-1}(x_{l-1}^{(0)}) W_l^\top + \mathbf{1}_B b_l^\top \implies \epsilon_l^{(0)} = \mathbf{0}$. With weights fixed, activities perform $T_{\mathrm{relax}}$ synchronous per-sample gradient descent steps on $B \cdot F_{\mathrm{data}}$:

$$x_l^{(\tau+1)} = x_l^{(\tau)} + \eta_x \Bigl(-\epsilon_l^{(\tau)} + \bigl(\epsilon_{l+1}^{(\tau)} W_{l+1}\bigr) \odot \phi_l'\bigl(x_l^{(\tau)}\bigr)\Bigr), \qquad l = 1, \dots, L-1$$

$$x_L^{(\tau+1)} = x_L^{(\tau)} + \eta_x \Bigl(-\epsilon_L^{(\tau)} - \beta_{\mathrm{ce}}\bigl(\mathrm{softmax}(x_L^{(\tau)}) - y\bigr)\Bigr)$$

Because $x_0$ and $W_1$ remain clamped throughout Phase A, $\mu_1^{(\tau)} \equiv \mu_1^{(0)}$ is exact and cached across relaxation steps. At test time ($y$ absent), forward initialization achieves $\epsilon_l = 0$ identically ($F_{\mathrm{data}} = 0$), yielding exact zero-relaxation inference.

### 3.3 Phase B: Local Hebbian Forces, Layerwise RMS, and Residual Semi-Implicit Step

Post-relaxation local Hebbian forces are:

$$g_{W,l}^{(t)} = -\nabla_{W_l} F_{\mathrm{data}} = \frac{1}{B}\epsilon_l^\top h_{l-1}, \qquad g_{b,l}^{(t)} = -\nabla_{b_l} F_{\mathrm{data}} = \frac{1}{B}\sum_{n=1}^{B}\epsilon_{l,n}$$

Bias-corrected zero-momentum Layerwise RMS computes a single positive scalar $\tilde{\eta}_{w,l}^{(t)}$ per layer (preserving the exact Free Energy equilibrium $\nabla_{W_l} F = 0$):

$$v_l^{(t)} = \rho_v v_l^{(t-1)} + (1 - \rho_v)\frac{1}{d_l d_{l-1}}\|g_{W,l}^{(t)}\|_F^2, \qquad \hat{v}_l^{(t)} = \frac{v_l^{(t)}}{1 - \rho_v^t}, \qquad \tilde{\eta}_{w,l}^{(t)} = \mathrm{clip}\!\left(\frac{\eta_w}{\sqrt{\hat{v}_l^{(t)}} + \varepsilon_v},\; \eta_{\min},\; \eta_{\max}\right)$$

Weights and biases update via **Residual Semi-Implicit Integration**:

$$\Delta W_l^{(t)} = \frac{\tilde{\eta}_{w,l}^{(t)}\Bigl(g_{W,l}^{(t)} - \Lambda_{W,l}^{(t)} \odot \bigl(W_l^{(t)} - W_{0,l}^{(t)}\bigr)\Bigr)}{1 + \tilde{\eta}_{w,l}^{(t)} \Lambda_{W,l}^{(t)}}, \qquad W_l^{(t+1)} = W_l^{(t)} + \Delta W_l^{(t)}$$

$$\Delta b_l^{(t)} = \frac{\tilde{\eta}_{w,l}^{(t)}\Bigl(g_{b,l}^{(t)} - \Lambda_{b,l}^{(t)} \odot \bigl(b_l^{(t)} - b_{0,l}^{(t)}\bigr)\Bigr)}{1 + \tilde{\eta}_{w,l}^{(t)} \Lambda_{b,l}^{(t)}}, \qquad b_l^{(t+1)} = b_l^{(t)} + \Delta b_l^{(t)}$$

**Proposition 1 (Unconditional Stability):** Rewriting $W^{(t+1)} - W_0^{(t)} = (1 + \tilde{\eta}\Lambda)^{-1}(W^{(t)} - W_0^{(t)}) + \tilde{\eta}(1 + \tilde{\eta}\Lambda)^{-1} g$ shows contraction factor $(1 + \tilde{\eta}\Lambda)^{-1} \in (0, 1]$ for all $\tilde{\eta} > 0, \Lambda \ge 0$, guaranteeing zero oscillation/overshoot as $\Lambda \to \infty$ while recovering unconstrained learning $\Delta W = \tilde{\eta} g$ at $\Lambda = 0$.

### 3.4 Ceiling-Clamped Kalman Consolidation

Given proposed increment $\Delta \Lambda_l^{(t)} \ge 0$:

$$\Lambda_l^{(t+1)} = \min\bigl(\Lambda_{\max},\; \Lambda_l^{(t)} + \Delta \Lambda_l^{(t)}\bigr), \qquad \delta \Lambda_l^{(t)} = \Lambda_l^{(t+1)} - \Lambda_l^{(t)}$$

$$W_{0,l}^{(t+1)} = W_{0,l}^{(t)} + \omega_l^{(t)} \odot \bigl(W_l^{(t+1)} - W_{0,l}^{(t)}\bigr), \qquad \omega_l^{(t)} = \begin{cases} \dfrac{\delta \Lambda_l^{(t)}}{\Lambda_l^{(t)} + \delta \Lambda_l^{(t)}} & \text{if } \Lambda_l^{(t)} + \delta \Lambda_l^{(t)} > 0 \\ 0 & \text{otherwise} \end{cases}$$

(Applied identically to $(b_{0,l}, \Lambda_{b,l})$.)

**Theorem 1 (Zero-Lag Plasticity, Bounded Anchor Drift, and Exact Zero Ceiling Drift):**
1. *Zero-Lag Plasticity:* At $\Lambda^{(t)} = 0$ and $\delta\Lambda^{(t)} > 0$, $\omega^{(t)} = 1$, snapping $W_0^{(t+1)} = W^{(t+1)}$ immediately with zero drag toward initialization.
2. *Bounded Cumulative Drift:* For any synapse reaching stiffness $\Lambda_1 > 0$ under bounded future conflicting forces $|g^{(t)}| \le G$ (quasi-static equilibrium $|W^{(t+1)} - W_0^{(t)}| \le G / \Lambda^{(t)}$), total anchor drift over arbitrary horizon satisfies the exact discrete telescoping bound (without integral approximation):

$$\bigl|\Delta W_0^{\mathrm{total}}\bigr| \le G \sum_{t} \frac{\delta \Lambda^{(t)}}{\Lambda^{(t)}\Lambda^{(t+1)}} = G \sum_{t}\left(\frac{1}{\Lambda^{(t)}} - \frac{1}{\Lambda^{(t+1)}}\right) = G\left(\frac{1}{\Lambda_1} - \frac{1}{\Lambda_{\max}}\right) < \frac{G}{\Lambda_1}$$

3. *Exact Zero Ceiling Drift:* Once $\Lambda^{(t)} = \Lambda_{\max}$, $\delta \Lambda^{(t)} = 0 \implies \omega^{(t)} = 0 \implies W_0^{(t+1)} - W_0^{(t)} = 0.0$ identically.

### 3.5 Maturity Gate, Noise-Floor Z-Score Brake, and Pluggable Importance Strategies

**Decaying-Peak Maturity Gate ($G^{\mathrm{mat}}$):** With $e_l^{(t)} = \frac{1}{B d_l}\|\epsilon_l^{(t)}\|_F^2$, cold-start initialization sets $\bar{e}_{l,\mathrm{fast}}^{(1)} = \hat{e}_{l,\mathrm{peak}}^{(1)} = e_l^{(1)} \implies G_l^{\mathrm{mat}}(1) = 0$ strictly. For $t \ge 2$:

$$\bar{e}_{l,\mathrm{fast}}^{(t)} = (1 - \lambda_f)\bar{e}_{l,\mathrm{fast}}^{(t-1)} + \lambda_f e_l^{(t)}, \qquad \hat{e}_{l,\mathrm{peak}}^{(t)} = \max\bigl(\bar{e}_{l,\mathrm{fast}}^{(t)},\; (1 - \lambda_p)\hat{e}_{l,\mathrm{peak}}^{(t-1)}\bigr)$$

$$G_l^{\mathrm{mat}}(t) = \max\!\left(0,\; 1 - \frac{\bar{e}_{l,\mathrm{fast}}^{(t)}}{\tau_m \hat{e}_{l,\mathrm{peak}}^{(t)} + \varepsilon}\right) \in [0, 1]$$

**Noise-Floor Stabilized Z-Score + Dynamic Capacity Brake:**

$$\sigma_{\mathrm{eff}}(S) = \max\bigl(\mathrm{std}(S),\; \kappa_{\mathrm{floor}}\cdot\mathrm{mean}(S) + \varepsilon\bigr), \quad Z_l^{(t)} = \frac{S_l^{(t)} - \mathrm{mean}(S_l^{(t)})}{\sigma_{\mathrm{eff}}(S_l^{(t)})}, \quad \tau_{z,l}^{\mathrm{eff}} = \tau_{z,0} + c_\tau\frac{\mathrm{mean}(\Lambda_l^{(t)})}{\Lambda_{\max}}$$

$$\hat{S}_l^{(t)} = \tanh\bigl(\mathrm{ReLU}(Z_l^{(t)} - \tau_{z,l}^{\mathrm{eff}})\bigr) \in [0, 1], \qquad \Delta\Lambda_l^{(t)} = \eta_\Lambda \cdot G_l^{\mathrm{mat}}(t) \cdot \hat{S}_l^{(t)}$$

**Four Pluggable Local Importance Strategies:**
1. **`local_curvature` (Exact 2-Layer Gauss–Newton, v2.0 Primary):**
   - Hidden layers ($l < L$), using local outgoing squared column norms $c_{l,i} = \|W_{l+1, :, i}\|_2^2$:

$$S_{W,l}^{(t)} = \frac{1}{B}\Bigl(\bigl(\phi_l'(x_l)^{\odot 2}\bigr) \odot (\mathbf{1}_B c_l^\top)\Bigr)^\top\bigl(h_{l-1}^{\odot 2}\bigr), \qquad S_{b,l}^{(t)} = \frac{1}{B}\sum_{n=1}^{B}\bigl(\phi_l'(x_{l,n})^{\odot 2}\bigr) \odot c_l$$

   - Output layer ($l = L$), exact Cross-Entropy Hessian diagonal ($p = \mathrm{softmax}(x_L)$):

$$S_{W,L}^{(t)} = \frac{\beta_{\mathrm{ce}}}{B}\bigl(p \odot (1 - p)\bigr)^\top\bigl(h_{L-1}^{\odot 2}\bigr), \qquad S_{b,L}^{(t)} = \frac{\beta_{\mathrm{ce}}}{B}\sum_{n=1}^{B} p_n \odot (1 - p_n)$$

2. **`hookean_work` (Dimensionally-Matched Coherent Mechanical Work, $\rho_w^2$ on $\mathcal{W}_l$ vs. $\rho_w$ on $\Delta\bar{W}_l, P_l$):**

$$\mathcal{W}_l^{(t)} = \rho_w^2 \mathcal{W}_l^{(t-1)} + \max\bigl(0,\; g_{W,l}^{(t)} \odot \Delta W_l^{(t)}\bigr), \quad \Delta\bar{W}_l^{(t)} = \rho_w \Delta\bar{W}_l^{(t-1)} + \Delta W_l^{(t)}, \quad P_l^{(t)} = \rho_w P_l^{(t-1)} + |\Delta W_l^{(t)}|$$

$$C_l^{(t)} = \left(\frac{|\Delta\bar{W}_l^{(t)}|}{P_l^{(t)} + \varepsilon}\right)^2, \qquad S_{W,l}^{(t)} = C_l^{(t)} \odot \frac{\mathcal{W}_l^{(t)}}{(\Delta\bar{W}_l^{(t)})^{\odot 2} + \xi}$$

3. **`local_ewc_fisher`:** $S_{W,l}^{(t)} = \frac{1}{B}(\epsilon_l^{\odot 2})^\top (h_{l-1}^{\odot 2})$, $S_{b,l}^{(t)} = \frac{1}{B}\sum_n \epsilon_{l,n}^{\odot 2}$.
4. **`v11_participation`:** $S_{W,l}^{(t)} = \frac{1}{B}|x_l|^\top |h_{l-1}|$, $S_{b,l}^{(t)} = \frac{1}{B}\sum_n |x_{l,n}|$.

---

## 4. Verification Suite and Transparent Engineering Calibration Audit

### 4.1 23/23 Automated Invariants and PC-vs-BP Alignment

- **Static & Runtime Gates:** `ruff check src tests scripts` (0 errors), `mypy src` (strict mode, 0 errors across 33 source files), `pytest -v` (**23/23 passed**). AST inspection enforces zero `.backward`, `autograd`, `torch.optim`, or `requires_grad=True` in `core/`, `plasticity/`, and `experiments/`, and isolates `diagnostics/gradient_alignment.py`.
- **Offline PC-vs-BP Alignment Oracle ($T_{\mathrm{relax}} = 15, \eta_x = 0.05, \beta_{\mathrm{ce}} = 1.0$, 128-sample MNIST batch):**
  - `L0`: weight cosine **`0.9973`** (bias `0.9973`)
  - `L1`: weight cosine **`0.9959`** (bias `0.9950`)
  - `L2`: weight cosine **`0.9985`** (bias `0.9994`)
  - CLI validation minimum layer cosine: **`0.9943`** (gate `>= 0.85`).

### 4.2 Calibration Audit (Full Transparency)

1. **Layerwise RMS Scale-Equalization Bounds (Milestone 2):** Under provisional clipping `eta_max = 5.0 * eta_w = 0.025`, all 3 layers saturated at `0.025` because natural force RMS spans two orders of magnitude (`L0 ≈ 3.88e-5`, `L1 ≈ 2.34e-4`, `L2 ≈ 3.62e-3`), capping Model A at `82.91%`. Calibrating to `eta_w = 0.002, eta_min = 0.0002, eta_max = 100.0` allowed Layerwise RMS to equalize effective step sizes (`etas ≈ [100.0, 27.8, 0.86]`), lifting single-task Model A accuracy smoothly to **`97.77%`** (`+5.14%` above v1.1's `92.63%`).
2. **Model D (`OracleBoundaryEWCPolicy`) 12-Point Calibration Sweep (Step 5.0):** To make Model D a genuinely strong academic Oracle-EWC baseline (instead of over-stiffened at `ewc_lambda = 15.0`, where `L2` dropped to `1.0%` flexible and accuracy to `58.67%`), we swept `ewc_lambda` across 12 logarithmic values on 5-Task Permuted MNIST (`seed = 42`, logged in `outputs/model_d_calibration.json`):

| `ewc_lambda` | Peak Plasticity (%) | Acc T1 Final (%) | Final Avg Acc (%) | BWT (%) | Per-Task Peaks `[T1..T5]` |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0002` | 95.68 | 95.43 | 93.38 | -2.89 | `[97.77, 96.11, 95.62, 94.75, 94.17]` |
| **`0.0005` ★** | **94.98** | **96.20** | **93.47** | **-1.89** | **`[97.77, 96.84, 94.41, 93.58, 92.29]`** |
| `0.001` | 93.70 | 95.63 | 91.60 | -2.63 | `[97.77, 96.73, 94.82, 89.40, 89.77]` |
| `0.005` | 91.24 | 96.68 | 89.74 | -1.87 | `[97.77, 96.01, 93.46, 83.94, 85.00]` |
| `0.01` | 90.03 | 95.57 | 87.89 | -2.69 | `[97.77, 95.95, 91.72, 88.02, 76.71]` |
| `0.02` | 86.69 | 97.18 | 85.73 | -1.19 | `[97.77, 95.44, 90.23, 79.54, 70.46]` |
| `0.05` | 84.30 | 97.53 | 83.25 | -1.32 | `[97.77, 94.87, 89.01, 76.85, 63.01]` |
| `0.10` | 80.97 | 97.64 | 80.14 | -1.05 | `[97.77, 94.54, 85.91, 73.96, 52.69]` |
| `0.25` | 73.16 | 97.62 | 73.07 | -0.12 | `[97.77, 94.38, 82.74, 63.41, 27.52]` |
| `0.50` | 69.32 | 97.72 | 69.51 | +0.24 | `[97.77, 93.94, 80.82, 54.97, 19.10]` |
| `1.00` | 66.53 | 97.76 | 66.55 | +0.03 | `[97.77, 93.31, 78.20, 48.82, 14.54]` |
| `2.00` | 63.30 | 97.76 | 63.28 | -0.02 | `[97.77, 92.70, 74.90, 38.82, 12.29]` |

![Model D Calibration Sweep](figures/model_d_calibration.png)

3. **Model C Frozen Hyperparameters:** Every Model C plasticity parameter remained **100% frozen** at its initial SSOT Table 4 defaults (`Lambda_max = 100.0`, `eta_Lambda = 0.5`, `lambda_f = 0.05`, `lambda_p = 0.0005`, `tau_m = 0.70`, `tau_z0 = 1.0`, `c_tau = 1.5`, `kappa_floor = 0.15`) across all Milestone 5 benchmarks with zero post-hoc tuning.

---

## 5. Experimental Protocol and Empirical Results (`seeds = [42, 123, 456]`)

All multi-seed runs compare Models **A** (Pure PC baseline, $\Lambda = 0$), **C** (Task-Boundary-Free Spring-PC v2.0), **B** (Matched-Budget Uniform Control sharing Model C's exact per-layer epoch-end mean precision and identical Kalman law), and **D** (Calibrated Oracle-Boundary Local EWC, $\lambda_{\mathrm{ewc}} = 0.0005$).

### 5.1 Benchmark 1 — 5-Task Split-MNIST

Trained with **unmasked 10-way softmax** (zero task IDs during training). Primary metrics report **Task-Incremental** accuracy (masked logits at test time); secondary diagnostic logs **Unmasked Class-IL** accuracy.

| Model | T1 Peak (%) | Peak Plasticity (%) | Acc T1 Final (%) | Final Avg Acc (%) | BWT (%) | Class-IL Final (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` | 99.92 ± 0.05 | 98.64 ± 0.64 | 44.33 ± 18.62 | 65.65 ± 1.54 | -41.23 ± 1.93 | 19.60 ± 0.19 |
| **`Model_C_local_curvature`** | **99.92 ± 0.05** | **99.49 ± 0.09** | **99.48 ± 0.08** | **96.84 ± 1.35** | **-3.31 ± 1.66** | 20.20 ± 0.78 |
| `Model_B_UniformControl` | 99.94 ± 0.03 | 62.02 ± 2.19 | 99.92 ± 0.03 | 60.13 ± 2.61 | -2.36 ± 0.70 | 19.98 ± 0.01 |
| `Model_D_OracleEWC` (`0.0005`) | 99.92 ± 0.05 | 97.20 ± 1.74 | 99.75 ± 0.17 | 96.10 ± 2.27 | -1.38 ± 0.67 | 19.27 ± 1.17 |

- **Paired `Model C - Model A`:** **`+31.19 ± 2.77%`** ($t = 19.48, \mathrm{df} = 2$). Model C also **outperforms calibrated Oracle-EWC (Model D)** by `+0.74%` (`96.84%` vs. `96.10%`) with tighter variance and `+2.29%` higher peak plasticity.
- **`G_mat` Maturity Gate Verification (~94 batches/epoch):** Confirmed clean shock closure upon new task entry (epoch-1 means `0.42–0.71`) and rapid consolidation opening by epoch 5 (`0.77–0.999`). Final flexibility: `L0 = 75.1 ± 0.4%`, `L1 = 83.3 ± 2.4%`, `L2 = 75.9 ± 2.1%`; exact `0.000000` ceiling drift.

![5-Task Split-MNIST Accuracy Curves](figures/split5_accuracy.png)
![5-Task Split-MNIST Forgetting Comparison](figures/split5_forgetting.png)
![5-Task Split-MNIST Lambda Evolution](figures/split5_lambda.png)

### 5.2 Benchmark 2 — 10-Task Permuted MNIST

| Model | T1 Peak (%) | Peak Plasticity (%) | Acc T1 Final (%) | Final Avg Acc (%) | BWT (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Model_A_Baseline` | 97.64 ± 0.33 | 95.29 ± 0.62 | 13.43 ± 1.56 | 32.70 ± 6.79 | -69.55 ± 6.87 |
| **`Model_C_local_curvature`** | **97.74 ± 0.04** | **96.43 ± 0.40** | **64.21 ± 1.02** | **65.33 ± 4.53** | **-34.55 ± 5.38** |
| `Model_B_UniformControl` | 96.22 ± 0.26 | 18.68 ± 0.57 | 96.22 ± 0.25 | 18.64 ± 0.58 | -0.04 ± 0.03 |
| `Model_D_OracleEWC` (`0.0005`) | 97.64 ± 0.33 | 89.87 ± 1.14 | 83.26 ± 3.54 | 70.79 ± 1.39 | -21.20 ± 0.41 |

**Model C Per-Layer Precision & Drift Telemetry (End of Task 10):**

| Layer | Mean `Lambda_W` | Flexible (`< 5%`) | Stiff (`> 80%`) | Ceiling (`= 100`) | Stiff `|W - W0|` | Stiff `W0` Drift | Ceiling `W0` Drift |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | 51.76 ± 0.24 | 35.9 ± 0.2% | 46.2 ± 0.4% | 43.9 ± 0.5% | `0.00000 ± 0.00000` | `0.000000 ± 0.000000` | **`0.000000 ± 0.000000`** |
| `L1` | 23.27 ± 1.91 | 70.5 ± 2.3% | 20.7 ± 1.7% | 19.8 ± 1.7% | `0.00000 ± 0.00000` | `0.000000 ± 0.000000` | **`0.000000 ± 0.000000`** |
| `L2` | 43.64 ± 0.44 | **35.3 ± 0.8%** | 35.3 ± 0.3% | 32.9 ± 0.0% | `0.00008 ± 0.00000` | `0.000000 ± 0.000000` | **`0.000000 ± 0.000000`** |

- **Paired `Model C - Model A`:** **`+32.64 ± 6.23%`** ($t = 9.07, \mathrm{df} = 2$) — doubling Model A (`65.33%` vs. `32.70%`), lifting `Acc_T1_final` by `+50.78%`, and beating Model A in `Peak_Plasticity` (`96.43%` vs. `95.29%`).
- **vs. Matched-Budget Model B:** `+46.69%` final accuracy and `+77.75%` peak plasticity under bit-identical layer mean budgets.
- **vs. Calibrated Oracle-EWC Model D:** Within `5.46%` of boundary-aware EWC (`65.33%` vs. `70.79%`) with `+6.56%` higher peak plasticity.

![10-Task Permuted MNIST Accuracy Curves](figures/perm10_accuracy.png)
![10-Task Permuted MNIST Forgetting Comparison](figures/perm10_forgetting.png)
![10-Task Permuted MNIST Lambda Evolution](figures/perm10_lambda.png)

### 5.3 Benchmark 3 — Importance Strategy Ablation (10-Task Permuted MNIST)

| Strategy (`Model C`) | Peak Plasticity (%) | Acc T1 Final (%) | Final Avg Acc (%) | BWT (%) | L0 / L1 / L2 Flex (%) | Ceiling Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`local_curvature` (v2.0 Primary)** | **96.43 ± 0.40** | 64.21 ± 1.02 | **65.33 ± 4.53** | -34.55 ± 5.38 | `35.9 / 70.5 / 35.3` | **`0.000000`** |
| `v11_participation` (v1.1 Ref.) | 95.97 ± 0.07 | 62.60 ± 9.55 | 58.39 ± 3.25 | -41.76 ± 3.57 | `28.0 / 52.7 / 48.8` | `0.000000` |
| `hookean_work` (Coherent Work) | 60.92 ± 10.49 | 92.41 ± 0.38 | 47.46 ± 5.80 | -14.95 ± 5.54 | `99.9 / 10.4 / 4.5` | `0.000000` |
| `local_ewc_fisher` (Empirical Fisher) | 74.59 ± 3.24 | 76.56 ± 4.01 | 44.33 ± 5.30 | -33.62 ± 2.35 | `27.4 / 47.2 / 31.1` | `0.000000` |

- `local_curvature` ranks #1 on both `Final_Avg_Acc` (`65.33%`) and `Peak_Plasticity` (`96.43%`), reproducing bit-exact results from Benchmark 2 and outperforming `v11_participation` by **`+6.94%`** with **`9.4×` lower** Task-1 retention standard deviation (`~88×` lower variance).
- `hookean_work` collapses `L2` flexibility to `4.5 ± 0.9%` (while `L0` stays `99.9%` flexible) due to raw force-scale asymmetry across layers.
- `local_ewc_fisher` degrades to `44.33%` because $\epsilon_l \to 0$ precisely when $G^{\mathrm{mat}}$ opens, drowning decision-boundary signal in residual noise.

![Ablation Accuracy Curves](figures/ablation_accuracy.png)
![Ablation Forgetting Comparison](figures/ablation_forgetting.png)
![Ablation Lambda Evolution](figures/ablation_lambda.png)

### 5.4 Phase 1 Scientific Exit Gates Scorecard (5/5 PASSED)

| Exit Gate | Criterion | Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **1. Absolute Performance Barrier** | Model C > Model A statistically on both benchmarks | Permuted-10: `+32.64 ± 6.23%` ($t=9.07$); Split-5: `+31.19 ± 2.77%` ($t=19.48$) | **PASS** |
| **2. Zero Plasticity Tax** | T1 peak gap `<= 0.5%` vs. A; A peak `> 92.63%` | Permuted-10 gap: `+0.10%` (A `97.64%`); Split-5 gap: `+0.00%` | **PASS** |
| **3. Uniform Control Dominance** | Model C >> Model B in `Final_Avg_Acc` & `Peak_Plasticity` | Permuted-10: `+46.69%` / `+77.75%`; Split-5: `+36.71%` / `+37.47%` | **PASS** |
| **4. Oracle Ceiling Gap** | Document gap vs. calibrated Model D (`0.0005`) | Permuted-10: `-5.46%` (`+6.56%` peak); Split-5: **`+0.74%`** (`+2.29%` peak) | **PASS** |
| **5. Capacity & Anchor Stability** | `L2` flex `>= 15%` after 10 tasks; exact `0.0` ceiling drift | `L2` flex = **`35.3 ± 0.8%`** (`2.35×` gate); ceiling drift = **`0.000000`** | **PASS** |

### 5.5 Computational and Memory Footprint Analysis

- **Model Tri-State Parameter Memory:** Exactly **`2.69 MB`** (`235,146` parameters × 3 tensors `(W, W0, Lambda)` × 4 bytes in `float32`), uniform across Models A/B/C/D with zero auxiliary optimizer matrices.
- **Process RSS Peak:** `869.5 ± 100.3 MB` (Split-5) and `3,486.7 ± 822.4 MB` (Permuted-10), dominated by pre-materialized in-memory MNIST task tensors (`10 × 70,000 × 784` floats) rather than model state.
- **CPU Wall-Clock Runtime (14 logical cores, PyTorch CPU):** Model C averaged `3.33 ± 1.38 s/ep` (`83.9 s/seed`) on Split-5 and `17.87 ± 7.08 s/ep` (`898.3 s/seed`) on Permuted-10 (vs. `2.47 s/ep` and `13.12 s/ep` for Model A).

---

## 6. Scientific Discussion: Quantitative Proof of Dense Forward Interference and Limitations

### 6.1 Dense Forward Interference Proof

Across 10 sequential Permuted MNIST tasks, Model C maintains **exact `0.000000` ceiling anchor drift** and **`<= 0.00008` stiff weight displacement**, yet still exhibits `-34.55 ± 5.38%` BWT. Because stiff synapses do not drift, residual forgetting cannot be caused by spring-lock failure. Rather, it quantifies **Dense Forward Interference**: in a purely dense network ($\lambda_{\mathrm{act}} = 0$), the `35.3%–70.5%` flexible synapses updated for later tasks project nonzero additive currents into the same shared dense hidden units required by Task 1. Isolating this effect quantitatively validates the Phase 1 architectural decision and motivates Phase 2 sparse pathway isolation.

### 6.2 Limitations and Threats to Validity

1. **Dataset Scale:** Phase 1 evaluates dense MLPs on MNIST-scale benchmarks; scaling to convolutional/natural-image tasks (CIFAR-100) and language streams remains future work.
2. **Seed Count:** Results aggregate 3 seeds (`[42, 123, 456]`); while paired effect sizes vs. Model A are highly robust ($t = 9.07$ and $t = 19.48$), 5+ seeds would further refine 10-task variance estimates.
3. **Unmasked Class-IL Without Replay:** Pure synaptic regularization cannot eliminate single-head output recency bias on unmasked Split-MNIST Class-IL (`~20%` across all models), motivating Local Generative Replay in Phase 2.
4. **CPU Relaxation Cost:** `T_relax = 15` sequential relaxation steps add inner-loop matmul latency on CPU compared to single-pass backprop.
5. **Dense Capacity Ceiling:** Dense layers fundamentally cap non-interfering task count even with an effective capacity brake (`L2 = 35.3%` flexible at Task 10).

---

## 7. Roadmap to Phases 2 and 3

- **Phase 2 (`Spring-PC v3.0`: Smooth Homeostatic Sparsity, Dormant Neurons & Zero-Shock Local Imprinting):** Plug smooth $C^1$ homeostatic sparse activation (`H-SpAct`) with conservative neuron rigidity and constant-$k$ homeostasis directly into `ActivationFn` — explicitly avoiding naive proximal $L_1$ activity penalties on $x_l$, which induce a ghost weight-decay bias through $\epsilon_l = x_l - \mu_l$. Pair this with active-subspace normalization, triple-guard dormant neuron awakening, and Zero-Shock Local Imprinting via `NeuronMaskHook` (zero refactoring of `core/`), evaluated on iso-parameter 5-Task Split-MNIST, 5-Task Split-FashionMNIST, and 10-Task Permuted MNIST.
- **Phase 2.5 (Sequential Micro-Validation):** Validate Incremental Predictive Coding (`iPC`) on character-level next-token prediction to confirm error propagation across temporal context.
- **Phase 3 (Language Scaling & Asymmetric Memory Compression):** Build `iPC`-compatible context blocks ($T_{\mathrm{relax}} \approx 1\text{--}2$), stabilize deep hierarchies, and compress tri-state synapses via asymmetric mixed precision (`fp16/uint8`).

---

## References

1. R. P. N. Rao and D. H. Ballard. "Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects." *Nature Neuroscience*, 2(1):79–87, 1999.
2. J. C. R. Whittington and R. Bogacz. "An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity." *Neural Computation*, 29(5):1229–1262, 2017.
3. B. Millidge, A. Tschantz, and C. L. Buckley. "Predictive coding approximates backprop along arbitrary computation graphs." *Neural Computation*, 34(6):1329–1368, 2022.
4. J. Kirkpatrick, R. Pascanu, N. Rabinowitz, J. Veness, G. Desjardins, A. A. Rusu, K. Milan, J. Quan, T. Ramalho, A. Grabska-Barwinska, D. Hassabis, C. Clopath, D. Kumaran, and R. Hadsell. "Overcoming catastrophic forgetting in neural networks." *Proceedings of the National Academy of Sciences (PNAS)*, 114(13):3521–3526, 2017.
5. F. Zenke, B. Poole, and S. Ganguli. "Continual learning through synaptic intelligence." *Proceedings of the 34th International Conference on Machine Learning (ICML)*, pp. 3987–3995, 2017.
6. R. Aljundi, F. Babiloni, M. Elhoseiny, M. Rohrbach, and T. Tuytelaars. "Memory aware synapses: Learning what (not) to forget." *Proceedings of the European Conference on Computer Vision (ECCV)*, pp. 139–154, 2018.
