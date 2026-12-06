# Spring-PC Unified Architecture & Phase 4 Extension Seams

`spring-pc` unifies the entire Phase 1 (`v2.0`), Phase 2 (`v3.0`), Phase 3 (`v4.0`), and GPU Speed Acceleration (`Stage 2 / 2.1`) codebase into a single modular package with **zero code duplication** across vision MLPs and causal Transformer language models.

---

## 1. Five Core Unifications

1. **Unified Synaptic Core (`src/spring_pc/synapse/` + `src/spring_pc/backends/`):**
   - `TriStateParam` supports both full-precision `fp32` (`12.0 B/param`) and native compressed `CompressedTriStateTensor` (`5.0 B/param`: `fp16` `W`/`W0` with IEEE-754 unbiased stochastic rounding + `Log-uint8` `Lambda_q` with Fix `#23` monotonic stochastic rounding) behind a single API — so Vision MLPs can also run at `5.0 B/param`.
   - `LayerwiseRMS` provides both scalar CPU/eager and zero-sync GPU tensor-state adaptive step scaling with Active-Dendritic effective-denominator normalization.
   - All low-level elastic and normalization math dispatches through the `SpringBackend` protocol (`backends/base.py`).

2. **Unified Plasticity Engine (`src/spring_pc/plasticity/`):**
   - `DecayingPeakMaturityGate` (`G_mat`), `NoiseFloorZScoreBrake` (positive-support max-norm Z-score + capacity brake), `AdaptiveKalmanPolicy`, `PurePCPolicy`, and `OracleEWCPolicy` are shared identically across Vision and Causal LM models.

3. **Unified Dendritic & Neurogenesis Engine (`src/spring_pc/dendritic/`):**
   - `DendriticGateBank`, `BlackoutNeurogenesisController`, `ImprintStrategy` (`VisionSomaticImprint`, `FFNImprint`, `ReadoutBiasImprint`), `compute_conservative_rigidity` (Active-RF top-$k_{\text{in}}$), and `CausalBigramContextSignature` eliminate all duplication between vision hidden layers, Transformer `Dendritic-FFN`, and `DendriticReadoutBias`.

4. **Composable Dataclass Configs & Canonical Presets (`src/spring_pc/config/`):**
   - Modular nested configs (`ElasticPlasticityConfig`, `DendriticConfig`, `VisionArchConfig`, `TransformerArchConfig`, `IPCConfig`, `ReadoutConfig`) with clean one-line constructors:
     - `SpringPCVision.from_preset("v2_dense" | "v3_topk" | "v3_dendritic")`
     - `SpringPCSeqLM.from_preset("v4_ipc_compressed" | "v4_dense" | "v4_continual")`

5. **Strictly Isolated Diagnostics (`src/spring_pc/diagnostics/`):**
   - All offline `autograd` / `torch.optim.AdamW` reference twins (`BackpropSeqLM`, `BackpropLMTrainer`, PC-vs-BP cosine alignment) live exclusively in `diagnostics/` and are never imported by core training modules. Automated AST scans enforce `0` violations across `src/spring_pc/`.

---

## 2. Explicit Phase 4 Scaling Seams

| Seam | Location | Purpose for Phase 4 Scaling |
| :--- | :--- | :--- |
| `SpringBackend` | `src/spring_pc/backends/base.py` | Drop-in custom CUDA/Triton/FP8/multi-GPU kernels (`register_backend`). |
| `Tokenizer` | `src/spring_pc/lm/tokenizer.py` | Swap `CharTokenizer` for BPE/SentencePiece subword tokenizers without touching `SpringPCSeqLM`. |
| `ImprintStrategy` | `src/spring_pc/dendritic/imprinting.py` | Plug in custom zero-shock neurogenesis initialization for MoE / attention-head growth. |
| `PlasticityPolicy` | `src/spring_pc/plasticity/policies.py` | Plug in new local precision estimators or neuromodulatory gates. |
| `LMSubBlock` | `src/spring_pc/lm/ipc.py` | Extend `GaussSeidelIPCEngine` to RoPE, GQA, SwiGLU, or state-space subblocks. |
