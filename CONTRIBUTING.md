# Contributing to Spring-PC

Thank you for your interest in contributing to **Spring-PC**! To keep the codebase scientifically rigorous, modular, and strictly free of hidden global backpropagation, please follow the standards below.

---

## Core Non-Negotiable Invariants

1. **Zero `autograd` / Zero `torch.optim` in Core Code:**
   - Every file under `src/spring_pc/` **except** `src/spring_pc/diagnostics/` is automatically AST-scanned by `tests/test_core_invariants.py` and `tests/test_backends_acceleration.py`.
   - Never import `torch.optim`, call `.backward()`, call `torch.autograd.grad`, or set `requires_grad=True` outside `src/spring_pc/diagnostics/`.
2. **Bit-Exact `eager` Preservation:**
   - New speed optimizations must live behind the `SpringBackend` seam (`src/spring_pc/backends/`) without altering `EagerBackend`'s mathematical behavior.
3. **Exact Zero-Drift Guarantees:**
   - Ceiling-frozen synapses (`q == 255` / `Lambda >= Lambda_max`) and committed dendritic prototypes (`keys`, `adaptive_tau`) must maintain exact `0.000000` drift across adversarial updates.
4. **Strict Hardware Precision Discipline:**
   - GPU benchmarks must keep `allow_tf32 = False` for both matmul and cuDNN to preserve exact `fp32` reproducibility.

---

## Extension Seams (Phase 4 Ready)

- **Compute Backends:** Implement `SpringBackend` in `src/spring_pc/backends/` and register via `register_backend(...)`.
- **Plasticity Policies:** Implement `PlasticityPolicy` in `src/spring_pc/plasticity/`.
- **Neurogenesis Imprinting:** Implement `ImprintStrategy` in `src/spring_pc/dendritic/imprinting.py`.
- **Tokenizers (BPE / Subword):** Implement `Tokenizer` in `src/spring_pc/lm/tokenizer.py`.

---

## Local Verification Gate

Before opening a pull request, ensure all checks pass cleanly:

```bash
pip install -e ".[dev]"
ruff check src tests examples
mypy src tests
pytest -q
```
