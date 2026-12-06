"""Core architectural invariants: zero-autograd AST audit, activations, seeding, backends."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import spring_pc
from spring_pc.ablations.activations import HSpActActivation, SymSpActActivation
from spring_pc.backends import EagerBackend, get_backend
from spring_pc.utils.seeding import make_generator, seed_everything
from spring_pc.vision.activations import LinearActivation, SiLUActivation, TanhActivation
from tests.conftest import SRC_ROOT, scan_package_for_autograd


def test_ast_zero_autograd_across_entire_package() -> None:
    """Zero autograd/torch.optim/nn.Module anywhere in src/spring_pc except diagnostics/."""
    violations = scan_package_for_autograd(SRC_ROOT, exclude_dirs=frozenset({"diagnostics"}))
    assert violations == [], "Autograd/optim violations found:\n" + "\n".join(violations)


def test_no_diagnostics_imports_in_core_packages() -> None:
    """Core runtime modules must never import spring_pc.diagnostics."""
    excluded = {"diagnostics", "benchmarks", "cli.py"}
    leaks: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT)
        if rel.parts[0] in excluded:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "diagnostics" in node.module:
                leaks.append(f"{rel}:{node.lineno}: {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "diagnostics" in alias.name:
                        leaks.append(f"{rel}:{node.lineno}: {alias.name}")
    assert leaks == [], f"Diagnostics import leak: {leaks}"


@pytest.mark.parametrize("act_cls", [LinearActivation, SiLUActivation, TanhActivation])
def test_activations_exact_derivatives_finite_difference(
    act_cls: type[LinearActivation] | type[SiLUActivation] | type[TanhActivation],
) -> None:
    act = act_cls()
    x = torch.linspace(-3.0, 3.0, 61, dtype=torch.float64)
    eps = 1e-6
    fd = (act.forward(x + eps) - act.forward(x - eps)) / (2.0 * eps)
    ana = act.deriv(x)
    assert torch.allclose(ana, fd, atol=1e-5, rtol=1e-5)


def test_quarantined_spact_activations_c1_derivative_and_lock() -> None:
    """HSpAct & SymSpAct preserve exact C1 smoothness and hard theta lock."""
    hsp = HSpActActivation(num_units=8, kappa=2.0, init_theta=0.4, eta_theta=0.1)
    sym = SymSpActActivation(num_units=8, kappa=2.0, init_theta=0.4, eta_theta=0.1)

    for act in (hsp, sym):
        z = torch.linspace(-2.5, 2.5, 40, dtype=torch.float32).unsqueeze(1).expand(40, 8)
        eps = 1e-4
        fd = (act.forward(z + eps) - act.forward(z - eps)) / (2.0 * eps)
        ana = act.deriv(z)
        assert torch.allclose(ana, fd, atol=2e-3)

    # Lock half of thresholds via stiffness rigidity and confirm zero drift
    hsp.theta.fill_(0.5)
    before = hsp.theta.clone()
    rig = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    hsp.update_thresholds(torch.ones((16, 8)), rigidity=rig)
    assert torch.allclose(hsp.theta[:4], before[:4], atol=0.0)


def test_seeding_determinism_and_tf32_disabled() -> None:
    seed_everything(42)
    a = torch.randn(16, 16, generator=make_generator(42))
    seed_everything(42)
    b = torch.randn(16, 16, generator=make_generator(42))
    assert torch.equal(a, b)
    if torch.cuda.is_available():
        assert torch.backends.cuda.matmul.allow_tf32 is False


def test_backend_registry_protocol_and_unknown_error() -> None:
    backend = get_backend("eager")
    assert isinstance(backend, EagerBackend)
    assert backend.name == "eager"
    with pytest.raises(KeyError, match="not registered"):
        get_backend("nonexistent_backend")


def test_public_api_exports_and_version(src_root: Path) -> None:
    assert spring_pc.__version__ == "4.0.0"
    assert Path(spring_pc.__file__).resolve().parent == src_root.resolve()
    for sym in (
        "SpringPCVision",
        "SpringPCSeqLM",
        "TriStateParam",
        "CompressedTriStateTensor",
        "CharTokenizer",
        "Tokenizer",
        "get_backend",
    ):
        assert hasattr(spring_pc, sym)
