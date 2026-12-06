"""Shared pytest fixtures and repository-wide AST zero-autograd scanner."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_ROOT: Path = REPO_ROOT / "src" / "spring_pc"
CONFIGS_ROOT: Path = REPO_ROOT / "configs"
OLD_REPO_ROOT: Path = REPO_ROOT.parent / "spring_pc_v2"

FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "torch.autograd",
    "torch.optim",
)
FORBIDDEN_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "backward",
        "requires_grad_",
        "enable_grad",
        "autograd",
    }
)
FORBIDDEN_NAMES: frozenset[str] = frozenset({"Parameter", "Module"})


def scan_file_for_autograd(path: Path) -> list[str]:
    """Parse ``path`` with ``ast`` and report any autograd / torch.optim violations."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES):
                    violations.append(f"{path.name}:{node.lineno}: forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES):
                violations.append(f"{path.name}:{node.lineno}: forbidden from-import {mod}")
            if mod == "torch.nn":
                for alias in node.names:
                    if alias.name in FORBIDDEN_NAMES:
                        violations.append(
                            f"{path.name}:{node.lineno}: forbidden torch.nn.{alias.name}"
                        )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_CALLS:
                violations.append(f"{path.name}:{node.lineno}: forbidden attribute .{node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "nn" and node.attr in (
                "Module",
                "Parameter",
            ):
                violations.append(f"{path.name}:{node.lineno}: forbidden nn.{node.attr}")
        elif (
            isinstance(node, ast.keyword)
            and node.arg == "requires_grad"
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            violations.append(f"{path.name}:{node.lineno}: requires_grad=True")
    return violations


def scan_package_for_autograd(
    pkg_root: Path = SRC_ROOT, *, exclude_dirs: frozenset[str] = frozenset({"diagnostics"})
) -> list[str]:
    """Scan every non-excluded ``.py`` file under ``pkg_root`` for autograd violations."""
    all_violations: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel_parts = py_file.relative_to(pkg_root).parts
        if any(part in exclude_dirs for part in rel_parts):
            continue
        all_violations.extend(scan_file_for_autograd(py_file))
    return all_violations


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def src_root() -> Path:
    return SRC_ROOT


@pytest.fixture(scope="session")
def configs_root() -> Path:
    return CONFIGS_ROOT
