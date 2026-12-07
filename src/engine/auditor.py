"""Static AST & Dynamic Prefix-Truncation Zero-Lookahead Auditor for Layer-2 FICC Meta-Allocators."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data.bridge import MasterFICCPanel

FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "urllib", "requests", "http", "pathlib", "pickle", "ctypes", "builtins"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "globals", "locals"}
FORBIDDEN_ATTRS = {"bfill", "backfill"}


@dataclass(frozen=True)
class AuditResult:
    passed: bool
    violations: list[str] = field(default_factory=list)


def _is_neg(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and node.operand.value > 0
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value < 0


def audit_source_code(code: str) -> AuditResult:
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AuditResult(False, [f"SYNTAX_ERROR: {exc}"])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    violations.append(f"FORBIDDEN_IMPORT: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                violations.append(f"FORBIDDEN_IMPORT: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"FORBIDDEN_CALL: {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in FORBIDDEN_ATTRS:
                    violations.append(f"LOOKAHEAD_METHOD: .{attr}()")
                if attr == "shift" and ((node.args and _is_neg(node.args[0])) or any(kw.arg == "periods" and _is_neg(kw.value) for kw in node.keywords)):
                    violations.append("LOOKAHEAD_NEGATIVE_SHIFT")
                if attr == "rolling" and any(kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
                    violations.append("LOOKAHEAD_CENTERED_ROLLING")
    return AuditResult(len(violations) == 0, sorted(set(violations)))


def audit_zero_lookahead(
    fn: Callable[[MasterFICCPanel], pd.DataFrame],
    panel: MasterFICCPanel,
    probe_count: int = 3,
    atol: float = 1e-6,
) -> AuditResult:
    n = len(panel.dates)
    if n < 120:
        return AuditResult(True)
    try:
        full_out = fn(panel)
    except Exception as exc:
        return AuditResult(False, [f"EXECUTION_ERROR: {exc}"])

    violations: list[str] = []
    for frac in np.linspace(0.45, 0.85, max(1, probe_count)):
        cut = int(n * frac)
        if cut < 80:
            continue
        sub_out = fn(panel.slice_prefix(cut))
        a = full_out.iloc[:cut].reindex(columns=sub_out.columns).to_numpy(dtype=float)
        b = sub_out.to_numpy(dtype=float)
        na, nb = np.isnan(a), np.isnan(b)
        if not np.array_equal(na, nb):
            violations.append(f"LOOKAHEAD_NAN_MASK@{cut}")
            continue
        valid = ~na
        if valid.any():
            diff = float(np.max(np.abs(a[valid] - b[valid])))
            if diff > atol:
                violations.append(f"LOOKAHEAD_VALUE_LEAK@{cut}({diff:.2e})")
    return AuditResult(len(violations) == 0, violations)
