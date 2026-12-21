"""Static AST & Dynamic Prefix-Truncation Zero-Lookahead Auditor for FICC RSI Strategies & Meta-Allocators."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data.bridge import MasterFICCPanel

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "requests", "http",
    "pathlib", "pickle", "ctypes", "builtins", "importlib", "shutil",
}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir",
}
FORBIDDEN_ATTRS = {"bfill", "backfill"}
NEG_PERIOD_METHODS = {"shift", "diff", "pct_change"}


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
        elif isinstance(node, ast.Attribute):
            # Block Python dunder traversal sandbox escapes (e.g. __class__, __subclasses__, __globals__)
            if node.attr.startswith("__"):
                violations.append(f"FORBIDDEN_DUNDER_ATTR: .{node.attr}")
            if node.attr in FORBIDDEN_ATTRS:
                violations.append(f"LOOKAHEAD_METHOD: .{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"FORBIDDEN_CALL: {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in NEG_PERIOD_METHODS and (
                    (node.args and _is_neg(node.args[0]))
                    or any(kw.arg == "periods" and _is_neg(kw.value) for kw in node.keywords)
                ):
                    violations.append(f"LOOKAHEAD_NEGATIVE_{attr.upper()}")
                if attr == "fillna":
                    for kw in node.keywords:
                        if kw.arg == "method" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() in ("bfill", "backfill"):
                            violations.append("LOOKAHEAD_FILLNA_BFILL")
                if attr == "rolling" and any(kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
                    violations.append("LOOKAHEAD_CENTERED_ROLLING")
    return AuditResult(len(violations) == 0, sorted(set(violations)))


def audit_zero_lookahead(
    fn: Callable[[Any], pd.DataFrame],
    panel: Any,
    probe_count: int = 3,
    atol: float = 1e-6,
) -> AuditResult:
    n = len(panel.dates)
    if n < 120:
        return AuditResult(False, [f"INSUFFICIENT_HISTORY({n}<120)"])
    try:
        full_out = fn(panel)
    except Exception as exc:
        return AuditResult(False, [f"EXECUTION_ERROR: {exc}"])

    if not isinstance(full_out, pd.DataFrame) or len(full_out) != n:
        return AuditResult(False, ["INVALID_OUTPUT_SHAPE"])

    violations: list[str] = []
    probes_run = 0
    for frac in np.linspace(0.45, 0.85, max(1, probe_count)):
        cut = int(n * frac)
        if cut < 60:
            continue
        probes_run += 1
        try:
            sub_out = fn(panel.slice_prefix(cut))
        except Exception as exc:
            violations.append(f"PREFIX_EXECUTION_ERROR@{cut}: {exc}")
            continue
        if not isinstance(sub_out, pd.DataFrame) or len(sub_out) != cut:
            violations.append(f"PREFIX_SHAPE_MISMATCH@{cut}")
            continue
        if list(sub_out.columns) != list(full_out.columns):
            violations.append(f"PREFIX_COLUMN_MISMATCH@{cut}")
            continue
        a = full_out.iloc[:cut].to_numpy(dtype=float)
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
    if probes_run == 0:
        return AuditResult(False, ["NO_PREFIX_PROBES_EXECUTED"])
    return AuditResult(len(violations) == 0, violations)
