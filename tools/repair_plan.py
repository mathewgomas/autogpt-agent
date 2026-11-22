"""Dependency-aware repair plan generator (M6.1 — logging-only, zero prompt side effects)."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

TRACE_FRAME_RE = re.compile(r"([A-Za-z0-9_./-]+\.py):(\d+):\s+in\s+([A-Za-z0-9_]+)")
ASSERT_LINE_RE = re.compile(r"^\s*E\s+(assert\s+.+)$", re.MULTILINE)


def _iter_source_files(workspace: Path, candidates: Optional[Sequence[str]] = None) -> List[Path]:
    """Return non-test Python files inside `workspace`."""
    ws = Path(workspace).resolve()
    if candidates:
        files = [ws / c for c in candidates if not Path(c).name.startswith("test_")]
        return [f for f in files if f.is_file()]
    return sorted(
        p for p in ws.glob("*.py")
        if p.is_file() and not p.name.startswith("test_")
    )


def _analyze_module(path: Path, module_names: Set[str]) -> Dict[str, Any]:
    """Extract top-level functions and workspace-local `from mod import fn` / `import mod` edges."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs: List[str] = []
    imported_modules: Set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top_mod = node.module.split(".")[0]
            if top_mod in module_names:
                imported_modules.add(top_mod)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod in module_names:
                    imported_modules.add(top_mod)

    return {
        "file": path.name,
        "stem": path.stem,
        "functions": funcs,
        "imports_modules": sorted(imported_modules),
    }


def _extract_traceback_targets(pytest_output: str, valid_files: Set[str]) -> List[Tuple[str, str]]:
    """Extract ordered (filename, function) pairs from non-test pytest traceback frames."""
    seen: Set[Tuple[str, str]] = set()
    ordered: List[Tuple[str, str]] = []
    for raw_file, _line, fn in TRACE_FRAME_RE.findall(pytest_output or ""):
        fname = Path(raw_file).name
        if fname.startswith("test_") or fname not in valid_files:
            continue
        pair = (fname, fn)
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    return ordered


def build_repair_plan(
    workspace: str | Path,
    pytest_output: str,
    candidate_files: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Generate a dependency-ordered repair plan without mutating workspace state."""
    ws = Path(workspace).resolve()
    py_files = _iter_source_files(ws, candidate_files)
    module_names = {p.stem for p in py_files}
    valid_files = {p.name for p in py_files}

    modules: Dict[str, Dict[str, Any]] = {}
    for p in py_files:
        try:
            modules[p.name] = _analyze_module(p, module_names)
        except SyntaxError:
            modules[p.name] = {
                "file": p.name,
                "stem": p.stem,
                "functions": [],
                "imports_modules": [],
            }

    stem_to_file = {info["stem"]: fname for fname, info in modules.items()}

    # Build caller <-> callee edges (caller imports callee)
    dependents_of: Dict[str, Set[str]] = {fname: set() for fname in modules}
    dependencies_of: Dict[str, Set[str]] = {fname: set() for fname in modules}
    for fname, info in modules.items():
        for imp_stem in info["imports_modules"]:
            callee_file = stem_to_file.get(imp_stem)
            if callee_file and callee_file != fname:
                dependencies_of[fname].add(callee_file)
                dependents_of[callee_file].add(fname)

    trace_targets = _extract_traceback_targets(pytest_output, valid_files)
    failing_assertions = [m.strip() for m in ASSERT_LINE_RE.findall(pytest_output or "")]

    fail_tail = (pytest_output or "").split("= FAILURES =", 1)[-1]
    is_input_sink_error = bool(
        re.search(r"\b(KeyError|ValueError|TypeError|AttributeError):", fail_tail)
        and not re.search(r"\bAssertionError\b", fail_tail)
    )

    scores: Dict[str, int] = {}
    for fname in modules:
        score = 0
        if any(tf == fname for tf, _ in trace_targets):
            score += 10
        if is_input_sink_error:
            score += 5 * len(dependencies_of[fname])
            score -= 2 * len(dependents_of[fname])
        else:
            score += 5 * len(dependents_of[fname])
            score -= 2 * len(dependencies_of[fname])
        scores[fname] = score

    ranked_files = sorted(modules.keys(), key=lambda f: (-scores[f], f))

    root_file = ranked_files[0] if ranked_files else None
    root_func = None
    if root_file:
        for tf, fn in trace_targets:
            if tf == root_file:
                root_func = fn
                break
        if root_func is None and modules[root_file]["functions"]:
            root_func = modules[root_file]["functions"][0]

    root_target = f"{root_file}::{root_func}" if root_file and root_func else (root_file or "unknown")

    related_files = dependencies_of[root_file] if (root_file and is_input_sink_error) else (
        dependents_of[root_file] if root_file else set()
    )
    affected_callers: List[str] = []
    for rel_file in sorted(related_files):
        rel_fn = next((fn for tf, fn in trace_targets if tf == rel_file), None)
        if rel_fn is None and modules[rel_file]["functions"]:
            rel_fn = modules[rel_file]["functions"][0]
        affected_callers.append(f"{rel_file}::{rel_fn}" if rel_fn else rel_file)

    if root_file and related_files and any(tf == root_file for tf, _ in trace_targets):
        confidence = "High"
    elif root_file and any(tf == root_file for tf, _ in trace_targets):
        confidence = "Medium"
    else:
        confidence = "Low"

    sequence: List[str] = []
    if root_file:
        sequence.append(f"Fix {root_target}")
        sequence.append("Re-run pytest")
        for caller in affected_callers:
            sequence.append(f"Only modify {caller} if failures remain")

    return {
        "root_target": root_target,
        "root_file": root_file,
        "root_function": root_func,
        "confidence": confidence,
        "affected_callers": affected_callers,
        "ranked_files": ranked_files,
        "failing_assertions": failing_assertions,
        "sequence": sequence,
    }


def format_repair_plan(plan: Dict[str, Any]) -> str:
    """Render a structured repair plan dictionary as a readable log block."""
    callers = ", ".join(plan.get("affected_callers") or []) or "none"
    steps = "\n".join(
        f"  {idx}. {step}" for idx, step in enumerate(plan.get("sequence") or [], start=1)
    ) or "  1. Run pytest to inspect failures"
    lines = [
        "Repair Plan",
        "===========",
        f"Likely root target: {plan.get('root_target', 'unknown')}",
        f"Confidence: {plan.get('confidence', 'Low')}",
        f"Affected callers: {callers}",
        "Suggested sequence:",
        steps,
    ]
    return "\n".join(lines)
