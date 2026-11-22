"""Typed, pure repair plan generator (M6.1 — logging-only, zero prompt side effects)."""
from __future__ import annotations

import ast
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

Confidence = Literal["low", "medium", "high"]

FAILED_TEST_RE = re.compile(r"FAILED\s+[^\s:]+::(test_[A-Za-z0-9_]+)")


@dataclass(frozen=True)
class RepairStep:
    kind: Literal["edit", "verify"]
    target: str
    reason: str


@dataclass(frozen=True)
class RepairPlan:
    primary_target: str
    confidence: Confidence

    root_causes: List[str] = field(default_factory=list)
    dependent_callers: List[str] = field(default_factory=list)
    failing_symbols: List[str] = field(default_factory=list)
    repair_order: List[RepairStep] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize plan into a JSON-compatible dictionary for logs or JSONL telemetry."""
        return asdict(self)


def _workspace_import_edges(candidates: Sequence[str], cwd: str) -> List[Tuple[str, str]]:
    """Return `(importer_file, imported_file)` pairs among non-test candidate files."""
    root = Path(cwd).resolve()
    non_test = [c for c in candidates if not Path(c).name.startswith("test_")]
    stem_to_file = {Path(c).stem: c for c in non_test}
    edges: List[Tuple[str, str]] = []

    for rel_file in non_test:
        fp = root / rel_file
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        imported_stems: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_stems.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_stems.add(node.module.split(".")[0])
        for stem in sorted(imported_stems):
            target_file = stem_to_file.get(stem)
            if target_file and target_file != rel_file:
                edge = (rel_file, target_file)
                if edge not in edges:
                    edges.append(edge)
    return edges


def _fallback_failure_names(failure: str) -> List[str]:
    """Extract failing symbol names if `agent.failure_names` is not loaded."""
    fail_tail = (failure or "").split("= FAILURES =", 1)[-1]
    names = re.findall(r":\d+:\s+in\s+([A-Za-z0-9_]+)", fail_tail)
    return list(dict.fromkeys(n for n in names if not n.startswith("test_")))


def _fallback_rank_targets(
    failure: str,
    candidates: List[str],
    cwd: str,
    edges: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Order candidate `(file, symbol)` pairs upstream-first using workspace import edges."""
    root = Path(cwd).resolve()
    non_test = [c for c in candidates if not Path(c).name.startswith("test_")]
    names = _fallback_failure_names(failure)
    pairs: List[Tuple[str, str]] = []

    for cand in non_test:
        fp = root / cand
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        defined = [
            n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        matched = [n for n in names if n in defined]
        if matched:
            for fn in matched:
                pairs.append((cand, fn))
        elif defined:
            pairs.append((cand, defined[0]))

    deps_map: Dict[str, Set[str]] = {c: set() for c in non_test}
    for importer, imported in edges:
        deps_map.setdefault(importer, set()).add(imported)

    ordered: List[Tuple[str, str]] = []
    visited: Set[Tuple[str, str]] = set()

    def visit(pair: Tuple[str, str]) -> None:
        if pair in visited:
            return
        visited.add(pair)
        for dep_file in sorted(deps_map.get(pair[0], set())):
            for other in pairs:
                if other[0] == dep_file:
                    visit(other)
        ordered.append(pair)

    for p in pairs:
        visit(p)
    return ordered


def build_repair_plan(
    *,
    failure: str,
    candidates: list[str],
    cwd: str,
    failure_names_fn: Optional[Callable[[str], List[str]]] = None,
    rank_targets_fn: Optional[Callable[[str, List[str], str], List[Tuple[str, str]]]] = None,
    pick_target_fn: Optional[Callable[[str, List[str], str], Tuple[str, str]]] = None,
) -> RepairPlan:
    """
    Analyze failure output and repository structure.

    Returns a structured repair plan.
    Raises no exceptions.
    """
    try:
        text = (failure or "").strip()
        if not text:
            return RepairPlan(
                primary_target="",
                confidence="low",
                rationale="No failure output provided.",
            )

        agent_mod = sys.modules.get("agent")
        fn_failure_names = failure_names_fn or getattr(agent_mod, "failure_names", _fallback_failure_names)
        fn_rank_targets = rank_targets_fn or getattr(agent_mod, "rank_repair_targets", None)
        fn_pick_target = pick_target_fn or getattr(agent_mod, "pick_target", None)

        non_test_candidates = [c for c in (candidates or []) if not Path(c).name.startswith("test_")]
        edges = _workspace_import_edges(non_test_candidates, cwd)

        symbols = list(dict.fromkeys(fn_failure_names(text)))
        if fn_rank_targets is not None:
            ranked = fn_rank_targets(text, non_test_candidates, cwd)
        else:
            ranked = _fallback_rank_targets(text, non_test_candidates, cwd, edges)

        if not ranked:
            return RepairPlan(
                primary_target="",
                confidence="low",
                failing_symbols=symbols,
                rationale="No candidate implementation targets matched the failure output.",
            )

        fail_tail = text.split("= FAILURES =", 1)[-1]
        is_input_sink_error = bool(
            re.search(r"\b(KeyError|ValueError|TypeError|AttributeError):", fail_tail)
            and not re.search(r"\bAssertionError\b", fail_tail)
        )

        if fn_pick_target is not None:
            chosen_file, chosen_sym = fn_pick_target(text, non_test_candidates, cwd)
            primary_pair = (chosen_file, chosen_sym) if chosen_file else ranked[0]
        else:
            primary_pair = ranked[-1] if is_input_sink_error else ranked[0]

        def fmt_pair(pair: Tuple[str, str]) -> str:
            return f"{pair[0]}::{pair[1]}" if pair[1] else pair[0]

        primary_target = fmt_pair(primary_pair)
        other_pairs = [p for p in ranked if p != primary_pair]
        dependent_callers = [fmt_pair(p) for p in other_pairs]

        failed_tests = list(dict.fromkeys(FAILED_TEST_RE.findall(text)))
        evidence: List[str] = [f"{t} failed" for t in failed_tests]
        for importer, imported in edges:
            evidence.append(f"{Path(importer).stem} imports {Path(imported).stem}")

        repair_order: List[RepairStep] = [
            RepairStep(
                kind="edit",
                target=primary_target,
                reason="upstream input-sink caller" if is_input_sink_error else "shared dependency",
            ),
            RepairStep(
                kind="verify",
                target="pytest",
                reason="confirm root cause",
            ),
        ]
        for caller in dependent_callers:
            repair_order.append(
                RepairStep(
                    kind="edit",
                    target=caller,
                    reason="only if failures remain",
                )
            )

        has_edge_link = any(
            primary_pair[0] in (imp, dep) for imp, dep in edges
        )
        if has_edge_link and (len(failed_tests) >= 2 or len(other_pairs) >= 1):
            confidence: Confidence = "high"
        elif symbols or failed_tests:
            confidence = "medium"
        else:
            confidence = "low"

        if is_input_sink_error:
            rationale = (
                f"{primary_target} sits upstream of the exception sink "
                "and controls inputs passed down the call chain."
            )
        elif has_edge_link:
            rationale = (
                f"{primary_target} is exercised by failing tests "
                "and sits upstream of dependent callers."
            )
        else:
            rationale = f"{primary_target} directly matches failing traceback symbols."

        return RepairPlan(
            primary_target=primary_target,
            confidence=confidence,
            root_causes=[primary_target],
            dependent_callers=dependent_callers,
            failing_symbols=symbols,
            repair_order=repair_order,
            evidence=evidence,
            rationale=rationale,
        )
    except Exception as exc:  # pragma: no cover - defensive contract: never raise
        return RepairPlan(
            primary_target="",
            confidence="low",
            rationale=f"Plan generation fallback: {exc}",
        )


def format_repair_plan(plan: RepairPlan) -> str:
    """Render a RepairPlan as a clean multi-line block for bootstrap logging."""
    callers = "\n  ".join(plan.dependent_callers) if plan.dependent_callers else "none"
    evidence_lines = (
        "\n".join(f"  - {item}" for item in plan.evidence)
        if plan.evidence
        else "  - none"
    )
    if plan.repair_order:
        step_lines: List[str] = []
        for idx, step in enumerate(plan.repair_order, start=1):
            if step.kind == "verify":
                step_lines.append(f"  {idx}. Re-run {step.target}")
            elif step.reason == "only if failures remain":
                step_lines.append(f"  {idx}. Edit {step.target} if failures remain")
            else:
                step_lines.append(f"  {idx}. Edit {step.target}")
        order_block = "\n".join(step_lines)
    else:
        order_block = "  (none)"

    return (
        "Repair Plan\n"
        "===========\n\n"
        f"Primary Target\n  {plan.primary_target or '(none)'}\n\n"
        f"Confidence\n  {plan.confidence}\n\n"
        f"Dependent Callers\n  {callers}\n\n"
        f"Evidence\n{evidence_lines}\n\n"
        f"Repair Order\n{order_block}"
    )


def format_repair_plan_prompt(plan: RepairPlan) -> str:
    """Render minimal Primary Target + Dependent Callers + Repair Order block for ENABLE_REPAIR_PLAN=1."""
    if not plan.primary_target or not plan.repair_order:
        return ""
    callers = ", ".join(plan.dependent_callers) if plan.dependent_callers else "none"
    step_lines: List[str] = []
    for idx, step in enumerate(plan.repair_order, start=1):
        if step.kind == "verify":
            step_lines.append(f"{idx}. Re-run {step.target}")
        elif step.reason == "only if failures remain":
            step_lines.append(f"{idx}. Edit {step.target} if failures remain")
        else:
            step_lines.append(f"{idx}. Edit {step.target}")
    return (
        "Repair Plan:\n"
        f"Primary Target: {plan.primary_target}\n"
        f"Dependent Callers: {callers}\n\n"
        "Repair Order:\n"
        + "\n".join(step_lines)
    )
