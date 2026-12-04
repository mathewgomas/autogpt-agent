from __future__ import annotations

from repair_skill.contracts import FailureReport


def build_single_line_task_prompt(
    repo: str, head_sha: str, report: FailureReport, memory_hint: str = ""
) -> str:
    """Build single-line task prompt compatible with agent.py's Prompt.ask stdin protocol."""
    nodes_str = ", ".join(report.failing_nodes[:10]) or "see test output"
    files_str = ", ".join(report.failing_files[:10]) or "repository workspace"
    raw = (
        f"Fix the failing {report.runner} checks on {repo} @ {head_sha[:12]} "
        f"(signature={report.failure_signature_hash}). "
        f"Failing files: {files_str}. "
        f"Failing targets: {nodes_str}. "
        f"Verification command: {' '.join(report.command)}. "
        "Do not modify test files; fix the underlying implementation bug and verify tests pass."
    )
    if memory_hint:
        raw = f"{raw} {memory_hint}"
    return " ".join(raw.split())
