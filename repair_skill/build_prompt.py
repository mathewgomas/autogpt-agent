from __future__ import annotations

from pathlib import Path

from repair_skill.contracts import FailureReport


def _display_repo_label(repo: str) -> str:
    """Avoid leaking local temporary directory paths into the agent prompt."""
    if repo.startswith(("/", "./", "../", "~")) or Path(repo).exists():
        return Path(repo).name or "workspace"
    return repo


def build_single_line_task_prompt(
    repo: str, head_sha: str, report: FailureReport, memory_hint: str = ""
) -> str:
    """Build single-line task prompt compatible with agent.py's Prompt.ask stdin protocol."""
    repo_label = _display_repo_label(repo)
    nodes_str = ", ".join(report.failing_nodes[:10]) or "see test output"
    workspace_files = [
        f for f in report.failing_files
        if f and not f.startswith("/") and "site-packages/" not in f and ".venv/" not in f
    ]
    files_str = ", ".join(workspace_files[:10]) or "repository workspace"
    raw = (
        f"Fix the failing {report.runner} checks on {repo_label} @ {head_sha[:12]} "
        f"(signature={report.failure_signature_hash}). "
        f"Failing files: {files_str}. "
        f"Failing targets: {nodes_str}. "
        f"Verification command: {' '.join(report.command)}. "
        "Use workspace-relative paths only. Do not modify test files; fix the underlying implementation bug and verify tests pass."
    )
    if memory_hint:
        raw = f"{raw} {memory_hint}"
    return " ".join(raw.split())
