from __future__ import annotations

from typing import Any

from repair_skill.contracts import FailureReport


def lookup_repair_memory(
    *,
    repo: str,
    report: FailureReport,
    limit: int = 2,
    dsn: str | None = None,
    errors: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Query PostgreSQL repair_memory for similar verified patches and return (matches, single_line_hint)."""
    try:
        from service.db.repository import format_repair_memory_hint, lookup_similar_repairs

        matches = lookup_similar_repairs(
            failure_signature_hash=report.failure_signature_hash,
            repo_full_name=repo,
            runner=report.runner,
            error_types=report.error_types,
            limit=limit,
            dsn=dsn,
        )
        return matches, format_repair_memory_hint(matches)
    except Exception as exc:
        if errors is not None:
            errors.append(f"{type(exc).__name__}: {exc}"[:300])
        return [], ""
