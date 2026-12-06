from __future__ import annotations

from unittest.mock import MagicMock, patch

from service.db.repository import format_repair_memory_hint, lookup_similar_repairs
from tools.run_github_repair import FailureReport, build_single_line_task_prompt


def test_lookup_similar_repairs_returns_empty_without_dsn(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    res = lookup_similar_repairs(
        failure_signature_hash="sig123",
        repo_full_name="mathewgomas/autogpt-agent",
        runner="pytest",
        error_types=["AssertionError"],
    )
    assert res == []


def test_lookup_similar_repairs_deduplicates_by_diff_sha256() -> None:
    rows = [
        {
            "id": 2,
            "failure_signature_hash": "sig123",
            "repo_full_name": "mathewgomas/autogpt-agent",
            "runner": "pytest",
            "error_types": ["AssertionError"],
            "diff_sha256": "same_diff_hash",
            "verified_patch": "diff --git a/x.py b/x.py\n+return a + b\n",
            "job_id": "job-2",
            "match_tier": 1,
        },
        {
            "id": 1,
            "failure_signature_hash": "sig123",
            "repo_full_name": "mathewgomas/autogpt-agent",
            "runner": "pytest",
            "error_types": ["AssertionError"],
            "diff_sha256": "same_diff_hash",
            "verified_patch": "diff --git a/x.py b/x.py\n+return a + b\n",
            "job_id": "job-1",
            "match_tier": 1,
        },
        {
            "id": 3,
            "failure_signature_hash": "sig999",
            "repo_full_name": "mathewgomas/autogpt-agent",
            "runner": "pytest",
            "error_types": ["AssertionError"],
            "diff_sha256": "distinct_diff_hash",
            "verified_patch": "diff --git a/y.py b/y.py\n+return 42\n",
            "job_id": "job-3",
            "match_tier": 2,
        },
    ]

    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = rows
    mock_conn = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    with patch("service.db.repository.psycopg.connect", return_value=mock_conn):
        res = lookup_similar_repairs(
            failure_signature_hash="sig123",
            repo_full_name="mathewgomas/autogpt-agent",
            runner="pytest",
            error_types=["AssertionError"],
            limit=2,
            dsn="postgresql://user:pass@localhost:5432/db",
        )

    assert len(res) == 2
    assert res[0]["job_id"] == "job-2"
    assert res[1]["job_id"] == "job-3"


def test_format_repair_memory_hint_is_single_line_and_bounded() -> None:
    hint = format_repair_memory_hint(
        [
            {
                "failure_signature_hash": "079ed7b94c207862",
                "repo_full_name": "mathewgomas/demo",
                "match_tier": 1,
                "verified_patch": "diff --git a/calc.py b/calc.py\n-    return a - b\n+    return a + b\n",
            }
        ],
        max_patch_chars=80,
    )
    assert "\n" not in hint
    assert "\r" not in hint
    assert "Known fix:" in hint
    assert "in calc.py" in hint
    assert 'replace "return a - b" with "return a + b"' in hint
    assert "079ed7b94c207862" not in hint
    assert "mathewgomas/demo" not in hint

    bounded = format_repair_memory_hint(
        [
            {
                "verified_patch": "diff --git a/calc.py b/calc.py\n-    return " + ("x" * 250) + "\n+    return 1\n",
            }
        ],
        max_patch_chars=40,
    )
    assert "\n" not in bounded
    assert len(bounded) <= 100

def test_build_single_line_task_prompt_includes_memory_hint() -> None:
    report = FailureReport(
        runner="pytest",
        command=["pytest", "-q"],
        excerpt="AssertionError: assert -1 == 5",
        exit_code=1,
        error_types=["AssertionError"],
        failing_files=["test_calculator.py"],
        failing_nodes=["test_calculator.py::test_add"],
        failure_signature_hash="079ed7b94c207862",
    )
    prompt = build_single_line_task_prompt(
        "mathewgomas/demo",
        "25f21a65db41",
        report,
        memory_hint=" Prior verified repair context: [PriorFix#1 sig=079ed7b94c207862]",
    )
    assert "\n" not in prompt
    assert "PriorFix#1" in prompt
