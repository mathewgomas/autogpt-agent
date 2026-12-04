from __future__ import annotations

import subprocess
from pathlib import Path

from repair_skill import (
    RepairRequest,
    RepairResult,
    classify_failure,
    detect_test_command,
    run_repair,
    verify_workspace_patch,
)


def test_repair_skill_dry_run_produces_typed_result(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=repo, check=True)
    (repo / "math_ops.py").write_text("def sub(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "test_math_ops.py").write_text("from math_ops import sub\n\ndef test_sub():\n    assert sub(5, 3) == 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "failing test"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    req = RepairRequest(
        repo=str(repo),
        head_sha=sha,
        output_dir=str(tmp_path / "out"),
        execute=False,
        job_id="skill-dry-001",
    )
    res = run_repair(req)
    assert isinstance(res, RepairResult)
    assert res.job_id == "skill-dry-001"
    assert res.outcome == "INVALID_ENV"
    assert res.invalid is True
    assert res.failure_report is not None
    assert res.failure_report["runner"] == "pytest"
    assert "AssertionError" in res.failure_report["error_types"]


def test_verify_workspace_patch_gates_pass_and_fail(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n", encoding="utf-8")
    runner, cmd = detect_test_command(tmp_path)
    assert runner == "pytest"

    passed_before, rc_before, _, _ = verify_workspace_patch(tmp_path, cmd)
    assert passed_before is False
    assert rc_before != 0

    (tmp_path / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
    passed_after, rc_after, _, _ = verify_workspace_patch(tmp_path, cmd)
    assert passed_after is True
    assert rc_after == 0
    assert classify_failure("pytest", cmd, 1, "E   AssertionError: boom").error_types == ["AssertionError"]


def test_missing_local_path_does_not_fallback_to_github(tmp_path: Path) -> None:
    import pytest

    from repair_skill.runner import clone_at_commit

    with pytest.raises(FileNotFoundError, match="Local repository path does not exist"):
        clone_at_commit("/tmp/nonexistent_repo_for_guard_test", "deadbeef", tmp_path / "ws")


def test_build_prompt_sanitizes_local_tmp_repo_path(tmp_path: Path) -> None:
    from repair_skill.build_prompt import build_single_line_task_prompt
    from repair_skill.contracts import FailureReport

    report = FailureReport(
        runner="pytest",
        command=["pytest", "-q"],
        exit_code=1,
        failing_files=["test_calculator.py"],
        failing_nodes=["test_calculator.py::test_add"],
        error_types=["AssertionError"],
        failure_signature_hash="079ed7b94c207862",
        excerpt="AssertionError",
    )
    prompt = build_single_line_task_prompt(str(tmp_path / "wrong_operator"), "4b661e72bde3", report)
    assert str(tmp_path) not in prompt
    assert "wrong_operator @ 4b661e72bde3" in prompt


def test_apply_function_rewrite_recovers_unindented_body() -> None:
    from agent import apply_function_rewrite

    src = "def add(a: int, b: int) -> int:\n    return a - b\n"
    flat_candidate = "def add(a: int, b: int) -> int:\nreturn a + b"
    updated, err = apply_function_rewrite(src, "add", flat_candidate)
    assert err is None
    assert updated == "def add(a: int, b: int) -> int:\n    return a + b\n"
