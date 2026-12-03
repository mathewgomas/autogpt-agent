from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from tools.run_github_repair import (
    classify_failure,
    compute_config_sha256,
    detect_test_command,
    get_workspace_diff,
    parse_agent_forensics,
    parse_args,
    run_github_repair,
)


def test_classify_pytest_failure() -> None:
    sample = """F                                                                        [100%]
=================================== FAILURES ===================================
___________________________________ test_add ___________________________________

    def test_add():
>       assert add(2, 3) == 5
E       assert -1 == 5
E        +  where -1 = add(2, 3)

test_calculator.py:4: AssertionError
=========================== short test summary info ============================
FAILED test_calculator.py::test_add - assert -1 == 5
1 failed in 0.02s
"""
    rep = classify_failure("pytest", ["python", "-m", "pytest", "-q"], 1, sample)
    assert rep.runner == "pytest"
    assert rep.failing_files == ["test_calculator.py"]
    assert rep.failing_nodes == ["test_calculator.py::test_add"]
    assert rep.error_types == ["AssertionError"]
    assert len(rep.failure_signature_hash) == 16


def test_classify_vitest_failure() -> None:
    sample = """FAIL  src/billing.test.ts > calculateTotal > applies discount
TypeError: Cannot read properties of undefined (reading 'rate')
 ❯ src/billing.ts:18:22
"""
    rep = classify_failure("vitest", ["npx", "vitest", "run"], 1, sample)
    assert rep.runner == "vitest"
    assert rep.failing_files == ["src/billing.test.ts"]
    assert rep.failing_nodes == ["src/billing.test.ts > calculateTotal > applies discount"]
    assert "TypeError" in rep.error_types


def test_detect_test_command_vitest_vs_pytest(tmp_path: Path) -> None:
    py_repo = tmp_path / "py_repo"
    py_repo.mkdir()
    runner, cmd = detect_test_command(py_repo)
    assert runner == "pytest"
    assert cmd[-2:] == ["pytest", "-q"]

    ts_repo = tmp_path / "ts_repo"
    ts_repo.mkdir()
    (ts_repo / "package.json").write_text(json.dumps({"devDependencies": {"vitest": "^2.0.0"}}), encoding="utf-8")
    (ts_repo / "pnpm-lock.yaml").write_text("", encoding="utf-8")
    runner_ts, cmd_ts = detect_test_command(ts_repo)
    assert runner_ts == "vitest"
    assert cmd_ts == ["pnpm", "exec", "vitest", "run"]


def test_parse_agent_forensics_maps_telemetry_and_turns(tmp_path: Path) -> None:
    telem_file = tmp_path / "agent_telemetry.json"
    telem_file.write_text(
        json.dumps(
            {
                "provider": "ollama",
                "endpoint": "http://localhost:11434/v1",
                "calls": 2,
                "attempts_total": 2,
                "latency_ms_total": 43835,
                "prompt_tokens_total": 2464,
                "completion_tokens_total": 94,
                "total_tokens": 2558,
                "provider_error": None,
            }
        ),
        encoding="utf-8",
    )
    stdout = "── Turn 1/30 Reasoning & Planning... ──\n── Turn 2/30 Reasoning & Planning... ──\n"
    telem, traj_hash = parse_agent_forensics(stdout, telem_file, "diff --git a/x.py b/x.py\n")
    assert telem["turn_count"] == 2
    assert telem["llm_calls"] == 2
    assert telem["attempts_total"] == 2
    assert telem["endpoint"] == "http://localhost:11434/v1"
    assert telem["total_tokens"] == 2558
    assert telem["provider_error_detected"] is False
    assert len(traj_hash) == 16


def test_parse_agent_forensics_detects_provider_error(tmp_path: Path) -> None:
    stdout = "── Turn 1/30 ──\nHTTP 429 code: 1305 service overloaded\n"
    telem, _ = parse_agent_forensics(stdout, tmp_path / "missing.json", "")
    assert telem["turn_count"] == 1
    assert telem["provider_error_detected"] is True


def test_get_workspace_diff_ignores_pyc(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    pycache = repo / "__pycache__"
    pycache.mkdir()
    (pycache / "mod.cpython-314.pyc").write_bytes(b"\x00\x01")
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    # Modify only .pyc -> diff should be empty
    (pycache / "mod.cpython-314.pyc").write_bytes(b"\x02\x03")
    assert get_workspace_diff(repo).strip() == ""

    # Modify source file -> diff should include mod.py only
    (repo / "mod.py").write_text("x = 2\n", encoding="utf-8")
    diff = get_workspace_diff(repo)
    assert "mod.py" in diff
    assert "__pycache__" not in diff


def test_run_github_repair_dry_run_gate(tmp_path: Path) -> None:
    repo = tmp_path / "failing_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "fail"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    out_dir = tmp_path / "out"
    args = parse_args(["--repo", str(repo), "--head-sha", sha, "--output-dir", str(out_dir)])
    rec = run_github_repair(args)

    assert rec.outcome == "INVALID_ENV"
    assert rec.invalid is True
    assert rec.telemetry["reason"] == "dry_run_mode_pass_--execute_to_invoke_agent"
    assert rec.failure_report is not None
    assert rec.failure_report["error_types"] == ["AssertionError"]
    assert compute_config_sha256({"a": 1, "b": 2}) == compute_config_sha256({"b": 2, "a": 1})
