"""Unit tests for benchmarks.runner outcome classification and archiving."""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.runner import (
    OUTCOME_FAIL,
    OUTCOME_INVALID_ENV,
    OUTCOME_INVALID_FIXTURE,
    OUTCOME_INVALID_HARNESS,
    OUTCOME_PASS,
    OUTCOME_TIMEOUT,
    classify_outcome,
    run_benchmark,
)


def test_classify_outcome_states():
    assert classify_outcome(
        preflight_ok=False, baseline_ok=True, timed_out=False, agent_returncode=0, post_test_passed=True, oracle_passed=True
    ) == OUTCOME_INVALID_ENV
    assert classify_outcome(
        preflight_ok=True, baseline_ok=False, timed_out=False, agent_returncode=0, post_test_passed=True, oracle_passed=True
    ) == OUTCOME_INVALID_FIXTURE
    assert classify_outcome(
        preflight_ok=True, baseline_ok=True, timed_out=True, agent_returncode=124, post_test_passed=False, oracle_passed=False
    ) == OUTCOME_TIMEOUT
    assert classify_outcome(
        preflight_ok=True, baseline_ok=True, timed_out=False, agent_returncode=2, post_test_passed=False, oracle_passed=False
    ) == OUTCOME_INVALID_HARNESS
    assert classify_outcome(
        preflight_ok=True, baseline_ok=True, timed_out=False, agent_returncode=0, post_test_passed=True, oracle_passed=False
    ) == OUTCOME_FAIL
    assert classify_outcome(
        preflight_ok=True, baseline_ok=True, timed_out=False, agent_returncode=0, post_test_passed=True, oracle_passed=True
    ) == OUTCOME_PASS


def test_run_benchmark_records_timeout_to_jsonl(tmp_path):
    res_dir = tmp_path / "results"
    rec = run_benchmark(
        "twohop",
        model="qwen2.5-coder:7b",
        seed=1,
        timeout_s=900,
        workdir=tmp_path / "ws",
        results_dir=res_dir,
        preflight_fn=lambda model=None: {"ok": True, "message": "ok"},
        agent_fn=lambda **_: {"timed_out": True, "returncode": 124},
    )
    assert rec["outcome"] == OUTCOME_TIMEOUT
    jsonl_file = res_dir / "twohop.jsonl"
    assert jsonl_file.is_file()
    entries = [json.loads(line) for line in jsonl_file.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["benchmark"] == "twohop"
    assert entries[0]["model"] == "qwen2.5-coder:7b"
    assert entries[0]["outcome"] == OUTCOME_TIMEOUT
