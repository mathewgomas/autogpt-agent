"""Unit tests for trajectory hashing and benchmark report summaries."""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.report import format_report, load_records, summarize_benchmark
from benchmarks.runner import compute_trajectory_hash


def test_compute_trajectory_hash_is_deterministic_and_sensitive_to_actions():
    h1 = compute_trajectory_hash("Action: patch_file(...)\n✓ Validated rewrite applied\n")
    h2 = compute_trajectory_hash("Action: patch_file(...)\n✓ Validated rewrite applied\n")
    h3 = compute_trajectory_hash("Action: run_command(...)\n⚠ Rewrite rejected (1/3)\n")
    assert len(h1) == 8
    assert h1 == h2
    assert h1 != h3


def test_summarize_benchmark_detects_ceiling_and_distinct_trajectories(tmp_path):
    jsonl = tmp_path / "twohop.jsonl"
    rows = [
        {"benchmark": "twohop", "model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "aaaa1111"},
        {"benchmark": "twohop", "model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "aaaa1111"},
        {"benchmark": "twohop", "model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "bbbb2222"},
        {"benchmark": "twohop", "model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "aaaa1111"},
        {"benchmark": "twohop", "model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "bbbb2222"},
        {"benchmark": "twohop", "model": "qwen2.5-coder:7b", "outcome": "TIMEOUT", "trajectory_hash": "cccc3333"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    recs = load_records("twohop", results_dir=tmp_path)
    summary = summarize_benchmark("twohop", recs)
    assert summary["valid_runs"] == 5
    assert summary["invalid_runs"] == 1
    assert summary["passes"] == 5
    assert summary["pass_rate"] == 100.0
    assert summary["distinct_trajectories"] == 2
    assert summary["status"] == "ceiling"

    rendered = format_report(summary)
    assert "Valid runs: 5 (invalid: 1)" in rendered
    assert "Distinct trajectories: 2" in rendered
    assert "Status: ceiling" in rendered


def test_summarize_benchmark_detects_discriminating_and_floor():
    disc_rows = [
        {"benchmark": "stateful", "outcome": "PASS", "trajectory_hash": "1111aaaa"},
        {"benchmark": "stateful", "outcome": "FAIL", "trajectory_hash": "2222bbbb"},
        {"benchmark": "stateful", "outcome": "FAIL", "trajectory_hash": "3333cccc"},
    ]
    disc = summarize_benchmark("stateful", disc_rows)
    assert disc["status"] == "discriminating"

    floor_rows = [{"benchmark": "hard", "outcome": "FAIL"} for _ in range(5)]
    floor = summarize_benchmark("hard", floor_rows)
    assert floor["status"] == "floor"


def test_summarize_benchmark_separates_deterministic_fix_attribution():
    from benchmarks.report import format_report, summarize_benchmark

    records = [
        {"model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "aaa", "deterministic_fix": False},
        {"model": "qwen2.5-coder:3b", "outcome": "PASS", "trajectory_hash": "bbb", "deterministic_fix": True},
        {"model": "qwen2.5-coder:3b", "outcome": "FAIL", "trajectory_hash": "ccc", "deterministic_fix": False},
        {"model": "qwen2.5-coder:3b", "outcome": "FAIL", "trajectory_hash": "ddd", "deterministic_fix": False},
        {"model": "qwen2.5-coder:3b", "outcome": "FAIL", "trajectory_hash": "eee", "deterministic_fix": False},
    ]
    summary = summarize_benchmark("stateful", records, model="qwen2.5-coder:3b")
    assert summary["passes"] == 2
    assert summary["pure_model_passes"] == 1
    assert summary["deterministic_passes"] == 1
    assert summary["pass_rate"] == 40.0
    assert summary["pure_model_pass_rate"] == 20.0
    rendered = format_report(summary)
    assert "pure-model: 1, deterministic_fix: 1" in rendered
    assert "pure-model: 20%" in rendered
