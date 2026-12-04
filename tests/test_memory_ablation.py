from __future__ import annotations

from pathlib import Path

from benchmarks.memory_ablation import FIXTURES, run_ablation, summarize_ablation_records


def test_memory_ablation_dry_run_materializes_all_six_fixtures(tmp_path: Path) -> None:
    summary = run_ablation(
        seeds=[1],
        output_dir=str(tmp_path / "v6_out"),
        execute=False,
    )
    assert len(FIXTURES) == 6
    assert summary["total_records"] == 12
    assert summary["arms"]["unassisted"]["invalid_runs"] == 6
    assert summary["arms"]["memory_assisted"]["invalid_runs"] == 6
    expected_errors = {f.name: f.error_type for f in FIXTURES}
    for rec in summary["records"]:
        assert rec["failure_report"] is not None
        assert expected_errors[rec["fixture"]] in rec["failure_report"]["error_types"]


def test_summarize_ablation_records_separates_valid_and_invalid_runs() -> None:
    sample = [
        {"arm": "unassisted", "outcome": "PASS", "invalid": False, "elapsed_s": 40.0, "telemetry": {"llm_calls": 4, "total_tokens": 4000, "repair_memory_hits": 0}},
        {"arm": "unassisted", "outcome": "PROVIDER_ERROR", "invalid": True, "elapsed_s": 5.0, "telemetry": {"llm_calls": 1, "total_tokens": 500, "repair_memory_hits": 0}},
        {"arm": "memory_assisted", "outcome": "PASS", "invalid": False, "elapsed_s": 22.0, "telemetry": {"llm_calls": 2, "total_tokens": 2100, "repair_memory_hits": 1}},
        {"arm": "memory_assisted", "outcome": "FAIL", "invalid": False, "elapsed_s": 50.0, "telemetry": {"llm_calls": 5, "total_tokens": 5200, "repair_memory_hits": 1}},
    ]
    out = summarize_ablation_records(sample)
    assert out["arms"]["unassisted"]["valid_runs"] == 1
    assert out["arms"]["unassisted"]["valid_pass_rate"] == 1.0
    assert out["arms"]["unassisted"]["raw_pass_rate"] == 0.5
    assert out["arms"]["memory_assisted"]["valid_runs"] == 2
    assert out["arms"]["memory_assisted"]["valid_pass_rate"] == 0.5
    assert out["arms"]["memory_assisted"]["memory_hits"] == 2
