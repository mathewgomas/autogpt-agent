from __future__ import annotations

from pathlib import Path

from benchmarks.memory_ablation import FIXTURES, run_ablation, summarize_ablation_records


import pytest


@pytest.fixture(autouse=True)
def _mock_ablation_db_snapshot(monkeypatch):
    import os
    import benchmarks.memory_ablation as mod

    monkeypatch.setenv("DATABASE_URL", "postgresql://autogpt:autogpt_local@127.0.0.1:15432/autogpt_bench")

    def _fake_capture(dsn=None):
        resolved = (dsn if dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
        return {
            "dsn_configured": bool(resolved),
            "row_count": 0,
            "distinct_signatures": 0,
            "snapshot_sha256": "stub_sha256",
            "error": None,
        }

    monkeypatch.setattr(mod, "_capture_memory_snapshot", _fake_capture)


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


def test_summarize_ablation_records_stall_vs_live_timeout() -> None:
    from benchmarks.memory_ablation import summarize_ablation_records

    records = [
        {"arm": "unassisted", "outcome": "PASS", "elapsed_s": 4.0, "telemetry": {"llm_calls": 2, "total_tokens": 300}},
        {"arm": "unassisted", "outcome": "TIMEOUT", "infra_stall": False, "elapsed_s": 240.0, "telemetry": {"llm_calls": 3, "total_tokens": 900}},
        {"arm": "unassisted", "outcome": "TIMEOUT", "infra_stall": True, "elapsed_s": 240.0, "telemetry": {"llm_calls": 0, "total_tokens": 0}},
        {"arm": "memory_assisted", "outcome": "FAIL", "elapsed_s": 12.0, "telemetry": {"llm_calls": 2, "total_tokens": 400, "repair_memory_hits": 1}},
    ]
    summary = summarize_ablation_records(records)
    unassisted = summary["arms"]["unassisted"]
    assert unassisted["total_runs"] == 3
    assert unassisted["valid_runs"] == 2
    assert unassisted["passes"] == 1
    assert unassisted["fails"] == 1
    assert unassisted["infra_stalls"] == 1
    assert unassisted["invalid_runs"] == 1
    assert unassisted["valid_pass_rate"] == 0.5


def test_run_ablation_aborts_early_on_probe_failure(tmp_path, monkeypatch) -> None:
    from dataclasses import dataclass
    import benchmarks.memory_ablation as mod

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    probe_calls = {"n": 0}

    def _fake_probe(model: str) -> str | None:
        probe_calls["n"] += 1
        return None if probe_calls["n"] <= 2 else "connection refused"

    monkeypatch.setattr(mod, "_warm_ollama_model", lambda model: None)
    monkeypatch.setattr(mod, "_probe", _fake_probe)
    monkeypatch.setattr(
        mod,
        "run_repair",
        lambda req: _StubResult(
            job_id=req.job_id,
            outcome="PASS",
            invalid=False,
            elapsed_s=1.2,
            telemetry={"llm_calls": 1, "total_tokens": 120},
        ),
    )

    summary = mod.run_ablation(
        seeds=[1, 2],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=True,
    )
    batch_dir = tmp_path / summary["batch_id"]
    assert summary["batch_terminated_early"] is True
    assert summary["health_check_failures"] == 1
    assert "pre-run probe failed" in (summary["stop_reason"] or "")
    assert len(summary["skipped_runs"]) == 3
    assert (batch_dir / "stall_capture.txt").exists()
    assert len((batch_dir / "records.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 1


def test_isolated_zero_call_timeout_excluded_from_fails(tmp_path, monkeypatch) -> None:
    from dataclasses import dataclass
    import benchmarks.memory_ablation as mod

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    outcomes = iter([
        ("TIMEOUT", {"llm_calls": 0, "total_tokens": 0}),
        ("PASS", {"llm_calls": 2, "total_tokens": 250}),
    ])

    monkeypatch.setattr(mod, "_warm_ollama_model", lambda model: None)
    monkeypatch.setattr(mod, "_probe", lambda model: None)

    def _fake_run(req):
        outcome, telem = next(outcomes)
        return _StubResult(
            job_id=req.job_id,
            outcome=outcome,
            invalid=False,
            elapsed_s=5.0,
            telemetry=telem,
        )

    monkeypatch.setattr(mod, "run_repair", _fake_run)
    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=True,
    )
    assert summary["batch_terminated_early"] is False
    total_valid = sum(a["valid_runs"] for a in summary["arms"].values())
    total_fails = sum(a["fails"] for a in summary["arms"].values())
    total_invalid = sum(a["invalid_runs"] for a in summary["arms"].values())
    assert total_valid == 1
    assert total_fails == 0
    assert total_invalid == 1


def test_live_timeout_with_calls_counted_as_fail(tmp_path, monkeypatch) -> None:
    from dataclasses import dataclass
    import benchmarks.memory_ablation as mod

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    monkeypatch.setattr(mod, "_warm_ollama_model", lambda model: None)
    monkeypatch.setattr(mod, "_probe", lambda model: None)
    monkeypatch.setattr(
        mod,
        "run_repair",
        lambda req: _StubResult(
            job_id=req.job_id,
            outcome="TIMEOUT",
            invalid=True,
            elapsed_s=240.0,
            telemetry={"llm_calls": 3, "total_tokens": 900},
        ),
    )

    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=True,
    )
    assert summary["batch_terminated_early"] is False
    assert sum(a["valid_runs"] for a in summary["arms"].values()) == 2
    assert sum(a["fails"] for a in summary["arms"].values()) == 2
    assert sum(a["invalid_runs"] for a in summary["arms"].values()) == 0


def test_lookup_repair_memory_unreachable_db_marks_run_invalid(tmp_path, monkeypatch) -> None:
    from dataclasses import dataclass
    from repair_skill.contracts import FailureReport
    from repair_skill.memory_lookup import lookup_repair_memory
    import benchmarks.memory_ablation as mod

    report = FailureReport(
        runner="pytest",
        command=["pytest", "-q"],
        exit_code=1,
        failing_files=["tests/test_calc.py"],
        failing_nodes=["tests/test_calc.py::test_add"],
        error_types=["AssertionError"],
        failure_signature_hash="deadbeef12345678",
        excerpt="AssertionError: assert -1 == 5",
    )
    errors: list[str] = []
    matches, hint = lookup_repair_memory(
        repo="local/repo",
        report=report,
        dsn="postgresql://127.0.0.1:1/nonexistent?connect_timeout=1",
        errors=errors,
    )
    assert matches == []
    assert hint == ""
    assert len(errors) == 1
    assert errors[0]

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    monkeypatch.setattr(mod, "_warm_ollama_model", lambda model: None)
    monkeypatch.setattr(mod, "_probe", lambda model: None)

    def _fake_run(req):
        telem = (
            {
                "llm_calls": 2,
                "total_tokens": 250,
                "repair_memory_hits": 0,
                "memory_error": errors[0],
                "memory_matches": [],
            }
            if req.enable_repair_memory
            else {
                "llm_calls": 2,
                "total_tokens": 250,
                "repair_memory_hits": 0,
                "memory_error": None,
                "memory_matches": [],
            }
        )
        return _StubResult(
            job_id=req.job_id,
            outcome="PASS",
            invalid=False,
            elapsed_s=2.0,
            telemetry=telem,
        )

    monkeypatch.setattr(mod, "run_repair", _fake_run)
    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=True,
    )
    assert summary["arms"]["unassisted"]["valid_runs"] == 1
    assert summary["arms"]["unassisted"]["invalid_runs"] == 0
    assert summary["arms"]["memory_assisted"]["valid_runs"] == 0
    assert summary["arms"]["memory_assisted"]["invalid_runs"] == 1


def test_run_ablation_sets_and_restores_frozen_memory_writes(tmp_path, monkeypatch) -> None:
    import os
    from dataclasses import dataclass
    import benchmarks.memory_ablation as mod

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    seen_flags: list[str | None] = []
    monkeypatch.delenv("DISABLE_REPAIR_MEMORY_WRITES", raising=False)

    def _fake_run(req):
        seen_flags.append(os.environ.get("DISABLE_REPAIR_MEMORY_WRITES"))
        return _StubResult(
            job_id=req.job_id,
            outcome="PASS",
            invalid=False,
            elapsed_s=1.0,
            telemetry={"llm_calls": 1, "total_tokens": 100},
        )

    monkeypatch.setattr(mod, "run_repair", _fake_run)
    mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=False,
    )
    assert seen_flags == ["1", "1"]
    assert "DISABLE_REPAIR_MEMORY_WRITES" not in os.environ


def test_run_ablation_records_frozen_snapshot_immutability(tmp_path, monkeypatch) -> None:
    from dataclasses import dataclass
    import benchmarks.memory_ablation as mod

    @dataclass
    class _StubResult:
        job_id: str
        outcome: str
        invalid: bool
        elapsed_s: float
        telemetry: dict

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(
        mod,
        "run_repair",
        lambda req: _StubResult(
            job_id=req.job_id,
            outcome="PASS",
            invalid=False,
            elapsed_s=1.0,
            telemetry={"llm_calls": 1, "total_tokens": 100},
        ),
    )
    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=False,
    )
    assert summary["snapshot_immutability_verified"] is True
    assert summary["memory_snapshot_pre"]["dsn_configured"] is False
    assert summary["memory_snapshot_pre"] == summary["memory_snapshot_post"]


def test_run_ablation_execute_aborts_without_database_url(tmp_path, monkeypatch) -> None:
    import benchmarks.memory_ablation as mod

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(mod, "_probe", lambda model: None)
    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=True,
    )
    assert summary["batch_terminated_early"] is True
    assert summary["stop_reason"] == "DATABASE_URL not configured for frozen memory ablation"
    assert summary["total_records"] == 0
    assert len(summary["skipped_runs"]) == 2


def test_run_ablation_preflight_memory_coverage_aborts_when_missing(tmp_path, monkeypatch) -> None:
    import benchmarks.memory_ablation as mod
    import service.db.repository as repo_mod

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(repo_mod, "lookup_similar_repairs", lambda **kwargs: [])
    summary = mod.run_ablation(
        seeds=[1],
        fixture_names=[mod.FIXTURES[0].name],
        output_dir=str(tmp_path),
        execute=False,
        require_memory_coverage=True,
    )
    assert summary["batch_terminated_early"] is True
    assert summary["stop_reason"] == "preflight memory coverage failed: missing priors for wrong_operator"
    assert summary["total_records"] == 0
    assert len(summary["skipped_runs"]) == 2


def test_restore_memory_snapshot_refuses_autogpt_repair(tmp_path) -> None:
    import pytest
    import benchmarks.memory_ablation as mod

    snap = tmp_path / "snap.json"
    snap.write_text('{"rows": []}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to restore snapshot"):
        mod.restore_memory_snapshot(snap, dsn="postgresql://autogpt:pass@127.0.0.1:15432/autogpt_repair")


def test_restore_memory_snapshot_rolls_back_on_checksum_mismatch(tmp_path, monkeypatch) -> None:
    import json
    import sys
    import types
    import pytest
    import benchmarks.memory_ablation as mod

    snap = tmp_path / "snap_bad_sha.json"
    snap.write_text(
        json.dumps(
            {
                "snapshot_sha256": "0" * 64,
                "rows": [
                    {
                        "id": 1,
                        "failure_signature_hash": "sig_1",
                        "repo_full_name": "org/repo",
                        "runner": "pytest",
                        "error_types": ["AssertionError"],
                        "diff_sha256": "diff_1",
                        "verified_patch": "--- a/x.py\n+++ b/x.py\n",
                        "job_id": "v5-ref-wrong_operator",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    events: list[str] = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql, params=None):
            events.append(" ".join(str(sql).split()))

        def fetchall(self):
            return [
                (
                    1,
                    "sig_1",
                    "org/repo",
                    "pytest",
                    ["AssertionError"],
                    "diff_1",
                    "--- a/x.py\n+++ b/x.py\n",
                    "v5-ref-wrong_operator",
                )
            ]

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is not None:
                self.rollback()
            return False

        def cursor(self):
            return FakeCursor()

        def commit(self):
            events.append("COMMIT")

        def rollback(self):
            events.append("ROLLBACK")

    fake_psycopg = types.SimpleNamespace(connect=lambda dsn: FakeConn())
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)

    with pytest.raises(RuntimeError, match=r"Snapshot restore checksum mismatch \(rolled back\)"):
        mod.restore_memory_snapshot(snap, dsn="postgresql://autogpt:pass@127.0.0.1:15432/autogpt_bench")

    assert "COMMIT" not in events
    assert "ROLLBACK" in events


def test_reference_patches_pass_pytest_on_all_fixtures(tmp_path) -> None:
    import subprocess
    import sys
    import benchmarks.memory_ablation as mod

    assert set(mod.REFERENCE_PATCHES.keys()) == {f.name for f in mod.FIXTURES}
    for fixture in mod.FIXTURES:
        repo_path, _ = mod.materialize_fixture(fixture, tmp_path)
        spec = mod.REFERENCE_PATCHES[fixture.name]
        target = repo_path / spec["file"]
        text = target.read_text(encoding="utf-8")
        assert spec["old"] in text
        target.write_text(text.replace(spec["old"], spec["new"], 1), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=repo_path, capture_output=True, text=True)
        assert proc.returncode == 0, f"{fixture.name} failed pytest: {proc.stdout}\n{proc.stderr}"
