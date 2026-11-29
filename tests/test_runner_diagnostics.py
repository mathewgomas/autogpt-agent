"""Integration tests for per-run benchmark diagnostic artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks import runner
from benchmarks.runner import (
    OUTCOME_FAIL,
    OUTCOME_INVALID_HARNESS,
    OUTCOME_PASS,
    OUTCOME_TIMEOUT,
    run_benchmark,
)


def _repair_multifile_workspace(workdir: Path) -> None:
    (workdir / "pricing.py").write_text(
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price * (1 - discount_pct / 100), 2)\n",
        encoding="utf-8",
    )
    (workdir / "invoice.py").write_text(
        "from pricing import apply_discount\n\n"
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted * (1 + tax_rate), 2)\n",
        encoding="utf-8",
    )


def test_run_benchmark_persists_success_diagnostics(tmp_path):
    results_dir = tmp_path / "results"

    def successful_agent(*, workdir, **kwargs):
        _repair_multifile_workspace(workdir)
        return {
            "timed_out": False,
            "returncode": 0,
            "stdout": "Action: patch_file(pricing.py)\nValidated rewrite applied\n",
            "stderr": "agent diagnostic stderr\n",
        }

    record = run_benchmark(
        "multifile_2",
        model="qwen2.5-coder:3b",
        seed=5,
        workdir=tmp_path / "workspace",
        results_dir=results_dir,
        preflight_fn=lambda model=None: {"ok": True},
        agent_fn=successful_agent,
    )

    assert record["outcome"] == OUTCOME_PASS

    diagnostic_dirs = list((results_dir / "diagnostics").glob("multifile_2-*"))
    assert len(diagnostic_dirs) == 1
    diagnostic_dir = diagnostic_dirs[0]

    assert (diagnostic_dir / "agent.stdout.txt").read_text(encoding="utf-8").startswith(
        "Action: patch_file"
    )
    assert "agent diagnostic stderr" in (
        diagnostic_dir / "agent.stderr.txt"
    ).read_text(encoding="utf-8")

    diff = (diagnostic_dir / "final_diff.patch").read_text(encoding="utf-8")
    assert "pricing.py" in diff
    assert "invoice.py" in diff

    metadata = json.loads(
        (diagnostic_dir / "run.json").read_text(encoding="utf-8")
    )
    assert metadata["outcome"] == OUTCOME_PASS
    assert metadata["agent_returncode"] == 0
    assert metadata["post_test_passed"] is True
    assert metadata["oracle_passed"] is True
    assert metadata["workdir"] == str(tmp_path / "workspace")


def test_run_benchmark_persists_harness_error_diagnostics(tmp_path):
    results_dir = tmp_path / "results"

    record = run_benchmark(
        "multifile_2",
        model="qwen2.5-coder:3b",
        seed=2,
        workdir=tmp_path / "workspace",
        results_dir=results_dir,
        preflight_fn=lambda model=None: {"ok": True},
        agent_fn=lambda **kwargs: {
            "timed_out": False,
            "returncode": 1,
            "stdout": "Action: run_command(pytest)\n",
            "stderr": "agent failed before repair\n",
        },
    )

    assert record["outcome"] == OUTCOME_INVALID_HARNESS

    diagnostic_dirs = list((results_dir / "diagnostics").glob("multifile_2-*"))
    assert len(diagnostic_dirs) == 1
    diagnostic_dir = diagnostic_dirs[0]

    assert "agent failed before repair" in (
        diagnostic_dir / "agent.stderr.txt"
    ).read_text(encoding="utf-8")

    metadata = json.loads(
        (diagnostic_dir / "run.json").read_text(encoding="utf-8")
    )
    assert metadata["outcome"] == OUTCOME_INVALID_HARNESS
    assert metadata["agent_returncode"] == 1
    assert metadata["post_test_passed"] is False


def test_run_benchmark_persists_failed_repair_diagnostics_with_unique_dirs(tmp_path):
    results_dir = tmp_path / "results"

    def partial_agent(*, workdir, **kwargs):
        (workdir / "pricing.py").write_text(
            "def apply_discount(price: float, discount_pct: float) -> float:\n"
            "    return round(price * (1 - discount_pct), 2)\n",
            encoding="utf-8",
        )
        return {
            "timed_out": False,
            "returncode": 0,
            "stdout": "Action: patch_file(pricing.py)\n",
            "stderr": "",
        }

    for _ in range(2):
        rec = run_benchmark(
            "multifile_2",
            model="qwen2.5-coder:3b",
            seed=2,
            workdir=tmp_path / "workspace",
            results_dir=results_dir,
            preflight_fn=lambda model=None: {"ok": True},
            agent_fn=partial_agent,
        )
        assert rec["outcome"] == OUTCOME_FAIL

    diagnostic_dirs = list((results_dir / "diagnostics").glob("multifile_2-*"))
    assert len(diagnostic_dirs) == 2
    for d in diagnostic_dirs:
        assert "1 - discount_pct" in (d / "final_diff.patch").read_text(encoding="utf-8")
        assert "failed" in (d / "post_test.stdout.txt").read_text(encoding="utf-8").lower()


def test_run_benchmark_persists_timeout_diagnostics(tmp_path):
    results_dir = tmp_path / "results"

    record = run_benchmark(
        "multifile_2",
        model="qwen2.5-coder:7b",
        seed=3,
        workdir=tmp_path / "workspace",
        results_dir=results_dir,
        preflight_fn=lambda model=None: {"ok": True},
        agent_fn=lambda **kwargs: {
            "timed_out": True,
            "returncode": None,
            "stdout": "partial reasoning before timeout...\n",
            "stderr": "",
        },
    )

    assert record["outcome"] == OUTCOME_TIMEOUT

    diagnostic_dirs = list((results_dir / "diagnostics").glob("multifile_2-*"))
    assert len(diagnostic_dirs) == 1
    diagnostic_dir = diagnostic_dirs[0]

    assert "partial reasoning before timeout..." in (
        diagnostic_dir / "agent.stdout.txt"
    ).read_text(encoding="utf-8")

    metadata = json.loads(
        (diagnostic_dir / "run.json").read_text(encoding="utf-8")
    )
    assert metadata["timed_out"] is True
    assert metadata["outcome"] == OUTCOME_TIMEOUT
    assert metadata["agent_returncode"] is None


def test_run_benchmark_archives_when_diagnostics_fail(tmp_path, monkeypatch, capsys):
    results_dir = tmp_path / "results"

    def broken_diagnostics(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "_persist_diagnostics", broken_diagnostics)

    record = run_benchmark(
        "multifile_2",
        model="qwen2.5-coder:3b",
        seed=4,
        workdir=tmp_path / "workspace",
        results_dir=results_dir,
        preflight_fn=lambda model=None: {"ok": True},
        agent_fn=lambda **kwargs: {
            "timed_out": False,
            "returncode": 0,
            "stdout": "Action: run_command(pytest)\n",
            "stderr": "",
        },
    )

    assert record["outcome"] == OUTCOME_FAIL
    captured = capsys.readouterr()
    assert "diagnostics persistence failed: boom" in captured.err

    jsonl_path = results_dir / "multifile_2.jsonl"
    assert jsonl_path.is_file()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["outcome"] == OUTCOME_FAIL
    assert lines[0]["seed"] == 4



def test_run_benchmark_decodes_byte_output_in_timeout_diagnostics(tmp_path):
    results_dir = tmp_path / "results"

    record = run_benchmark(
        "multifile_2",
        model="qwen2.5-coder:7b",
        seed=6,
        workdir=tmp_path / "workspace",
        results_dir=results_dir,
        preflight_fn=lambda model=None: {"ok": True},
        agent_fn=lambda **kwargs: {
            "timed_out": True,
            "returncode": 124,
            "stdout": "Turn 1/30\nM8_STATE_MODEL_HINT_V1 present in outgoing request\n".encode("utf-8"),
            "stderr": "partial stderr\n".encode("utf-8"),
        },
    )

    assert record["outcome"] == OUTCOME_TIMEOUT

    diagnostic_dirs = list((results_dir / "diagnostics").glob("multifile_2-*"))
    assert len(diagnostic_dirs) == 1
    diagnostic_dir = diagnostic_dirs[0]

    stdout = (diagnostic_dir / "agent.stdout.txt").read_text(encoding="utf-8")
    stderr = (diagnostic_dir / "agent.stderr.txt").read_text(encoding="utf-8")

    assert stdout.startswith("Turn 1/30\n")
    assert "M8_STATE_MODEL_HINT_V1" in stdout
    assert not stdout.startswith("b'")
    assert stderr == "partial stderr\n"
