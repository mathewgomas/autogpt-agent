"""Unit tests for fixture materialization and baseline verification."""
from __future__ import annotations

import subprocess
from pathlib import Path

from benchmarks.manifest import load_manifest
from benchmarks.runner import materialize_fixture, verify_baseline


def test_materialize_twohop_fixture_creates_git_repo_and_fails_baseline(tmp_path):
    manifest = load_manifest("twohop")
    ws = materialize_fixture(Path(manifest["_fixture_dir"]), workdir=tmp_path / "ws")

    assert (ws / ".git").is_dir()
    assert (ws / "checkout.py").is_file()
    assert (ws / "subtotal.py").is_file()
    assert (ws / "rate_table.py").is_file()

    log = subprocess.run(["git", "log", "-n", "1", "--oneline"], cwd=ws, capture_output=True, text=True)
    assert log.returncode == 0 and "initial benchmark fixture" in log.stdout

    assert verify_baseline(ws, manifest["test_command"], manifest["baseline_exit_code"]) is True
