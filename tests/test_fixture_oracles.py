"""Verify benchmark fixtures fail at baseline and pass after applying oracle patches."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.manifest import load_manifest
from benchmarks.runner import materialize_fixture

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"
ACTIVE_FIXTURES = sorted(p.parent.name for p in FIXTURES_ROOT.glob("*/manifest.json"))


@pytest.mark.parametrize("fixture_name", ACTIVE_FIXTURES)
def test_fixture_baseline_and_oracle(tmp_path, fixture_name):
    manifest = load_manifest(fixture_name)
    fixture_dir = Path(manifest["_fixture_dir"])
    work = materialize_fixture(fixture_dir, workdir=tmp_path / fixture_name)

    baseline = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=work,
        capture_output=True,
        text=True,
    )
    assert baseline.returncode == manifest["baseline_exit_code"]

    for rel_patch in manifest["oracle_fixes"]:
        patch_path = fixture_dir / rel_patch
        applied = subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=work,
            capture_output=True,
            text=True,
        )
        assert applied.returncode == 0, applied.stderr

    verified = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=work,
        capture_output=True,
        text=True,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr
