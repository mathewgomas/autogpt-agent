"""Unit tests for benchmarks.manifest loader and schema validation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.manifest import ManifestError, load_manifest, validate_manifest


def test_load_single_file_manifest():
    manifest = load_manifest(Path("benchmarks/fixtures/single_file"))
    assert manifest["name"] == "single_file"
    assert manifest["baseline_exit_code"] == 1
    assert manifest["oracle_fixes"] == ["oracle/fix.patch"]
    assert manifest["status"] == "ceiling"


def test_validate_manifest_rejects_missing_key():
    with pytest.raises(ManifestError, match="missing required key"):
        validate_manifest({"name": "demo"})


def test_validate_manifest_rejects_zero_baseline_exit_code():
    with pytest.raises(ManifestError, match="baseline_exit_code"):
        validate_manifest({
            "name": "demo",
            "test_command": "python -m pytest -q",
            "baseline_exit_code": 0,
            "oracle_fixes": ["oracle/fix.patch"],
            "status": "active",
        })


def test_validate_manifest_rejects_unknown_status():
    with pytest.raises(ManifestError, match="status"):
        validate_manifest({
            "name": "demo",
            "test_command": "python -m pytest -q",
            "baseline_exit_code": 1,
            "oracle_fixes": ["oracle/fix.patch"],
            "status": "unknown",
        })


def test_load_manifest_rejects_malformed_json(tmp_path):
    bad = tmp_path / "manifest.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ManifestError, match="Malformed JSON"):
        load_manifest(bad)
