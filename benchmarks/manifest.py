"""Manifest loader and schema validator for benchmark fixtures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

REQUIRED_KEYS = {
    "name": str,
    "test_command": str,
    "baseline_exit_code": int,
    "oracle_fixes": list,
    "status": str,
}
ALLOWED_STATUSES = {"active", "ceiling", "draft", "deprecated"}


class ManifestError(ValueError):
    """Raised when a benchmark fixture manifest is missing or invalid."""


def validate_manifest(data: Any) -> Dict[str, Any]:
    """Validate a parsed manifest dictionary and return it normalized."""
    if not isinstance(data, dict):
        raise ManifestError("Manifest root must be a JSON object.")

    for key, expected_type in REQUIRED_KEYS.items():
        if key not in data:
            raise ManifestError(f"Manifest missing required key: '{key}'.")
        val = data[key]
        if expected_type is int and isinstance(val, bool):
            raise ManifestError(f"Manifest key '{key}' must be an integer, not bool.")
        if not isinstance(val, expected_type):
            raise ManifestError(
                f"Manifest key '{key}' must be {expected_type.__name__}, got {type(val).__name__}."
            )

    if not data["name"].strip():
        raise ManifestError("Manifest 'name' must be a non-empty string.")
    if not data["test_command"].strip():
        raise ManifestError("Manifest 'test_command' must be a non-empty string.")
    if data["baseline_exit_code"] == 0:
        raise ManifestError("Manifest 'baseline_exit_code' must be non-zero for failing fixtures.")
    if not data["oracle_fixes"] or not all(
        isinstance(item, str) and item.strip() for item in data["oracle_fixes"]
    ):
        raise ManifestError("Manifest 'oracle_fixes' must be a non-empty list of patch paths.")
    if data["status"] not in ALLOWED_STATUSES:
        raise ManifestError(
            f"Manifest 'status' must be one of {sorted(ALLOWED_STATUSES)}, got '{data['status']}'."
        )

    return dict(data)


def load_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate a manifest.json file (or directory containing manifest.json)."""
    p = Path(path)
    if p.is_dir():
        p = p / "manifest.json"
    if not p.is_file():
        raise ManifestError(f"Manifest file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Malformed JSON in {p}: {exc}") from exc
    return validate_manifest(raw)
