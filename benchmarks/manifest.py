"""Manifest loader and schema validator for benchmark fixtures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

REQUIRED_KEYS = {
    "name": str,
    "test_command": str,
    "baseline_exit_code": int,
    "oracle_fixes": list,
    "status": str,
}
ALLOWED_STATUSES = {"active", "ceiling", "discriminating", "draft", "deprecated"}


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

    out = dict(data)
    if "task_prompt" in out and not isinstance(out["task_prompt"], str):
        raise ManifestError("Manifest 'task_prompt' must be a string.")
    if "oracle_script" in out and out["oracle_script"] is not None and not isinstance(out["oracle_script"], str):
        raise ManifestError("Manifest 'oracle_script' must be a string or null.")
    return out


def resolve_fixture_dir(target: Union[str, Path]) -> Path:
    """Resolve a fixture name (e.g. 'twohop') or path to its fixture directory."""
    p = Path(target)
    if p.is_file() and p.name == "manifest.json":
        return p.parent.resolve()
    if p.is_dir():
        return p.resolve()
    candidate = FIXTURES_DIR / str(target)
    if candidate.is_dir():
        return candidate.resolve()
    raise ManifestError(f"Fixture or manifest not found: {target}")


def load_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate a manifest by fixture name, fixture directory, or manifest.json path."""
    p = Path(path)
    if p.is_file():
        manifest_path = p
    else:
        fixture_dir = resolve_fixture_dir(path)
        manifest_path = fixture_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ManifestError(f"Manifest file not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Malformed JSON in {manifest_path}: {exc}") from exc
    validated = validate_manifest(raw)
    validated["_fixture_dir"] = str(manifest_path.parent.resolve())
    return validated
