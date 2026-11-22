"""Structured JSONL archiving for benchmark runs."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"


def current_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return short HEAD SHA (with +dirty suffix if tracked files are modified)."""
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return "unknown"
    sha = res.stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        sha += "+dirty"
    return sha


def archive_result(
    record: Dict[str, Any],
    results_dir: Optional[Path] = None,
) -> Path:
    """Append a single benchmark run record as JSONL to `results/<benchmark>.jsonl`."""
    out_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark = str(record.get("benchmark") or "unknown").strip() or "unknown"
    out_file = out_dir / f"{benchmark}.jsonl"

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": current_git_commit(),
        **record,
    }
    with out_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")
    return out_file
