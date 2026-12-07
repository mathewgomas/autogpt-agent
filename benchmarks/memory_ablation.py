#!/usr/bin/env python3
"""Controlled A/B benchmark evaluating repair_skill with vs. without repair_memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repair_skill import RepairRequest, compute_config_sha256, run_repair  # noqa: E402


@dataclass(frozen=True)
class BenchmarkFixture:
    name: str
    error_type: str
    files: dict[str, str]


FIXTURES: tuple[BenchmarkFixture, ...] = (
    BenchmarkFixture(
        name="wrong_operator",
        error_type="AssertionError",
        files={
            "calculator.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "test_calculator.py": "from calculator import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        },
    ),
    BenchmarkFixture(
        name="off_by_one",
        error_type="AssertionError",
        files={
            "paginator.py": (
                "def paginate(items: list[int], page: int, size: int) -> list[int]:\n"
                "    start = page * size\n"
                "    return items[start : start + size]\n"
            ),
            "test_paginator.py": (
                "from paginator import paginate\n\n"
                "def test_first_page() -> None:\n"
                "    assert paginate([10, 20, 30, 40], page=1, size=2) == [10, 20]\n"
            ),
        },
    ),
    BenchmarkFixture(
        name="missing_return",
        error_type="AssertionError",
        files={
            "slugify.py": (
                "def normalize_slug(text: str) -> str:\n"
                "    cleaned = text.strip().lower().replace(' ', '-')\n"
            ),
            "test_slugify.py": (
                "from slugify import normalize_slug\n\n"
                "def test_normalize_slug() -> None:\n"
                "    assert normalize_slug('  Hello World ') == 'hello-world'\n"
            ),
        },
    ),
    BenchmarkFixture(
        name="attribute_typo",
        error_type="AttributeError",
        files={
            "profile.py": (
                "class UserProfile:\n"
                "    def __init__(self, username: str) -> None:\n"
                "        self.username = username\n\n"
                "    def display_name(self) -> str:\n"
                "        return f'@{self.usrname}'\n"
            ),
            "test_profile.py": (
                "from profile import UserProfile\n\n"
                "def test_display_name() -> None:\n"
                "    assert UserProfile('ada').display_name() == '@ada'\n"
            ),
        },
    ),
    BenchmarkFixture(
        name="wrong_import",
        error_type="AttributeError",
        files={
            "loader.py": (
                "import json\n\n"
                "def parse_payload(raw: str) -> dict:\n"
                "    return json.load(raw)\n"
            ),
            "test_loader.py": (
                "from loader import parse_payload\n\n"
                "def test_parse_payload() -> None:\n"
                "    assert parse_payload('{\"ok\": true}') == {'ok': True}\n"
            ),
        },
    ),
    BenchmarkFixture(
        name="key_lookup_bug",
        error_type="KeyError",
        files={
            "settings.py": (
                "def get_timeout_ms(cfg: dict[str, int]) -> int:\n"
                "    return cfg['timeout_ms']\n"
            ),
            "test_settings.py": (
                "from settings import get_timeout_ms\n\n"
                "def test_default_timeout() -> None:\n"
                "    assert get_timeout_ms({}) == 5000\n"
            ),
        },
    ),
)


def materialize_fixture(fixture: BenchmarkFixture, root: Path) -> tuple[Path, str]:
    """Create a clean single-commit git repo for fixture and return (repo_path, head_sha)."""
    repo_dir = root / fixture.name
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=repo_dir, check=True)
    for rel_path, content in fixture.files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", f"fixture: {fixture.name}"], cwd=repo_dir, check=True, capture_output=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    return repo_dir, head_sha


def _is_valid_outcome(r: dict[str, Any]) -> bool:
    if r.get("infra_stall") or r.get("invalid"):
        return False
    outcome = r.get("outcome")
    return outcome in ("PASS", "FAIL") or outcome == "TIMEOUT"


def _is_effective_fail(r: dict[str, Any]) -> bool:
    if r.get("infra_stall") or r.get("invalid"):
        return False
    return r.get("outcome") in ("FAIL", "TIMEOUT")


def summarize_ablation_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize raw vs. valid-run outcomes and efficiency per arm."""
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in ("unassisted", "memory_assisted"):
        arm_rows = [r for r in records if r.get("arm") == arm]
        valid_rows = [r for r in arm_rows if _is_valid_outcome(r)]
        pass_rows = [r for r in arm_rows if r.get("outcome") == "PASS"]
        hits = sum(1 for r in arm_rows if int((r.get("telemetry") or {}).get("repair_memory_hits") or 0) > 0)
        by_arm[arm] = {
            "total_runs": len(arm_rows),
            "valid_runs": len(valid_rows),
            "passes": len(pass_rows),
            "fails": sum(1 for r in arm_rows if _is_effective_fail(r)),
            "infra_stalls": sum(1 for r in arm_rows if r.get("infra_stall")),
            "invalid_runs": sum(1 for r in arm_rows if r.get("invalid") or r.get("infra_stall")),
            "raw_pass_rate": round(len(pass_rows) / len(arm_rows), 4) if arm_rows else 0.0,
            "valid_pass_rate": round(len(pass_rows) / len(valid_rows), 4) if valid_rows else 0.0,
            "memory_hits": hits,
            "avg_llm_calls_valid": round(
                sum(float((r.get("telemetry") or {}).get("llm_calls") or 0) for r in valid_rows) / len(valid_rows), 2
            )
            if valid_rows
            else None,
            "avg_total_tokens_valid": round(
                sum(float((r.get("telemetry") or {}).get("total_tokens") or 0) for r in valid_rows) / len(valid_rows), 1
            )
            if valid_rows
            else None,
            "avg_elapsed_s_valid": round(
                sum(float(r.get("elapsed_s") or 0.0) for r in valid_rows) / len(valid_rows), 3
            )
            if valid_rows
            else None,
        }
    cohorts: dict[str, dict[str, Any]] = {}
    for cohort_name, predicate in (
        ("memory_disabled", lambda r: r.get("arm") == "unassisted"),
        (
            "memory_enabled_no_hit",
            lambda r: r.get("arm") == "memory_assisted"
            and int((r.get("telemetry") or {}).get("repair_memory_hits") or 0) == 0,
        ),
        (
            "memory_retrieved",
            lambda r: r.get("arm") == "memory_assisted"
            and int((r.get("telemetry") or {}).get("repair_memory_hits") or 0) > 0,
        ),
    ):
        c_rows = [r for r in records if predicate(r)]
        c_valid = [r for r in c_rows if _is_valid_outcome(r)]
        c_pass = [r for r in c_rows if r.get("outcome") == "PASS"]
        cohorts[cohort_name] = {
            "total_runs": len(c_rows),
            "valid_runs": len(c_valid),
            "passes": len(c_pass),
            "fails": sum(1 for r in c_rows if _is_effective_fail(r)),
            "valid_pass_rate": round(len(c_pass) / len(c_valid), 4) if c_valid else 0.0,
            "avg_llm_calls_valid": round(
                sum(float((r.get("telemetry") or {}).get("llm_calls") or 0) for r in c_valid) / len(c_valid), 2
            )
            if c_valid
            else None,
            "avg_total_tokens_valid": round(
                sum(float((r.get("telemetry") or {}).get("total_tokens") or 0) for r in c_valid) / len(c_valid), 1
            )
            if c_valid
            else None,
            "avg_elapsed_s_valid": round(
                sum(float(r.get("elapsed_s") or 0.0) for r in c_valid) / len(c_valid), 3
            )
            if c_valid
            else None,
        }

    mem_enabled_valid_rows = [
        r for r in records if r.get("arm") == "memory_assisted" and _is_valid_outcome(r)
    ]
    exact_hits = sum(
        1
        for r in mem_enabled_valid_rows
        if any(m.get("type") == "exact" for m in ((r.get("telemetry") or {}).get("memory_matches") or []))
    )
    related_hits = sum(
        1
        for r in mem_enabled_valid_rows
        if not any(m.get("type") == "exact" for m in ((r.get("telemetry") or {}).get("memory_matches") or []))
        and any(m.get("type") == "related" for m in ((r.get("telemetry") or {}).get("memory_matches") or []))
    )
    misses = sum(
        1
        for r in mem_enabled_valid_rows
        if int((r.get("telemetry") or {}).get("repair_memory_hits") or 0) == 0
    )
    mem_enabled_valid = cohorts["memory_enabled_no_hit"]["valid_runs"] + cohorts["memory_retrieved"]["valid_runs"]
    mem_hit_valid = cohorts["memory_retrieved"]["valid_runs"]
    return {
        "arms": by_arm,
        "retrieval_cohorts": cohorts,
        "memory_enabled_runs": mem_enabled_valid,
        "memory_hit_runs": mem_hit_valid,
        "exact_hits": exact_hits,
        "related_hits": related_hits,
        "misses": misses,
        "memory_hit_rate": round(mem_hit_valid / mem_enabled_valid, 4) if mem_enabled_valid else 0.0,
        "total_records": len(records),
    }


def _warm_ollama_model(model: str) -> None:
    """Pre-load model into Ollama with keep_alive=15m to avoid cold-start CALLS=0 timeouts."""
    import os
    import urllib.request

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    payload = json.dumps({"model": model, "prompt": "ok", "stream": False, "keep_alive": "30m", "options": {"num_predict": 1}}).encode("utf-8")
    req = urllib.request.Request(f"{host}/api/generate", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp.read()
    except Exception as exc:
        raise RuntimeError(f"Ollama warm-up failed: {exc}") from exc


def _probe(model: str) -> str | None:
    """Return None if the model generates, else the error text."""
    try:
        _warm_ollama_model(model)
    except RuntimeError as exc:
        return str(exc)
    return None


def _capture_stall(batch_dir: Path, reason: str) -> None:
    import subprocess

    parts = [f"reason: {reason}"]
    for cmd in (
        "free -h",
        "ps -eo pid,ppid,stat,rss,pcpu,etime,args --sort=-rss | head -20",
        "tail -n 300 $HOME/ollama.log",
        "journalctl -u ollama -n 300 --no-pager",
    ):
        try:
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=30)
            out = res.stdout + res.stderr
        except Exception as exc:
            out = f"capture failed: {exc}"
        parts.append(f"$ {cmd}\n{out}")
    (batch_dir / "stall_capture.txt").write_text("\n\n".join(parts), encoding="utf-8")


def _capture_memory_snapshot(dsn: str | None = None) -> dict[str, Any]:
    """Capture an immutable fingerprint of repair_memory rows before/after a batch."""
    import os

    resolved_dsn = (dsn if dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
    if not resolved_dsn:
        return {
            "dsn_configured": False,
            "row_count": 0,
            "distinct_signatures": 0,
            "snapshot_sha256": hashlib.sha256(b"").hexdigest(),
            "error": None,
        }
    try:
        import psycopg

        with psycopg.connect(resolved_dsn) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, failure_signature_hash, repo_full_name, runner,
                       error_types, diff_sha256, verified_patch, job_id
                FROM repair_memory
                ORDER BY id ASC;
                """
            )
            rows = cur.fetchall()
        sigs = {str(r[1]) for r in rows if r[1]}
        canonical = json.dumps(
            [[r[0], r[1], r[2], r[3], list(r[4] or []), r[5], r[6], r[7]] for r in rows],
            sort_keys=True,
        )
        return {
            "dsn_configured": True,
            "row_count": len(rows),
            "distinct_signatures": len(sigs),
            "snapshot_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "error": None,
        }
    except Exception as exc:
        return {
            "dsn_configured": True,
            "row_count": 0,
            "distinct_signatures": 0,
            "snapshot_sha256": None,
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }


def export_memory_snapshot(
    snapshot_path: str | Path,
    *,
    provenance_by_sig: dict[str, dict[str, Any]] | None = None,
    dsn: str | None = None,
) -> dict[str, Any]:
    """Export current repair_memory rows and provenance metadata to a JSON snapshot."""
    import os
    import psycopg

    resolved_dsn = (dsn if dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
    if not resolved_dsn:
        raise RuntimeError("DATABASE_URL is required to export repair_memory snapshot")

    with psycopg.connect(resolved_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, failure_signature_hash, repo_full_name, runner,
                   error_types, diff_sha256, verified_patch, job_id, created_at
            FROM repair_memory
            ORDER BY id ASC;
            """
        )
        rows = cur.fetchall()

    prov_map = provenance_by_sig or {}
    serialized_rows = []
    for r in rows:
        sig = str(r[1])
        serialized_rows.append(
            {
                "id": int(r[0]),
                "failure_signature_hash": sig,
                "repo_full_name": r[2],
                "runner": r[3],
                "error_types": list(r[4] or []),
                "diff_sha256": r[5],
                "verified_patch": r[6],
                "job_id": r[7],
                "created_at": r[8].isoformat() if hasattr(r[8], "isoformat") else str(r[8]),
                "provenance": prov_map.get(sig, {"source": "existing_db_row"}),
            }
        )

    out_path = Path(snapshot_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snap = _capture_memory_snapshot(resolved_dsn)
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_sha256": snap["snapshot_sha256"],
        "row_count": len(serialized_rows),
        "rows": serialized_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def restore_memory_snapshot(snapshot_path: str | Path, dsn: str | None = None) -> dict[str, Any]:
    """Deterministically reset repair_memory to the exact rows in snapshot_path."""
    import os
    import psycopg

    from urllib.parse import urlparse

    resolved_dsn = (dsn if dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
    if not resolved_dsn:
        raise RuntimeError("DATABASE_URL is required to restore repair_memory snapshot")
    db_name = urlparse(resolved_dsn).path.lstrip("/").split("?")[0]
    if db_name != "autogpt_bench" and os.environ.get("ALLOW_SNAPSHOT_RESTORE_DB") != "1":
        raise RuntimeError(
            f"Refusing to restore snapshot into database '{db_name}'; allowed only for 'autogpt_bench' (or set ALLOW_SNAPSHOT_RESTORE_DB=1)"
        )

    payload = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise RuntimeError(f"Invalid snapshot payload in {snapshot_path}: 'rows' must be a list")
    required_fields = (
        "id",
        "failure_signature_hash",
        "repo_full_name",
        "runner",
        "diff_sha256",
        "verified_patch",
    )
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or any(row.get(k) in (None, "") for k in required_fields):
            raise RuntimeError(f"Invalid snapshot row at index {idx} in {snapshot_path}")

    expected_sha = payload.get("snapshot_sha256")

    with psycopg.connect(resolved_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL lock_timeout = '10s';")
            cur.execute("DELETE FROM repair_memory;")
            for row in rows:
                cur.execute(
                    """
                    INSERT INTO repair_memory (
                        id, failure_signature_hash, repo_full_name, runner,
                        error_types, diff_sha256, verified_patch, job_id, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, COALESCE(%s::timestamptz, NOW()));
                    """,
                    (
                        int(row["id"]),
                        row["failure_signature_hash"],
                        row["repo_full_name"],
                        row["runner"],
                        json.dumps(row.get("error_types") or []),
                        row["diff_sha256"],
                        row["verified_patch"],
                        row.get("job_id"),
                        row.get("created_at"),
                    ),
                )
            cur.execute("SELECT setval(pg_get_serial_sequence('repair_memory', 'id'), COALESCE(MAX(id), 0) + 1, false) FROM repair_memory;")
            cur.execute(
                """
                SELECT id, failure_signature_hash, repo_full_name, runner,
                       error_types, diff_sha256, verified_patch, job_id
                FROM repair_memory
                ORDER BY id ASC;
                """
            )
            tx_rows = cur.fetchall()
            canonical = json.dumps(
                [[r[0], r[1], r[2], r[3], list(r[4] or []), r[5], r[6], r[7]] for r in tx_rows],
                sort_keys=True,
            )
            tx_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if expected_sha and tx_sha != expected_sha:
                raise RuntimeError(f"Snapshot restore checksum mismatch (rolled back): {tx_sha} != {expected_sha}")
        conn.commit()
    snap = _capture_memory_snapshot(resolved_dsn)
    if expected_sha and snap["snapshot_sha256"] != expected_sha:
        raise RuntimeError(f"Snapshot post-commit checksum mismatch: {snap['snapshot_sha256']} != {expected_sha}")
    return snap


def seed_fixtures_with_holdout(
    *,
    model: str = "qwen2.5-coder:1.5b",
    holdout_seed: int = 0,
    fixture_names: list[str] | None = None,
    timeout_s: int = 240,
    output_dir: str = "results/v5_seed_holdout",
    snapshot_path: str = "benchmarks/snapshots/v5_seeded_memory.json",
    execute: bool = False,
) -> dict[str, Any]:
    """Generate one verified patch per fixture using holdout_seed (never used in eval) and save snapshot."""
    import os
    import psycopg

    resolved_dsn = os.environ.get("DATABASE_URL", "").strip()
    if not resolved_dsn:
        raise RuntimeError("DATABASE_URL must be set before seeding repair_memory")

    selected_fixtures = [f for f in FIXTURES if not fixture_names or f.name in fixture_names]
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    provenance_by_sig: dict[str, dict[str, Any]] = {}
    results_summary: list[dict[str, Any]] = []

    prev_disable = os.environ.pop("DISABLE_REPAIR_MEMORY_WRITES", None)
    try:
        with tempfile.TemporaryDirectory(prefix="v5_seed_fixtures_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for fixture in selected_fixtures:
                repo_path, head_sha = materialize_fixture(fixture, tmp_root)
                job_id = f"v5-seed-{fixture.name}-s{holdout_seed}"
                res = run_repair(
                    RepairRequest(
                        repo=str(repo_path),
                        repo_type="local",
                        head_sha=head_sha,
                        model=model,
                        seed=holdout_seed,
                        timeout_s=timeout_s,
                        enable_repair_memory=False,
                        output_dir=str(out_root / "runs"),
                        execute=execute,
                        job_id=job_id,
                    )
                )
                fr = res.failure_report or {}
                sig = str(fr.get("failure_signature_hash") or "")
                if sig:
                    provenance_by_sig[sig] = {
                        "source": "holdout_agent_run",
                        "fixture": fixture.name,
                        "model": model,
                        "holdout_seed": holdout_seed,
                        "job_id": job_id,
                        "outcome": res.outcome,
                        "diff_sha256": res.diff_sha256,
                    }
                results_summary.append(
                    {
                        "fixture": fixture.name,
                        "sig": sig,
                        "outcome": res.outcome,
                        "diff_sha256": res.diff_sha256,
                        "job_id": job_id,
                    }
                )
    finally:
        if prev_disable is not None:
            os.environ["DISABLE_REPAIR_MEMORY_WRITES"] = prev_disable

    with psycopg.connect(resolved_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM repair_memory;")
        total_rows = cur.fetchone()[0]

    snap = export_memory_snapshot(snapshot_path, provenance_by_sig=provenance_by_sig, dsn=resolved_dsn)
    return {
        "holdout_seed": holdout_seed,
        "model": model,
        "execute": execute,
        "db_rows": total_rows,
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": snap["snapshot_sha256"],
        "fixtures": results_summary,
    }


REFERENCE_PATCHES: dict[str, dict[str, str]] = {
    "wrong_operator": {
        "file": "calculator.py",
        "old": "    return a - b\n",
        "new": "    return a + b\n",
        "description": "Use addition (+) instead of subtraction (-) in add()",
    },
    "off_by_one": {
        "file": "paginator.py",
        "old": "    start = page * size\n",
        "new": "    start = (page - 1) * size\n",
        "description": "Convert 1-indexed page number to 0-indexed slice offset",
    },
    "missing_return": {
        "file": "slugify.py",
        "old": "    cleaned = text.strip().lower().replace(' ', '-')\n",
        "new": "    cleaned = text.strip().lower().replace(' ', '-')\n    return cleaned\n",
        "description": "Return normalized slug string from normalize_slug()",
    },
    "attribute_typo": {
        "file": "profile.py",
        "old": "        return f'@{self.usrname}'\n",
        "new": "        return f'@{self.username}'\n",
        "description": "Fix self.usrname typo to self.username",
    },
    "wrong_import": {
        "file": "loader.py",
        "old": "    return json.load(raw)\n",
        "new": "    return json.loads(raw)\n",
        "description": "Use json.loads() for raw JSON string input",
    },
    "key_lookup_bug": {
        "file": "settings.py",
        "old": "    return cfg['timeout_ms']\n",
        "new": "    return cfg.get('timeout_ms', 5000)\n",
        "description": "Default missing timeout_ms key to 5000 ms",
    },
}


def seed_reference_patches(
    *,
    fixture_names: list[str] | None = None,
    snapshot_path: str = "benchmarks/snapshots/v5_reference_seeded.json",
    output_dir: str = "results/v5_reference_seed",
    dsn: str | None = None,
) -> dict[str, Any]:
    """Apply and pytest-verify hand-written reference patches for all fixtures and export snapshot."""
    import os
    from urllib.parse import urlparse
    import psycopg
    from dataclasses import fields, replace
    from service.db.repository import enqueue_job, lookup_similar_repairs, record_job_completion

    resolved_dsn = (dsn if dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
    if not resolved_dsn:
        raise RuntimeError("DATABASE_URL is required to seed reference patches")
    db_name = urlparse(resolved_dsn).path.lstrip("/").split("?")[0]
    if db_name == "autogpt_repair":
        raise RuntimeError("Refusing to seed reference patches into primary database 'autogpt_repair'; use 'autogpt_bench'")

    selected_fixtures = [f for f in FIXTURES if not fixture_names or f.name in fixture_names]
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    provenance_by_sig: dict[str, dict[str, Any]] = {}
    seeded_items: list[dict[str, Any]] = []

    with psycopg.connect(resolved_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE repair_memory RESTART IDENTITY;")
        cur.execute("DELETE FROM repair_jobs WHERE job_id LIKE 'v5-ref-%';")

    prev_disable = os.environ.pop("DISABLE_REPAIR_MEMORY_WRITES", None)
    try:
        with tempfile.TemporaryDirectory(prefix="v5_ref_fixtures_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, fixture in enumerate(selected_fixtures, start=1):
                spec = REFERENCE_PATCHES[fixture.name]
                repo_path, head_sha = materialize_fixture(fixture, tmp_root)

                baseline = run_repair(
                    RepairRequest(
                        repo=str(repo_path),
                        repo_type="local",
                        head_sha=head_sha,
                        execute=False,
                        output_dir=str(out_root / "baseline"),
                        job_id=f"ref-base-{fixture.name}",
                    )
                )
                fr = baseline.failure_report or {}
                sig = str(fr.get("failure_signature_hash") or "")
                assert sig, f"Missing failure_signature_hash for {fixture.name}"

                target_file = repo_path / spec["file"]
                orig_text = target_file.read_text(encoding="utf-8")
                assert spec["old"] in orig_text, f"Expected snippet not found in {target_file}"
                target_file.write_text(orig_text.replace(spec["old"], spec["new"], 1), encoding="utf-8")

                test_proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=repo_path,
                    capture_output=True,
                    text=True,
                )
                if test_proc.returncode != 0:
                    raise RuntimeError(
                        f"Reference patch failed pytest for {fixture.name}:\n{test_proc.stdout}\n{test_proc.stderr}"
                    )

                diff_proc = subprocess.run(
                    ["git", "diff"],
                    cwd=repo_path,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                patch_text = diff_proc.stdout
                assert patch_text.strip(), f"Empty git diff for {fixture.name}"
                diff_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()

                patch_file = out_root / f"{fixture.name}.patch"
                patch_file.write_text(patch_text, encoding="utf-8")

                job_id = f"v5-ref-{fixture.name}"
                enqueue_job(
                    job_id=job_id,
                    repo_full_name=str(repo_path),
                    head_sha=head_sha,
                    trigger_event="benchmark_reference_seed",
                    workflow_run_id=9000 + idx,
                    dsn=resolved_dsn,
                )
                now_iso = datetime.now(timezone.utc).isoformat()
                allowed = {f.name for f in fields(baseline)}
                updates = {
                    k: v
                    for k, v in {
                        "job_id": job_id,
                        "repo": str(repo_path),
                        "head_sha": head_sha,
                        "outcome": "PASS",
                        "invalid": False,
                        "config_sha256": compute_config_sha256({"seed_type": "hand_written_reference_patch"}),
                        "diff_sha256": diff_sha,
                        "trajectory_hash": hashlib.sha256(job_id.encode("utf-8")).hexdigest(),
                        "elapsed_s": 0.01,
                        "utc_started_at": now_iso,
                        "utc_finished_at": now_iso,
                        "failure_report": fr,
                        "telemetry": {"provider": "reference_patch", "llm_calls": 0, "total_tokens": 0},
                        "patch_file": str(patch_file),
                        "artifacts": {},
                    }.items()
                    if k in allowed
                }
                rec = replace(baseline, **updates)
                record_job_completion(job_id, rec, model="hand_written_reference", dsn=resolved_dsn)

                provenance_by_sig[sig] = {
                    "source": "hand_written_reference_patch",
                    "fixture": fixture.name,
                    "description": spec["description"],
                    "verified_pytest": True,
                    "job_id": job_id,
                    "diff_sha256": diff_sha,
                }
                seeded_items.append(
                    {
                        "fixture": fixture.name,
                        "sig": sig,
                        "runner": fr.get("runner"),
                        "error_types": fr.get("error_types"),
                        "diff_sha256": diff_sha,
                        "verified_pytest": True,
                        "job_id": job_id,
                    }
                )
    finally:
        if prev_disable is not None:
            os.environ["DISABLE_REPAIR_MEMORY_WRITES"] = prev_disable

    # Verify exact-only match isolation across all seeded fixtures (no cross-fixture hits)
    coverage_check: dict[str, Any] = {}
    for item in seeded_items:
        matches = lookup_similar_repairs(
            failure_signature_hash=item["sig"],
            repo_full_name="__isolated_probe__",
            runner=str(item["runner"] or "pytest"),
            error_types=list(item["error_types"] or []),
            limit=5,
            dsn=resolved_dsn,
        )
        tiers = [m.get("match_tier") for m in matches]
        job_ids = [m.get("job_id") for m in matches]
        if len(tiers) != 1 or tiers[0] not in ("exact", 1) or job_ids != [item["job_id"]]:
            raise RuntimeError(
                f"Isolation check failed for {item['fixture']}: expected exact match {[item['job_id']]}, got {list(zip(tiers, job_ids))}"
            )
        coverage_check[item["fixture"]] = {"matches": len(matches), "tiers": tiers, "job_ids": job_ids}

    snap = export_memory_snapshot(snapshot_path, provenance_by_sig=provenance_by_sig, dsn=resolved_dsn)
    return {
        "database": db_name,
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": snap["snapshot_sha256"],
        "row_count": snap["row_count"],
        "fixtures": seeded_items,
        "isolation_check": coverage_check,
    }


def run_ablation(
    *,
    model: str = "qwen2.5-coder:1.5b",
    seeds: list[int] | None = None,
    fixture_names: list[str] | None = None,
    output_dir: str = "results/v6_memory_ablation",
    execute: bool = False,
    timeout_s: int = 420,
    restore_snapshot_path: str | None = None,
    require_memory_coverage: bool = False,
) -> dict[str, Any]:
    import os
    from config import LLM_BASE_URL
    from providers.zai import resolve_provider_config

    llm_timeout = os.environ.get("LLM_TIMEOUT") or "120"
    os.environ.setdefault("LLM_TIMEOUT", llm_timeout)
    selected_seeds = seeds or [1, 2, 3]
    selected_fixtures = [f for f in FIXTURES if not fixture_names or f.name in fixture_names]

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_dir = out_root / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "unknown"
    repair_max_tokens = int(os.getenv("REPAIR_MAX_TOKENS", "512"))
    ollama_repeat_penalty = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.0"))
    llm_max_retries = int(os.getenv("LLM_MAX_RETRIES", "0"))
    config_payload = {
        "git_sha": git_sha,
        "model": model,
        "seeds": selected_seeds,
        "fixtures": [f.name for f in selected_fixtures],
        "execute": execute,
        "timeout_s": timeout_s,
        "llm_timeout": llm_timeout,
        "repair_max_tokens": repair_max_tokens,
        "ollama_repeat_penalty": ollama_repeat_penalty,
        "llm_max_retries": llm_max_retries,
        "arm_order": "alternating",
        "repair_memory_writes_disabled": True,
        "restore_snapshot_path": restore_snapshot_path,
        "require_memory_coverage": require_memory_coverage,
    }
    config_sha = compute_config_sha256(config_payload)
    (batch_dir / "config.json").write_text(
        json.dumps({"config_sha256": config_sha, **config_payload}, indent=2), encoding="utf-8"
    )

    records: list[dict[str, Any]] = []
    stalls = 0
    health_check_failures = 0
    stop_reason: str | None = None
    if execute:
        warmup_err = _probe(model)
        if warmup_err:
            health_check_failures += 1
            stop_reason = f"initial warm-up failed: {warmup_err}"
            _capture_stall(batch_dir, stop_reason)
    skipped: list[dict[str, Any]] = []
    if restore_snapshot_path and not stop_reason:
        try:
            restore_memory_snapshot(restore_snapshot_path)
        except Exception as exc:
            health_check_failures += 1
            stop_reason = f"snapshot restore failed: {exc}"
            _capture_stall(batch_dir, stop_reason)
    memory_snapshot_pre = _capture_memory_snapshot()
    memory_snapshot_post = dict(memory_snapshot_pre)
    if execute and not stop_reason:
        if not memory_snapshot_pre.get("dsn_configured"):
            health_check_failures += 1
            stop_reason = "DATABASE_URL not configured for frozen memory ablation"
            _capture_stall(batch_dir, stop_reason)
        elif memory_snapshot_pre.get("error"):
            health_check_failures += 1
            stop_reason = f"repair_memory snapshot failed: {memory_snapshot_pre['error']}"
            _capture_stall(batch_dir, stop_reason)
    prev_disable_mem_writes = os.environ.get("DISABLE_REPAIR_MEMORY_WRITES")
    os.environ["DISABLE_REPAIR_MEMORY_WRITES"] = "1"
    try:
        with tempfile.TemporaryDirectory(prefix="v6_mem_fixtures_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            materialized = {f.name: materialize_fixture(f, tmp_root) for f in selected_fixtures}
            if require_memory_coverage and not stop_reason:
                from service.db.repository import lookup_similar_repairs

                missing_fixtures: list[str] = []
                for f in selected_fixtures:
                    repo_path, head_sha = materialized[f.name]
                    probe_res = run_repair(
                        RepairRequest(
                            repo=str(repo_path),
                            repo_type="local",
                            head_sha=head_sha,
                            execute=False,
                            output_dir=str(tmp_root / "preflight"),
                            job_id=f"preflight-{f.name}",
                        )
                    )
                    fr = probe_res.failure_report or {}
                    matches = lookup_similar_repairs(
                        failure_signature_hash=str(fr.get("failure_signature_hash") or ""),
                        repo_full_name=str(repo_path),
                        runner=str(fr.get("runner") or "pytest"),
                        error_types=list(fr.get("error_types") or []),
                        limit=1,
                    )
                    if not matches:
                        missing_fixtures.append(f.name)
                if missing_fixtures:
                    health_check_failures += 1
                    stop_reason = f"preflight memory coverage failed: missing priors for {', '.join(missing_fixtures)}"
                    _capture_stall(batch_dir, stop_reason)

            for si, seed in enumerate(selected_seeds):
                for fi, fixture in enumerate(selected_fixtures):
                    repo_path, head_sha = materialized[fixture.name]
                    arms = [("unassisted", False), ("memory_assisted", True)]
                    if (si + fi) % 2:
                        arms.reverse()
                    for arm, enable_mem in arms:
                        if execute and not stop_reason:
                            error = _probe(model)
                            if error:
                                health_check_failures += 1
                                stop_reason = f"pre-run probe failed: {error}"
                                _capture_stall(batch_dir, stop_reason)
                        if stop_reason:
                            skipped.append({"arm": arm, "fixture": fixture.name, "seed": seed})
                            continue
                        job_id = f"v6-{arm[:3]}-{fixture.name}-s{seed}"
                        res = run_repair(
                            RepairRequest(
                                repo=str(repo_path),
                                repo_type="local",
                                head_sha=head_sha,
                                model=model,
                                seed=seed,
                                timeout_s=timeout_s,
                                enable_repair_memory=enable_mem,
                                output_dir=str(batch_dir / "runs"),
                                execute=execute,
                                job_id=job_id,
                            )
                        )
                        rec = {"arm": arm, "fixture": fixture.name, "seed": seed, **asdict(res)}
                        endpoint = resolve_provider_config(model, default_base_url=LLM_BASE_URL)["endpoint"]
                        rec.update(model=model, endpoint=endpoint, llm_timeout=llm_timeout)
                        records.append(rec)
                        if execute and rec.get("outcome") == "TIMEOUT":
                            error = _probe(model)
                            rec["infra_stall"] = bool(error)
                            if error:
                                health_check_failures += 1
                                stop_reason = f"probe failed after timeout in {job_id}: {error}"
                                _capture_stall(batch_dir, stop_reason)
                        t = rec.get("telemetry") or {}
                        completed_calls = int(t.get("llm_calls") or 0)
                        total_tokens = int(t.get("total_tokens") or 0)
                        zero_token_hang = (
                            rec.get("outcome") == "TIMEOUT"
                            and (completed_calls == 0 or total_tokens == 0)
                        )
                        if execute and rec.get("outcome") == "TIMEOUT":
                            if zero_token_hang:
                                rec["infra_stall"] = True
                            rec["invalid"] = bool(rec.get("infra_stall")) or zero_token_hang
                        if (rec.get("telemetry") or {}).get("memory_error"):
                            rec["invalid"] = True
                        stalls = stalls + 1 if zero_token_hang else 0
                        if stalls >= 2 and not stop_reason:
                            rec["infra_stall"] = True
                            stop_reason = "two consecutive timeouts with no LLM calls"
                            _capture_stall(batch_dir, stop_reason)
                        with (batch_dir / "records.jsonl").open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, default=str) + "\n")

    finally:
        if prev_disable_mem_writes is None:
            os.environ.pop("DISABLE_REPAIR_MEMORY_WRITES", None)
        else:
            os.environ["DISABLE_REPAIR_MEMORY_WRITES"] = prev_disable_mem_writes
        memory_snapshot_post = _capture_memory_snapshot()

    snapshot_immutable = (
        memory_snapshot_pre.get("error") is None
        and memory_snapshot_post.get("error") is None
        and memory_snapshot_pre.get("snapshot_sha256") == memory_snapshot_post.get("snapshot_sha256")
        and memory_snapshot_pre.get("row_count") == memory_snapshot_post.get("row_count")
    )
    summary = {
        "batch_id": batch_id,
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "repair_max_tokens": repair_max_tokens,
        "ollama_repeat_penalty": ollama_repeat_penalty,
        "llm_max_retries": llm_max_retries,
        "memory_snapshot_pre": memory_snapshot_pre,
        "memory_snapshot_post": memory_snapshot_post,
        "snapshot_immutability_verified": snapshot_immutable,
        "seeded_priors_available": bool(memory_snapshot_pre.get("row_count", 0) > 0),
        "health_check_failures": health_check_failures,
        "model_stalls": sum(1 for r in records if r.get("infra_stall")),
        "batch_terminated_early": stop_reason is not None,
        "aborted_early": stop_reason is not None,
        "stop_reason": stop_reason,
        "skipped_runs": skipped,
        "timeout_s": timeout_s,
        **summarize_ablation_records(records),
        "records": records,
    }
    (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled V6 repair-memory A/B benchmark.")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b")
    parser.add_argument("--seeds", default="1,2,3", help="Comma-separated integer seeds")
    parser.add_argument("--fixtures", default="", help="Optional comma-separated fixture subset")
    parser.add_argument("--output-dir", default="results/v6_memory_ablation")
    parser.add_argument("--timeout-s", type=int, default=420)
    parser.add_argument("--execute", action="store_true", help="Run live LLM repairs (default: dry-run)")
    parser.add_argument("--restore-snapshot", default=None, help="Restore repair_memory from snapshot JSON before running")
    parser.add_argument("--require-memory-coverage", action="store_true", help="Abort if any fixture has 0 matching priors in repair_memory")
    parser.add_argument("--seed-memory", action="store_true", help="Seed repair_memory using holdout seed=0 and export snapshot instead of running evaluation")
    parser.add_argument("--seed-reference-patches", action="store_true", help="Apply, pytest-verify, and store hand-written reference patches for all fixtures and export snapshot")
    parser.add_argument("--holdout-seed", type=int, default=0, help="Holdout seed used by --seed-memory (default: 0)")
    parser.add_argument("--snapshot-out", default="benchmarks/snapshots/v5_seeded_memory.json", help="Output path for --seed-memory snapshot")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    fixtures = [f.strip() for f in args.fixtures.split(",") if f.strip()] or None
    if args.seed_reference_patches:
        summary = seed_reference_patches(
            fixture_names=fixtures,
            snapshot_path=args.snapshot_out,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.seed_memory:
        summary = seed_fixtures_with_holdout(
            model=args.model,
            holdout_seed=args.holdout_seed,
            fixture_names=fixtures,
            timeout_s=args.timeout_s,
            output_dir=args.output_dir,
            snapshot_path=args.snapshot_out,
            execute=args.execute,
        )
        print(json.dumps(summary, indent=2))
        return 0

    summary = run_ablation(
        restore_snapshot_path=args.restore_snapshot,
        require_memory_coverage=args.require_memory_coverage,
        model=args.model,
        seeds=seeds,
        fixture_names=fixtures,
        output_dir=args.output_dir,
        execute=args.execute,
        timeout_s=args.timeout_s,
    )
    print(json.dumps({"batch_id": summary["batch_id"], "config_sha256": summary["config_sha256"], "arms": summary["arms"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
