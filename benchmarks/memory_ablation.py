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
    payload = json.dumps({"model": model, "prompt": "ok", "stream": False, "keep_alive": "15m"}).encode("utf-8")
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
                SELECT id, failure_signature_hash, repo_full_name, runner, diff_sha256
                FROM repair_memory
                ORDER BY id ASC;
                """
            )
            rows = cur.fetchall()
        sigs = {str(r[1]) for r in rows if r[1]}
        canonical = json.dumps([[r[0], r[1], r[2], r[3], r[4]] for r in rows], sort_keys=True)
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


def run_ablation(
    *,
    model: str = "qwen2.5-coder:1.5b",
    seeds: list[int] | None = None,
    fixture_names: list[str] | None = None,
    output_dir: str = "results/v6_memory_ablation",
    execute: bool = False,
    timeout_s: int = 240,
) -> dict[str, Any]:
    import os
    from config import LLM_BASE_URL
    from providers.zai import resolve_provider_config

    llm_timeout = os.environ.get("LLM_TIMEOUT") or "180"
    selected_seeds = seeds or [1, 2, 3]
    selected_fixtures = [f for f in FIXTURES if not fixture_names or f.name in fixture_names]

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_dir = out_root / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "model": model,
        "seeds": selected_seeds,
        "fixtures": [f.name for f in selected_fixtures],
        "execute": execute,
        "timeout_s": timeout_s,
        "llm_timeout": llm_timeout,
        "arm_order": "alternating",
        "repair_memory_writes_disabled": True,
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
                        calls = t.get("llm_calls") or t.get("calls_started") or 0
                        if execute and rec.get("outcome") == "TIMEOUT":
                            rec["invalid"] = bool(rec.get("infra_stall")) or not calls
                        if (rec.get("telemetry") or {}).get("memory_error"):
                            rec["invalid"] = True
                        stalls = stalls + 1 if rec.get("outcome") == "TIMEOUT" and not calls else 0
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
        "config_sha256": config_sha,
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
    parser.add_argument("--timeout-s", type=int, default=240)
    parser.add_argument("--execute", action="store_true", help="Run live LLM repairs (default: dry-run)")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    fixtures = [f.strip() for f in args.fixtures.split(",") if f.strip()] or None
    summary = run_ablation(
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
