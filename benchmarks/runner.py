"""Unified manifest-driven benchmark runner."""
from __future__ import annotations
import difflib

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.archive import archive_result
from benchmarks.manifest import ManifestError, load_manifest
from benchmarks.preflight import run_preflight

OUTCOME_PASS = "PASS"
OUTCOME_FAIL = "FAIL"
OUTCOME_INVALID_HARNESS = "INVALID_HARNESS"
OUTCOME_INVALID_ENV = "INVALID_ENV"
OUTCOME_INVALID_FIXTURE = "INVALID_FIXTURE"
OUTCOME_TIMEOUT = "TIMEOUT"
OUTCOME_PROVIDER_ERROR = "PROVIDER_ERROR"


def _decode_output(value: Any) -> str:
    """Convert subprocess output to readable text, including timeout bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if value is None:
        return ""
    return str(value)


def materialize_fixture(fixture_dir: Path, workdir: Optional[Path] = None) -> Path:
    """Copy fixture `files/` into a fresh git-initialized workspace."""
    files_src = Path(fixture_dir) / "files"
    if not files_src.is_dir():
        raise ManifestError(f"Fixture files directory missing: {files_src}")

    if workdir is None:
        target = Path(tempfile.mkdtemp(prefix=f"benchmark_{Path(fixture_dir).name}_"))
    else:
        target = Path(workdir)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    for item in files_src.iterdir():
        if item.name == ".gitkeep":
            continue
        dest = target / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    (target / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.email", "agent@local.dev"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.name", "AutoGPT Benchmark"], cwd=target, check=True)
    subprocess.run(["git", "add", "-A"], cwd=target, check=True)
    subprocess.run(["git", "commit", "-qm", "chore: initial benchmark fixture"], cwd=target, check=True)
    return target


def verify_baseline(workdir: Path, test_command: str, expected_exit_code: int) -> bool:
    """Run `test_command` in `workdir` and confirm exit code matches `expected_exit_code`."""
    cmd = shlex.split(test_command)
    if cmd and cmd[0] == "python":
        cmd[0] = sys.executable
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    return res.returncode == expected_exit_code


import hashlib
import re


CONFIG_DEFAULTS = {"ENABLE_TRACE_PROMPT": "0", "ENABLE_CASE_FIX_TEMPLATE": "1", "ENABLE_REPAIR_PLAN": "0", "ENABLE_STATE_MODEL_TEMPLATE": "0", "ENABLE_CALL_SIGNATURE_GUARD": "1", "LLM_TIMEOUT": "180"}
CONFIG_FLAGS = tuple(CONFIG_DEFAULTS)


def goal_hash(task_prompt: str) -> str:
    """8-char digest of the task text the agent was given."""
    return hashlib.sha256((task_prompt or "").encode("utf-8")).hexdigest()[:8]


def config_snapshot() -> dict:
    """Effective agent-behavior flags for this run (defaults filled in)."""
    return {k: os.environ.get(k) or CONFIG_DEFAULTS[k] for k in CONFIG_FLAGS}


def compute_trajectory_hash(stdout: str, workdir: Optional[Path] = None) -> str:
    """Compute a deterministic 8-char SHA-256 digest of agent actions and final workspace diff."""
    events: list[str] = []
    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("Action:")
            or "Validated rewrite applied" in stripped
            or "Rewrite rejected" in stripped
            or "Rejected edit:" in stripped
        ):
            events.append(stripped)

    diff_text = ""
    if workdir is not None and (Path(workdir) / ".git").exists():
        diff_res = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=workdir,
            capture_output=True,
            text=True,
        )
        if diff_res.returncode == 0:
            diff_text = diff_res.stdout.strip()

    canonical = "\n".join(events) + "\n---DIFF---\n" + diff_text
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def _persist_diagnostics(
    *,
    results_dir: Optional[Path],
    bench_name: str,
    seed: int,
    traj_hash: str,
    workdir: Path,
    agent_res: Dict[str, Any],
    post_stdout: str,
    post_stderr: str,
    post_test_passed: bool,
    oracle_passed: bool,
    record: Dict[str, Any],
    baseline_snap: Optional[Dict[str, str]] = None,
) -> Path:
    """Persist per-run stdout, stderr, final workspace diff, and run metadata."""
    base_results = Path(results_dir) if results_dir is not None else (REPO_ROOT / "results")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    diag_dir = base_results / "diagnostics" / f"{bench_name}-{stamp}-s{seed}-{traj_hash}-{uuid4().hex[:8]}"
    diag_dir.mkdir(parents=True, exist_ok=False)

    (diag_dir / "agent.stdout.txt").write_text(
        _decode_output(agent_res.get("stdout")), encoding="utf-8"
    )
    (diag_dir / "agent.stderr.txt").write_text(
        _decode_output(agent_res.get("stderr")), encoding="utf-8"
    )
    (diag_dir / "post_test.stdout.txt").write_text(post_stdout, encoding="utf-8")
    (diag_dir / "post_test.stderr.txt").write_text(post_stderr, encoding="utf-8")

    diff_text = ""
    if (Path(workdir) / ".git").exists():
        diff_res = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=workdir,
            capture_output=True,
            text=True,
        )
        if diff_res.returncode == 0:
            diff_text = diff_res.stdout
    if not diff_text and baseline_snap is not None:
        diff_text = _compute_unified_diff(baseline_snap, _snapshot_workspace_texts(Path(workdir)))
    (diag_dir / "final_diff.patch").write_text(diff_text, encoding="utf-8")
    (diag_dir / "git.diff").write_text(diff_text, encoding="utf-8")

    meta = {
        **record,
        "timed_out": bool(agent_res.get("timed_out")),
        "agent_returncode": agent_res.get("returncode"),
        "post_test_passed": post_test_passed,
        "oracle_passed": bool(post_test_passed and oracle_passed),
        "diff_bytes": len(diff_text.encode("utf-8")),
        "workdir": str(workdir),
    }
    (diag_dir / "run.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return diag_dir



def _snapshot_workspace_texts(workdir: Path) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    for p in sorted(workdir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in p.parts for part in (".git", ".venv", "__pycache__", ".pytest_cache")):
            continue
        try:
            snap[str(p.relative_to(workdir))] = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return snap


def _compute_unified_diff(before: Dict[str, str], after: Dict[str, str]) -> str:
    chunks: List[str] = []
    for rel in sorted(set(before) | set(after)):
        b_lines = before.get(rel, "").splitlines(keepends=True)
        a_lines = after.get(rel, "").splitlines(keepends=True)
        if b_lines == a_lines:
            continue
        chunks.extend(
            difflib.unified_diff(b_lines, a_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}")
        )
    return "".join(chunks)


def classify_outcome(
    *,
    preflight_ok: bool,
    baseline_ok: bool,
    timed_out: bool,
    agent_returncode: Optional[int],
    post_test_passed: bool,
    oracle_passed: bool = True,
    provider_error: Optional[str] = None,
) -> str:
    """Classify a benchmark execution into a canonical outcome label."""
    if not preflight_ok:
        return OUTCOME_INVALID_ENV
    if not baseline_ok:
        return OUTCOME_INVALID_FIXTURE
    if provider_error:
        return OUTCOME_PROVIDER_ERROR
    if timed_out:
        return OUTCOME_TIMEOUT
    if agent_returncode is None or agent_returncode != 0:
        return OUTCOME_INVALID_HARNESS
    if post_test_passed and oracle_passed:
        return OUTCOME_PASS
    return OUTCOME_FAIL


def _run_agent_default(
    workdir: Path,
    task_prompt: str,
    model: str,
    seed: int,
    repo_graph: int,
    timeout_s: int,
) -> Dict[str, Any]:
    """Execute `agent.py` against `workdir` with bounded wall-clock timeout."""
    from providers.zai import resolve_provider_config

    pcfg = resolve_provider_config(model)
    env = os.environ.copy()
    env["MODEL"] = model
    env["CODER_MODEL"] = model
    env["LLM_MODEL"] = model
    env["LLM_PROVIDER"] = pcfg["provider"]
    env["SEED"] = str(seed)
    env["ENABLE_REPO_GRAPH"] = str(repo_graph)
    telem_fd, telem_path = tempfile.mkstemp(prefix="agent_telemetry_", suffix=".json")
    os.close(telem_fd)
    env["AGENT_TELEMETRY_PATH"] = telem_path
    env["PYTHONUNBUFFERED"] = "1"
    payload = f"{task_prompt}\n{workdir}\nn\n"
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "agent.py")],
            input=payload,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        telemetry = {}
        tp = Path(telem_path)
        if tp.exists() and tp.stat().st_size > 0:
            try:
                telemetry = json.loads(tp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                telemetry = {}
        return {
            "timed_out": False,
            "returncode": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "telemetry": telemetry,
        }
    except subprocess.TimeoutExpired as exc:
        telemetry = {}
        tp = Path(telem_path)
        if tp.exists() and tp.stat().st_size > 0:
            try:
                telemetry = json.loads(tp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                telemetry = {}
        return {
            "timed_out": True,
            "returncode": 124,
            "stdout": _decode_output(exc.stdout),
            "stderr": _decode_output(exc.stderr),
            "telemetry": telemetry,
        }
    finally:
        Path(telem_path).unlink(missing_ok=True)


def run_benchmark(
    target: str,
    *,
    model: Optional[str] = None,
    seed: int = 1,
    repo_graph: int = 1,
    timeout_s: int = 600,
    workdir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    preflight_fn: Callable[..., Dict[str, Any]] = run_preflight,
    agent_fn: Callable[..., Dict[str, Any]] = _run_agent_default,
) -> Dict[str, Any]:
    """Run the end-to-end manifest-driven benchmark pipeline and archive the outcome."""
    t0 = time.monotonic()
    resolved_model = (model or os.environ.get("MODEL") or "qwen2.5-coder:3b").strip()
    manifest = load_manifest(target)
    fixture_dir = Path(manifest["_fixture_dir"])
    bench_name = manifest["name"]
    print(f"Loaded manifest: {bench_name}")

    pf = preflight_fn(model=resolved_model)
    if not pf.get("ok"):
        outcome = OUTCOME_INVALID_ENV
        duration_s = round(time.monotonic() - t0, 2)
        record = {
            "benchmark": bench_name,
            "model": resolved_model,
            "seed": seed,
            "repo_graph": repo_graph,
            "outcome": outcome,
            "cause": pf.get("cause", "preflight_failed"),
            "duration_s": duration_s,
        }
        archive_result(record, results_dir=results_dir)
        print(f"✗ preflight failed ({record['cause']}): {pf.get('fix', '')}")
        return record
    print("✓ preflight")

    ws = materialize_fixture(fixture_dir, workdir=workdir)
    baseline_ws_texts = _snapshot_workspace_texts(ws)
    print(f"✓ fixture created ({ws})")

    baseline_ok = verify_baseline(ws, manifest["test_command"], manifest["baseline_exit_code"])
    if not baseline_ok:
        outcome = OUTCOME_INVALID_FIXTURE
        duration_s = round(time.monotonic() - t0, 2)
        record = {
            "benchmark": bench_name,
            "model": resolved_model,
            "seed": seed,
            "repo_graph": repo_graph,
            "outcome": outcome,
            "duration_s": duration_s,
        }
        archive_result(record, results_dir=results_dir)
        print("✗ baseline verification failed (INVALID_FIXTURE)")
        return record
    print("✓ baseline verified")

    task_prompt = manifest.get("task_prompt") or (
        f"Run pytest in {ws}, fix the bug, and verify tests pass."
    )
    agent_res = agent_fn(
        workdir=ws,
        task_prompt=task_prompt,
        model=resolved_model,
        seed=seed,
        repo_graph=repo_graph,
        timeout_s=timeout_s,
    )
    print("✓ agent executed")

    timed_out = bool(agent_res.get("timed_out"))
    agent_rc = agent_res.get("returncode")

    post_test_passed = False
    oracle_passed = True
    post_stdout = ""
    post_stderr = ""
    if not timed_out and agent_rc == 0:
        cmd = shlex.split(manifest["test_command"])
        if cmd and cmd[0] == "python":
            cmd[0] = sys.executable
        post = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
        post_stdout = post.stdout or ""
        post_stderr = post.stderr or ""
        post_test_passed = post.returncode == 0

        oracle_script = manifest.get("oracle_script")
        if post_test_passed and oracle_script:
            oscript_path = (REPO_ROOT / oracle_script).resolve()
            ores = subprocess.run(
                [sys.executable, str(oscript_path), str(ws)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            oracle_passed = ores.returncode == 0
    print("✓ post-check completed")

    from providers.zai import resolve_provider_config

    telem = dict(agent_res.get("telemetry") or {})
    pcfg = resolve_provider_config(resolved_model)
    provider_error = telem.get("provider_error")
    outcome = classify_outcome(
        preflight_ok=True,
        baseline_ok=True,
        timed_out=timed_out,
        agent_returncode=agent_rc,
        post_test_passed=post_test_passed,
        oracle_passed=oracle_passed,
        provider_error=provider_error,
    )
    agent_stdout_text = _decode_output(agent_res.get("stdout"))
    traj_hash = compute_trajectory_hash(agent_stdout_text, workdir=ws)
    duration_s = round(time.monotonic() - t0, 2)
    record = {
        "benchmark": bench_name,
        "provider": telem.get("provider", pcfg["provider"]),
        "endpoint": telem.get("endpoint", pcfg["endpoint"]),
        "model": resolved_model,
        "seed": seed,
        "repo_graph": repo_graph,
        "outcome": outcome,
        "trajectory_hash": traj_hash,
        "duration_s": duration_s,
        "goal_hash": goal_hash(task_prompt),
        "config": config_snapshot(),
        "deterministic_fix": "Deterministic stale-cursor fix applied" in agent_stdout_text,
        "calls": int(telem.get("calls", 0)),
        "attempts_total": int(telem.get("attempts_total", 0)),
        "latency_ms_total": int(telem.get("latency_ms_total", 0)),
        "prompt_tokens_total": int(telem.get("prompt_tokens_total", 0)),
        "completion_tokens_total": int(telem.get("completion_tokens_total", 0)),
        "total_tokens": int(telem.get("total_tokens", 0)),
        "provider_error": provider_error,
    }
    try:
        _persist_diagnostics(
            results_dir=results_dir,
            bench_name=bench_name,
            seed=seed,
            traj_hash=traj_hash,
            workdir=ws,
            agent_res=agent_res,
            post_stdout=post_stdout,
            post_stderr=post_stderr,
            post_test_passed=post_test_passed,
            oracle_passed=oracle_passed,
            record=record,
        )
    except Exception as exc:
        print(
            f"⚠ diagnostics persistence failed: {exc}",
            file=sys.stderr,
        )
    archive_path = archive_result(record, results_dir=results_dir)
    print(f"✓ result archived ({outcome} -> {archive_path})")
    return record


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a manifest-driven benchmark fixture.")
    parser.add_argument("benchmark", help="Fixture name (e.g. twohop, single_file) or path")
    parser.add_argument("--model", default=os.environ.get("MODEL", "qwen2.5-coder:3b"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "1")))
    parser.add_argument("--repo-graph", type=int, default=int(os.environ.get("ENABLE_REPO_GRAPH", "1")))
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("RUN_TIMEOUT", "600")))
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args(argv)

    record = run_benchmark(
        args.benchmark,
        model=args.model,
        seed=args.seed,
        repo_graph=args.repo_graph,
        timeout_s=args.timeout,
        workdir=args.workdir,
    )
    return 0 if record["outcome"] == OUTCOME_PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
