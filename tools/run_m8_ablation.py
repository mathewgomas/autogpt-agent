#!/usr/bin/env python3
"""Configuration-driven runner for the M8.2 state-model & signature-guard ablation."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import m8_runner  # noqa: E402

SCHEMA_VERSION = 1
TURN_RE = re.compile(r"Turn\s+(\d+)/\d+")
MUTATING_ACTION_RE = re.compile(
    r"Action:\s*(?:write_file|edit_file|replace_in_file|patch_file|rewrite_function|apply_patch)\b"
)
PYTEST_ACTION_RE = re.compile(r"Action:\s*run_command\([^\n]*pytest")


def extract_turn_metrics(stdout: str) -> dict[str, int | None]:
    """Return 1-indexed turn numbers for first mutating edit and first pytest call."""
    current_turn: int | None = None
    first_mutating: int | None = None
    first_pytest: int | None = None

    for line in stdout.splitlines():
        m_turn = TURN_RE.search(line)
        if m_turn:
            current_turn = int(m_turn.group(1))
            continue
        if current_turn is None:
            continue
        if first_mutating is None and MUTATING_ACTION_RE.search(line):
            first_mutating = current_turn
        if first_pytest is None and PYTEST_ACTION_RE.search(line):
            first_pytest = current_turn
        if first_mutating is not None and first_pytest is not None:
            break

    return {
        "first_mutating_action_turn": first_mutating,
        "first_pytest_turn": first_pytest,
    }



TRACKED_ENV_KEYS = (
    "ENABLE_STATE_MODEL_TEMPLATE",
    "ENABLE_CALL_SIGNATURE_GUARD",
    "ENABLE_CASE_FIX_TEMPLATE",
    "ENABLE_REPAIR_PLAN",
)

AMBIENT_CHECKPOINT_KEYS = (
    "LLM_TIMEOUT",
    "ENABLE_CASE_FIX_TEMPLATE",
    "ENABLE_REPAIR_PLAN",
    "ENABLE_TRACE_PROMPT",
    "BENCHMARK_MODEL",
)


def resolve_arm_ablation_env(arm: dict[str, Any]) -> dict[str, str]:
    """Validate explicit bool ablation flags on an arm spec and map to env string values."""
    arm_name = arm.get("name", "<unnamed>")
    resolved: dict[str, str] = {}
    for spec_key, env_key in (
        ("enable_state_model_template", "ENABLE_STATE_MODEL_TEMPLATE"),
        ("enable_call_signature_guard", "ENABLE_CALL_SIGNATURE_GUARD"),
    ):
        if spec_key not in arm:
            raise ValueError(f"Arm {arm_name!r} missing required explicit boolean flag {spec_key!r}.")
        val = arm[spec_key]
        if type(val) is not bool:
            raise ValueError(
                f"Arm {arm_name!r} flag {spec_key!r} must be an explicit bool, got {type(val).__name__} ({val!r})."
            )
        resolved[env_key] = "1" if val else "0"
    return resolved


def validate_arm_specs(arms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate non-empty arms, explicit bool flags, and unique treatment pairs."""
    if not arms:
        raise RuntimeError("Arm validation failed: no arms selected.")
    seen_pairs: dict[tuple[str, str], str] = {}
    resolved_arms: list[dict[str, Any]] = []
    for arm in arms:
        arm_env = resolve_arm_ablation_env(arm)
        pair = (
            arm_env["ENABLE_STATE_MODEL_TEMPLATE"],
            arm_env["ENABLE_CALL_SIGNATURE_GUARD"],
        )
        if pair in seen_pairs:
            raise RuntimeError(
                f"Arm validation failed: duplicate treatment flags {pair} "
                f"between {seen_pairs[pair]!r} and {arm['name']!r}."
            )
        seen_pairs[pair] = arm["name"]
        resolved_arms.append(
            {
                "name": arm["name"],
                "enable_state_model_template": arm["enable_state_model_template"],
                "enable_call_signature_guard": arm["enable_call_signature_guard"],
                "resolved_env": arm_env,
            }
        )
    return resolved_arms


def write_new_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON exclusively to a brand-new file; fail with FileExistsError if it already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())


def extract_effective_config(
    raw_summary: dict[str, Any],
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve effective config from diagnostics run.json, raw_summary, and launch env."""
    cfg: dict[str, Any] = {}
    if isinstance(raw_summary.get("config"), dict):
        cfg.update(raw_summary["config"])
    res = raw_summary.get("result") if isinstance(raw_summary.get("result"), dict) else {}
    if isinstance(res.get("_diagnostics_config"), dict):
        cfg.update(res["_diagnostics_config"])
    if isinstance(res.get("config"), dict):
        cfg.update(res["config"])

    diag_dir = raw_summary.get("diagnostics_dir") or res.get("diagnostics_dir")
    if diag_dir:
        run_json = Path(str(diag_dir)) / "run.json"
        if run_json.exists():
            try:
                loaded = json.loads(run_json.read_text(encoding="utf-8"))
                if isinstance(loaded.get("config"), dict):
                    cfg.update(loaded["config"])
            except Exception:
                pass

    if env_overrides:
        for k in TRACKED_ENV_KEYS:
            if k in env_overrides and k not in cfg:
                cfg[k] = env_overrides[k]

    out: dict[str, Any] = {}
    for k in TRACKED_ENV_KEYS:
        out[k] = str(cfg[k]) if k in cfg and cfg[k] is not None else "unrecorded"
    for k, v in sorted(cfg.items()):
        if k not in out:
            out[k] = v
    if "_diagnostics_config" in res and res["_diagnostics_config"] is not None:
        out["diagnostics_config"] = res["_diagnostics_config"]
    return out


def verify_triplet_config_parity(records: list[dict[str, Any]], expected_arms: list[dict[str, Any]]) -> None:
    """Abort if arms on the first seed do not differ strictly on the intended ablation flags."""
    if len(expected_arms) < 2:
        return
    by_arm = {r["arm"]: r for r in records if r["run_id"].endswith("-primary")}
    if any(a["name"] not in by_arm for a in expected_arms):
        return

    ablation_keys = {"ENABLE_STATE_MODEL_TEMPLATE", "ENABLE_CALL_SIGNATURE_GUARD"}
    baseline_cfg: dict[str, Any] | None = None
    for arm_spec in expected_arms:
        name = arm_spec["name"]
        cfg = by_arm[name].get("effective_config") or {}
        arm_env = resolve_arm_ablation_env(arm_spec)
        exp_tpl = arm_env["ENABLE_STATE_MODEL_TEMPLATE"]
        exp_grd = arm_env["ENABLE_CALL_SIGNATURE_GUARD"]
        if str(cfg.get("ENABLE_STATE_MODEL_TEMPLATE")) != exp_tpl:
            raise RuntimeError(f"Config parity failed for {name}: expected ENABLE_STATE_MODEL_TEMPLATE={exp_tpl}, got {cfg}")
        if str(cfg.get("ENABLE_CALL_SIGNATURE_GUARD")) != exp_grd:
            raise RuntimeError(f"Config parity failed for {name}: expected ENABLE_CALL_SIGNATURE_GUARD={exp_grd}, got {cfg}")
        diag_cfg = cfg.get("diagnostics_config")
        if isinstance(diag_cfg, dict):
            for key, expected_val in (
                ("ENABLE_STATE_MODEL_TEMPLATE", exp_tpl),
                ("ENABLE_CALL_SIGNATURE_GUARD", exp_grd),
            ):
                if key in diag_cfg and str(diag_cfg[key]) != expected_val:
                    raise RuntimeError(
                        f"Nested diagnostics_config mismatch for {name}: {key}={diag_cfg[key]!r} != {expected_val!r}"
                    )
        def _strip_ablation(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: _strip_ablation(v) for k, v in obj.items() if k not in ablation_keys}
            return obj

        non_ablation = _strip_ablation(cfg)
        if baseline_cfg is None:
            baseline_cfg = non_ablation
        elif non_ablation != baseline_cfg:
            raise RuntimeError(f"Non-ablation config drift detected for {name}: {non_ablation} != {baseline_cfg}")


def capture_git_state(repo_dir: Path | None = None) -> dict[str, Any]:
    """Capture tracked-tree Git HEAD, branch, porcelain status (no untracked), and diff SHA-256."""
    cwd = str(repo_dir if repo_dir is not None else REPO_ROOT)
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        diff_bytes = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        )
        dirty_files = [line for line in status.splitlines() if line.strip()]
        return {
            "available": True,
            "head_commit": head,
            "branch": branch,
            "dirty": bool(dirty_files),
            "dirty_files": dirty_files,
            "diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def capture_ambient_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Record ambient runtime environment settings, using 'unset' when absent or empty."""
    source = os.environ if env is None else env
    out: dict[str, str] = {}
    for key in AMBIENT_CHECKPOINT_KEYS:
        val = source.get(key)
        out[key] = val if val is not None and str(val).strip() != "" else "unset"
    return out


def run_pre_execution_checkpoint(
    *,
    out_dir: Path,
    config_path: Path,
    experiment: str,
    model: str,
    arms: list[dict[str, Any]],
    seeds: list[int],
    plan: list[tuple[str, dict[str, Any], int]],
    interleave: bool,
    retry_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate explicit arm treatment flags and persist a non-clobbering pre-run checkpoint."""
    resolved_arms = validate_arm_specs(arms)
    now_utc = datetime.now(timezone.utc)
    stamp = now_utc.strftime("%Y%m%dT%H%M%S%fZ")
    checkpoint_path = out_dir / f"checkpoint_pre_execution_{stamp}.json"
    git_before = capture_git_state(REPO_ROOT)
    cfg_bytes = config_path.read_bytes() if config_path.exists() else b""
    policy = dict(retry_policy or {})
    checkpoint = {
        "checkpoint_type": "pre_execution",
        "checkpoint_file": checkpoint_path.name,
        "recorded_at_utc": now_utc.isoformat(),
        "experiment": experiment,
        "model": model,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest() if cfg_bytes else None,
        "out_dir": str(out_dir),
        "interleave": interleave,
        "retry_policy": policy,
        "retry_invalid_once": bool(policy.get("retry_invalid_once", True)),
        "ambient_config": capture_ambient_env(),
        "arms": resolved_arms,
        "seeds": list(seeds),
        "planned_primary_count": len(plan),
        "git_before": git_before,
    }
    write_new_json_exclusive(checkpoint_path, checkpoint)
    return checkpoint


def record_post_execution_snapshot(
    *,
    out_dir: Path,
    pre_checkpoint: dict[str, Any],
    exit_code: int,
    completed_primaries: int,
    skipped_primaries: int = 0,
) -> dict[str, Any]:
    """Persist non-clobbering post-execution Git provenance snapshot."""
    now_utc = datetime.now(timezone.utc)
    stamp = now_utc.strftime("%Y%m%dT%H%M%S%fZ")
    snapshot_path = out_dir / f"checkpoint_post_execution_{stamp}.json"
    git_before = pre_checkpoint.get("git_before") or {}
    git_after = capture_git_state(REPO_ROOT)
    git_changed = (
        git_before.get("head_commit") != git_after.get("head_commit")
        or git_before.get("diff_sha256") != git_after.get("diff_sha256")
        or git_before.get("dirty_files") != git_after.get("dirty_files")
    )
    snapshot = {
        "checkpoint_type": "post_execution",
        "checkpoint_file": snapshot_path.name,
        "pre_checkpoint_file": pre_checkpoint.get("checkpoint_file"),
        "recorded_at_utc": now_utc.isoformat(),
        "exit_code": exit_code,
        "completed_primaries": completed_primaries,
        "skipped_primaries": skipped_primaries,
        "git_before": git_before,
        "git_after": git_after,
        "git_changed": git_changed,
    }
    write_new_json_exclusive(snapshot_path, snapshot)
    return snapshot


def extract_forensic_telemetry(
    raw_summary: dict[str, Any],
    stdout_text: str,
) -> dict[str, Any]:
    """Extract self-contained turn, UTC start, and run.json token/latency telemetry."""
    res = raw_summary.get("result", raw_summary)
    rec = raw_summary.get("record") or {}

    def _pick(key: str) -> Any:
        for src in (raw_summary, res, rec):
            if isinstance(src, dict) and src.get(key) is not None:
                return src[key]
        return None

    diag_dir = _pick("diagnostics_dir")
    run_json_path = _pick("run_json")
    agent_stdout_path = _pick("agent_stdout")
    runner_log_path = _pick("runner_log")

    if not diag_dir and run_json_path:
        diag_dir = str(Path(str(run_json_path)).parent)

    turn_source = stdout_text or ""
    if agent_stdout_path and Path(str(agent_stdout_path)).exists():
        turn_source = Path(str(agent_stdout_path)).read_text(encoding="utf-8", errors="replace")

    turn_re = re.compile(r"Turn\s+(\d+)/(\d+)")
    err_re = re.compile(
        r"(Error code:\s*429|RateLimitError|APITimeoutError|timed out|failed 3 consecutive times)",
        re.I,
    )
    max_turn = 0
    first_provider_error_turn: int | None = None
    cur_turn = 0
    for line in turn_source.splitlines():
        mt = turn_re.search(line)
        if mt:
            cur_turn = int(mt.group(1))
            max_turn = max(max_turn, cur_turn)
        if first_provider_error_turn is None and err_re.search(line):
            first_provider_error_turn = cur_turn

    utc_started_at: str | None = None
    for candidate in (diag_dir, run_json_path):
        if candidate:
            m_ts = re.search(r"-(\d{8}T\d{6}_\d+Z)-", str(candidate))
            if m_ts:
                utc_started_at = m_ts.group(1)
                break

    rj: dict[str, Any] = {}
    if run_json_path and Path(str(run_json_path)).exists():
        try:
            loaded = json.loads(Path(str(run_json_path)).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                rj = loaded
        except (OSError, json.JSONDecodeError):
            rj = {}

    calls_raw = rj.get("calls")
    llm_calls = len(calls_raw) if isinstance(calls_raw, list) else (int(calls_raw) if calls_raw is not None else None)
    prompt_tokens = int(rj["prompt_tokens_total"]) if rj.get("prompt_tokens_total") is not None else None
    completion_tokens = int(rj["completion_tokens_total"]) if rj.get("completion_tokens_total") is not None else None
    total_tokens = (
        int(rj["total_tokens"])
        if rj.get("total_tokens") is not None
        else ((prompt_tokens + completion_tokens) if (prompt_tokens is not None and completion_tokens is not None) else None)
    )
    latency_ms_total = int(rj["latency_ms_total"]) if rj.get("latency_ms_total") is not None else None

    return {
        "turn_count": max_turn,
        "first_provider_error_turn": first_provider_error_turn,
        "utc_started_at": utc_started_at,
        "llm_calls": llm_calls,
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms_total": latency_ms_total,
        "diagnostics_dir": str(diag_dir) if diag_dir else None,
        "run_json": str(run_json_path) if run_json_path else None,
        "agent_stdout": str(agent_stdout_path) if agent_stdout_path else None,
        "runner_log": str(runner_log_path) if runner_log_path else None,
    }


def build_run_record(
    *,
    experiment: str,
    model: str,
    benchmark: str,
    seed: int,
    arm: dict[str, Any],
    attempt_label: str,
    raw_summary: dict[str, Any],
    stdout_text: str,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Normalize m8_runner output into versioned ablation schema v1."""
    res = raw_summary.get("result", raw_summary)
    turns = extract_turn_metrics(stdout_text)
    telemetry = extract_forensic_telemetry(raw_summary, stdout_text)
    guard_lines = res.get("guard_event_lines") or []

    raw_outcome = str(
        res.get("outcome")
        or (raw_summary.get("record") or {}).get("outcome")
        or ("INVALID" if raw_summary.get("invalid") else "UNKNOWN")
    )
    timed_out = bool(res.get("timed_out", False) or raw_outcome == "TIMEOUT")
    provider_error = bool(
        res.get("provider_error", False)
        or raw_outcome == "PROVIDER_ERROR"
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "run_id": f"{arm['name']}-s{seed}-{attempt_label}",
        "benchmark": benchmark,
        "seed": seed,
        "arm": arm["name"],
        "state_model_guidance": bool(arm["enable_state_model_template"]),
        "call_signature_guard": bool(arm["enable_call_signature_guard"]),
        "model": model,
        "outcome": raw_outcome,
        "oracle_passed": bool(res.get("oracle_passed", False)),
        "post_test_passed": bool(res.get("post_test_passed", False)),
        "post_tests_passed_count": int(res.get("post_tests_passed_count") or 0),
        "post_tests_failed_count": int(res.get("post_tests_failed_count") or 0),
        "elapsed_s": float(res.get("elapsed_s") or 0.0),
        "timed_out": timed_out,
        "provider_error": provider_error,
        "rewrite_attempted": bool(res.get("rewrite_attempted", False)),
        "rewrite_validated": bool(res.get("rewrite_validated", False)),
        "rewrite_rejected": bool(res.get("rewrite_rejected", False)),
        "marker_ok": bool(res.get("marker_ok", False)),
        "marker_count": int(res.get("marker_count") or 0),
        "marker_before_first_action": bool(res.get("marker_before_first_action", False)),
        "guard_count": len(guard_lines),
        "turn_count": telemetry["turn_count"],
        "first_provider_error_turn": telemetry["first_provider_error_turn"],
        "utc_started_at": telemetry["utc_started_at"],
        "llm_calls": telemetry["llm_calls"],
        "prompt_tokens_total": telemetry["prompt_tokens_total"],
        "completion_tokens_total": telemetry["completion_tokens_total"],
        "total_tokens": telemetry["total_tokens"],
        "latency_ms_total": telemetry["latency_ms_total"],
        "diagnostics_dir": telemetry["diagnostics_dir"],
        "run_json": telemetry["run_json"],
        "agent_stdout": telemetry["agent_stdout"],
        "runner_log": telemetry["runner_log"],
        "first_mutating_action_turn": turns["first_mutating_action_turn"],
        "first_pytest_turn": turns["first_pytest_turn"],
        "trajectory_hash": res.get("trajectory_hash"),
        "effective_config": extract_effective_config(raw_summary, env_overrides),
        "invalid": bool(raw_summary.get("invalid", False) or raw_summary.get("harness_error")),
        "invalid_reasons": list(res.get("invalid_reasons") or ([raw_summary["harness_error"]] if raw_summary.get("harness_error") else [])),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def execute_single_run(
    *,
    config: dict[str, Any],
    benchmark: str,
    arm: dict[str, Any],
    seed: int,
    attempt_label: str,
) -> tuple[dict[str, Any], bool]:
    """Execute one run via m8_runner with arm-specific environment toggles."""
    prev_smt = os.environ.get("ENABLE_STATE_MODEL_TEMPLATE")
    prev_csg = os.environ.get("ENABLE_CALL_SIGNATURE_GUARD")
    prev_model = os.environ.get("BENCHMARK_MODEL")

    os.environ["ENABLE_STATE_MODEL_TEMPLATE"] = "1" if arm["enable_state_model_template"] else "0"
    os.environ["ENABLE_CALL_SIGNATURE_GUARD"] = "1" if arm["enable_call_signature_guard"] else "0"
    os.environ["BENCHMARK_MODEL"] = config["model"]

    try:
        flag = "1" if arm["enable_state_model_template"] else "0"
        raw = m8_runner.run_one(
            seed,
            flag,
            attempt=f"{config['experiment']}_{arm['name']}_{attempt_label}",
        )
    finally:
        for k, v in (
            ("ENABLE_STATE_MODEL_TEMPLATE", prev_smt),
            ("ENABLE_CALL_SIGNATURE_GUARD", prev_csg),
            ("BENCHMARK_MODEL", prev_model),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    res = raw.get("result", raw)
    run_json_path = res.get("run_json")
    if run_json_path and Path(run_json_path).exists():
        rj = json.loads(Path(run_json_path).read_text(encoding="utf-8"))
        res["_diagnostics_config"] = rj.get("config")
    stdout_path = res.get("agent_stdout")
    stdout_text = Path(stdout_path).read_text(encoding="utf-8") if stdout_path and Path(stdout_path).exists() else ""

    record = build_run_record(
        experiment=config["experiment"],
        model=config["model"],
        benchmark=benchmark,
        seed=seed,
        arm=arm,
        attempt_label=attempt_label,
        raw_summary=raw,
        stdout_text=stdout_text,
        env_overrides=resolve_arm_ablation_env(arm),
    )
    harness_error = bool(raw.get("harness_error", False))
    return record, harness_error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled M8.2 ablation experiment.")
    parser.add_argument("--config", type=Path, default=Path("experiments/m8_2_ablation.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/m8_2_ablation/runs"))
    parser.add_argument("--arms", nargs="*", help="Optional subset of arm names to run.")
    parser.add_argument("--seeds", type=int, nargs="*", help="Optional subset of seeds to run.")
    parser.add_argument("--cooldown-s", type=float, default=15.0, help="Cooldown between runs in seconds.")
    parser.add_argument(
        "--max-consecutive-provider-errors",
        type=int,
        default=None,
        help="Abort batch after N consecutive PROVIDER_ERROR runs (defaults to retry_policy or 3).",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose primary JSON already exists.")
    parser.add_argument("--interleave", action="store_true", help="Interleave arms per seed (seed-major order).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned matrix and exit.")
    parser.add_argument("--execute", action="store_true", help="Authorize live execution of planned benchmark runs.")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    arms = [a for a in config["arms"] if not args.arms or a["name"] in args.arms]
    validate_arm_specs(arms)
    seeds = list(dict.fromkeys(args.seeds)) if args.seeds else list(config["seeds"])
    retry_policy = config.get("retry_policy", {})
    retry_invalid_once = bool(retry_policy.get("retry_invalid_once", True))
    max_harness_errs = int(retry_policy.get("stop_after_consecutive_harness_errors", 2))
    max_provider_errs = int(
        args.max_consecutive_provider_errors
        if args.max_consecutive_provider_errors is not None
        else retry_policy.get("stop_after_consecutive_provider_errors", 3)
    )
    benchmarks = list(config["benchmarks"])

    if args.interleave:
        plan = [(b, a, s) for b in benchmarks for s in seeds for a in arms]
    else:
        plan = [(b, a, s) for b in benchmarks for a in arms for s in seeds]

    if args.dry_run or not args.execute:
        cfg_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
        print(f"Config: {args.config} (sha256={cfg_sha}, retry_invalid_once={retry_invalid_once})")
        print(f"Out-dir: {args.out_dir} (interleave={args.interleave})")
        for b, a, s in plan:
            print(f"DRY-RUN: {a['name']}-s{s} ({b})")
        print(f"Total planned primary runs: {len(plan)}")
        if not args.dry_run and not args.execute:
            print("Execution gated: pass --execute to authorize live benchmark runs.")
        return 0

    if not os.environ.get("ZAI_API_KEY", "").strip():
        print("Aborting: ZAI_API_KEY is unset or empty in this shell.", file=sys.stderr)
        return 2

    pre_checkpoint = run_pre_execution_checkpoint(
        out_dir=args.out_dir,
        config_path=args.config,
        experiment=config["experiment"],
        model=config["model"],
        arms=arms,
        seeds=seeds,
        plan=plan,
        interleave=args.interleave,
        retry_policy=retry_policy,
    )

    consecutive_harness_errors = 0
    consecutive_provider_errors = 0
    first_seed_records: list[dict[str, Any]] = []
    parity_checked = False
    completed_primaries = 0
    skipped_primaries = 0
    exit_code = 0
    try:
        for benchmark, arm, seed in plan:
            primary_path = args.out_dir / f"{arm['name']}-s{seed}-primary.json"
            if args.skip_existing and primary_path.exists():
                skipped_primaries += 1
                print(f"[skip] {primary_path.name}", file=sys.stderr)
                continue

            if not parity_checked and seed != seeds[0] and len(first_seed_records) == len(arms):
                verify_triplet_config_parity(first_seed_records, arms)
                parity_checked = True

            record, harness_err = execute_single_run(
                config=config,
                benchmark=benchmark,
                arm=arm,
                seed=seed,
                attempt_label="primary",
            )
            atomic_write_json(args.out_dir / f"{record['run_id']}.json", record)
            completed_primaries += 1
            if not parity_checked and seed == seeds[0]:
                first_seed_records.append(record)
                if len(first_seed_records) == len(arms):
                    verify_triplet_config_parity(first_seed_records, arms)
                    parity_checked = True
            print(
                f"[primary] {record['run_id']}: outcome={record['outcome']} "
                f"oracle={record['oracle_passed']} invalid={record['invalid']} "
                f"elapsed={record['elapsed_s']:.1f}s",
                file=sys.stderr,
            )

            if record.get("outcome") == "INVALID_ENV":
                print("Aborting immediately: INVALID_ENV encountered.", file=sys.stderr)
                exit_code = 2
                break
            if harness_err:
                consecutive_harness_errors += 1
                if consecutive_harness_errors >= max_harness_errs:
                    print(f"Aborting: {consecutive_harness_errors} consecutive harness errors.", file=sys.stderr)
                    exit_code = 2
                    break
            else:
                consecutive_harness_errors = 0

            latest_rec = record
            if record.get("provider_error"):
                consecutive_provider_errors += 1
            else:
                consecutive_provider_errors = 0

            if max_provider_errs > 0 and consecutive_provider_errors >= max_provider_errs:
                print(
                    f"Aborting: {consecutive_provider_errors} consecutive provider errors.",
                    file=sys.stderr,
                )
                exit_code = 3
                break

            if record["invalid"] and retry_invalid_once:
                backoff_mult = min(2 ** consecutive_provider_errors, 8) if record.get("provider_error") else 1
                cooldown = args.cooldown_s * backoff_mult
                if cooldown > 0:
                    time.sleep(cooldown)
                retry_rec, retry_harness_err = execute_single_run(
                    config=config,
                    benchmark=benchmark,
                    arm=arm,
                    seed=seed,
                    attempt_label="retry1",
                )
                atomic_write_json(args.out_dir / f"{retry_rec['run_id']}.json", retry_rec)
                print(
                    f"[retry1] {retry_rec['run_id']}: outcome={retry_rec['outcome']} "
                    f"oracle={retry_rec['oracle_passed']} invalid={retry_rec['invalid']} "
                    f"elapsed={retry_rec['elapsed_s']:.1f}s",
                    file=sys.stderr,
                )
                latest_rec = retry_rec
                if retry_rec.get("outcome") == "INVALID_ENV":
                    print("Aborting immediately: INVALID_ENV encountered on retry.", file=sys.stderr)
                    exit_code = 2
                    break
                if retry_harness_err:
                    consecutive_harness_errors += 1
                    if consecutive_harness_errors >= max_harness_errs:
                        print(f"Aborting: {consecutive_harness_errors} consecutive harness errors.", file=sys.stderr)
                        exit_code = 2
                        break
                if retry_rec.get("provider_error"):
                    consecutive_provider_errors += 1
                else:
                    consecutive_provider_errors = 0
                if max_provider_errs > 0 and consecutive_provider_errors >= max_provider_errs:
                    print(
                        f"Aborting: {consecutive_provider_errors} consecutive provider errors.",
                        file=sys.stderr,
                    )
                    exit_code = 3
                    break

            if args.cooldown_s > 0:
                backoff_mult = min(2 ** consecutive_provider_errors, 8) if latest_rec.get("provider_error") else 1
                time.sleep(args.cooldown_s * backoff_mult)
    except KeyboardInterrupt:
        exit_code = 130
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        record_post_execution_snapshot(
            out_dir=args.out_dir,
            pre_checkpoint=pre_checkpoint,
            exit_code=exit_code,
            completed_primaries=completed_primaries,
            skipped_primaries=skipped_primaries,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
