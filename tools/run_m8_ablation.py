#!/usr/bin/env python3
"""Configuration-driven runner for the M8.2 state-model & signature-guard ablation."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
) -> dict[str, Any]:
    """Normalize m8_runner output into versioned ablation schema v1."""
    res = raw_summary.get("result", raw_summary)
    turns = extract_turn_metrics(stdout_text)
    guard_lines = res.get("guard_event_lines") or []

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
        "outcome": res.get("outcome") or (raw_summary.get("record") or {}).get("outcome"),
        "oracle_passed": bool(res.get("oracle_passed", False)),
        "post_test_passed": bool(res.get("post_test_passed", False)),
        "post_tests_passed_count": int(res.get("post_tests_passed_count") or 0),
        "post_tests_failed_count": int(res.get("post_tests_failed_count") or 0),
        "elapsed_s": float(res.get("elapsed_s") or 0.0),
        "timed_out": bool(res.get("timed_out", False)),
        "provider_error": res.get("provider_error"),
        "rewrite_attempted": bool(res.get("rewrite_attempted", False)),
        "rewrite_validated": bool(res.get("rewrite_validated", False)),
        "rewrite_rejected": bool(res.get("rewrite_rejected", False)),
        "marker_ok": bool(res.get("marker_ok", False)),
        "marker_count": int(res.get("marker_count") or 0),
        "marker_before_first_action": bool(res.get("marker_before_first_action", False)),
        "guard_count": len(guard_lines),
        "first_mutating_action_turn": turns["first_mutating_action_turn"],
        "first_pytest_turn": turns["first_pytest_turn"],
        "trajectory_hash": res.get("trajectory_hash"),
        "effective_config": {
            "ENABLE_STATE_MODEL_TEMPLATE": "1" if arm["enable_state_model_template"] else "0",
            "ENABLE_CALL_SIGNATURE_GUARD": "1" if arm["enable_call_signature_guard"] else "0",
            "BENCHMARK_MODEL": model,
            "diagnostics_config": res.get("_diagnostics_config"),
        },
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
    )
    harness_error = bool(raw.get("harness_error", False))
    return record, harness_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M8.2 configuration-driven ablation.")
    parser.add_argument("--config", type=Path, default=Path("experiments/m8_2_ablation.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/m8_2_ablation/runs"))
    parser.add_argument("--arms", nargs="*", help="Optional subset of arm names to run.")
    parser.add_argument("--seeds", nargs="*", type=int, help="Optional subset of seeds to run.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose output JSON already exists.")
    parser.add_argument("--rerun-invalid", action="store_true", help="Re-run existing records marked invalid=True.")
    parser.add_argument("--cooldown-s", type=float, default=15.0, help="Seconds to sleep between runs (4x on provider_error).")
    parser.add_argument("--interleave", action="store_true", help="Interleave arms per seed (seed-major order).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned matrix and exit.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    arms = [a for a in config["arms"] if not args.arms or a["name"] in args.arms]
    seeds = [s for s in config["seeds"] if not args.seeds or s in args.seeds]
    retry_policy = config.get("retry_policy", {})
    retry_invalid_once = bool(retry_policy.get("retry_invalid_once", True))
    max_harness_errs = int(retry_policy.get("stop_after_consecutive_harness_errors", 2))

    if args.interleave:
        plan = [(b, arm, seed) for b in config["benchmarks"] for seed in seeds for arm in arms]
    else:
        plan = [(b, arm, seed) for b in config["benchmarks"] for arm in arms for seed in seeds]
    if args.dry_run:
        for b, arm, seed in plan:
            print(
                f"{arm['name']}-s{seed}-primary | benchmark={b} "
                f"guidance={arm['enable_state_model_template']} guard={arm['enable_call_signature_guard']}"
            )
        print(f"Total planned primary runs: {len(plan)}")
        return 0

    consecutive_harness_errors = 0
    for benchmark, arm, seed in plan:
        primary_path = args.out_dir / f"{arm['name']}-s{seed}-primary.json"
        if args.skip_existing and primary_path.exists():
            existing = json.loads(primary_path.read_text(encoding="utf-8"))
            retry_path = args.out_dir / f"{arm['name']}-s{seed}-retry1.json"
            has_valid_retry = retry_path.exists() and not json.loads(retry_path.read_text(encoding="utf-8")).get("invalid", False)
            if not args.rerun_invalid or not existing.get("invalid", False) or has_valid_retry:
                print(f"[skip]    {primary_path.stem} already exists", file=sys.stderr)
                continue
        record, harness_err = execute_single_run(
            config=config,
            benchmark=benchmark,
            arm=arm,
            seed=seed,
            attempt_label="primary",
        )
        atomic_write_json(args.out_dir / f"{record['run_id']}.json", record)
        print(
            f"[primary] {record['run_id']}: outcome={record['outcome']} "
            f"oracle={record['oracle_passed']} invalid={record['invalid']} "
            f"elapsed={record['elapsed_s']:.1f}s",
            file=sys.stderr,
        )

        if harness_err:
            consecutive_harness_errors += 1
            if consecutive_harness_errors >= max_harness_errs:
                print(
                    f"Aborting: {consecutive_harness_errors} consecutive harness errors.",
                    file=sys.stderr,
                )
                return 2
        else:
            consecutive_harness_errors = 0
        if args.cooldown_s > 0:
            time.sleep(args.cooldown_s * (4.0 if record.get("provider_error") else 1.0))

        if record["invalid"] and retry_invalid_once:
            wait_s = args.cooldown_s * (4.0 if record.get("provider_error") else 1.0)
            if wait_s > 0:
                time.sleep(wait_s)
            retry_rec, retry_herr = execute_single_run(
                config=config,
                benchmark=benchmark,
                arm=arm,
                seed=seed,
                attempt_label="retry1",
            )
            atomic_write_json(args.out_dir / f"{retry_rec['run_id']}.json", retry_rec)
            print(
                f"[retry1]  {retry_rec['run_id']}: outcome={retry_rec['outcome']} "
                f"oracle={retry_rec['oracle_passed']} invalid={retry_rec['invalid']} "
                f"elapsed={retry_rec['elapsed_s']:.1f}s",
                file=sys.stderr,
            )
            if retry_herr:
                consecutive_harness_errors += 1
                if consecutive_harness_errors >= max_harness_errs:
                    return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
