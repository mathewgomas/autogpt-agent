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



TRACKED_ENV_KEYS = (
    "ENABLE_STATE_MODEL_TEMPLATE",
    "ENABLE_CALL_SIGNATURE_GUARD",
    "ENABLE_CASE_FIX_TEMPLATE",
    "ENABLE_REPAIR_PLAN",
)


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
        exp_tpl = "1" if arm_spec.get("enable_state_model_template") else "0"
        exp_grd = "1" if arm_spec.get("enable_call_signature_guard") else "0"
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
        env_overrides={
            "ENABLE_STATE_MODEL_TEMPLATE": "1" if arm["enable_state_model_template"] else "0",
            "ENABLE_CALL_SIGNATURE_GUARD": "1" if arm["enable_call_signature_guard"] else "0",
        },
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
    if not args.dry_run and not os.environ.get("ZAI_API_KEY", "").strip():
        raise SystemExit("ZAI_API_KEY not set; aborting before any run")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    arms = [a for a in config["arms"] if not args.arms or a["name"] in args.arms]
    seeds = list(dict.fromkeys(args.seeds)) if args.seeds else list(config["seeds"])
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

    if not os.environ.get("ZAI_API_KEY", "").strip():
        print("Aborting: ZAI_API_KEY is unset or empty in this shell.", file=sys.stderr)
        return 2

    consecutive_harness_errors = 0
    first_seed_records: list[dict[str, Any]] = []
    parity_checked = False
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
            return 2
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
