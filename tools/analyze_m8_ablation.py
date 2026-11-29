#!/usr/bin/env python3
"""Aggregate M8.2 ablation run records with explicit primary/retry and seed denominators."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _rate(num: int, den: int) -> float:
    return round(num / den, 3) if den > 0 else 0.0


def summarize_attempt_slice(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a homogeneous slice of attempts (e.g., all primary runs or all retry1 runs)."""
    n_total = len(records)
    timeouts = sum(1 for r in records if r.get("timed_out"))
    provider_errs = sum(1 for r in records if r.get("provider_error"))
    invalid_runs = sum(1 for r in records if r.get("invalid"))
    valid = [r for r in records if not r.get("invalid")]
    n_valid = len(valid)

    oracle_passes = sum(1 for r in records if r.get("oracle_passed"))
    post_test_passes = sum(1 for r in records if r.get("post_test_passed"))
    rewrite_attempts = sum(1 for r in records if r.get("rewrite_attempted"))
    rewrite_validations = sum(1 for r in records if r.get("rewrite_validated"))
    rewrite_rejections = sum(1 for r in records if r.get("rewrite_rejected"))
    guard_interventions = sum(1 for r in records if int(r.get("guard_count", 0)) > 0)

    all_runtimes = [float(r["elapsed_s"]) for r in records if r.get("elapsed_s") is not None]
    valid_runtimes = [float(r["elapsed_s"]) for r in valid if r.get("elapsed_s") is not None]
    mut_turns = [int(r["first_mutating_action_turn"]) for r in records if r.get("first_mutating_action_turn") is not None]
    pytest_turns = [int(r["first_pytest_turn"]) for r in records if r.get("first_pytest_turn") is not None]

    return {
        "attempts": n_total,
        "valid_runs": n_valid,
        "oracle_passes": oracle_passes,
        "oracle_pass_rate_total": _rate(oracle_passes, n_total),
        "oracle_pass_rate_valid": _rate(oracle_passes, n_valid),
        "post_test_pass_rate_total": _rate(post_test_passes, n_total),
        "timeout_count": timeouts,
        "timeout_rate": _rate(timeouts, n_total),
        "provider_error_count": provider_errs,
        "provider_error_rate": _rate(provider_errs, n_total),
        "invalid_count": invalid_runs,
        "invalid_rate": _rate(invalid_runs, n_total),
        "rewrite_attempt_rate": _rate(rewrite_attempts, n_total),
        "rewrite_validation_rate": _rate(rewrite_validations, n_total),
        "rewrite_rejection_rate": _rate(rewrite_rejections, n_total),
        "guard_intervention_rate": _rate(guard_interventions, n_total),
        "mean_runtime_all_s": round(statistics.mean(all_runtimes), 1) if all_runtimes else 0.0,
        "median_runtime_all_s": round(statistics.median(all_runtimes), 1) if all_runtimes else 0.0,
        "mean_runtime_valid_s": round(statistics.mean(valid_runtimes), 1) if valid_runtimes else None,
        "mean_first_mutating_turn": round(statistics.mean(mut_turns), 2) if mut_turns else None,
        "mean_first_pytest_turn": round(statistics.mean(pytest_turns), 2) if pytest_turns else None,
    }


def analyze_directory(runs_dir: Path, config_path: Path | None = None) -> dict[str, Any]:
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(runs_dir.glob("*.json"))
    ]
    if not records:
        raise FileNotFoundError(f"No JSON run files found in {runs_dir}")

    experiment = records[0].get("experiment", "m8_2_ablation")
    arm_order: list[str] = []
    if config_path and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        experiment = cfg.get("experiment", experiment)
        arm_order = [a["name"] for a in cfg.get("arms", [])]

    seen_arms = list(dict.fromkeys([*arm_order, *(r["arm"] for r in records)]))

    arms_summary: dict[str, Any] = {}
    for arm_name in seen_arms:
        arm_all = [r for r in records if r["arm"] == arm_name]
        if not arm_all:
            continue
        primary = [r for r in arm_all if r["run_id"].endswith("-primary")]
        retries = [r for r in arm_all if not r["run_id"].endswith("-primary")]
        arms_summary[arm_name] = {
            "primary": summarize_attempt_slice(primary),
            "retry": summarize_attempt_slice(retries) if retries else None,
            "all_attempts": summarize_attempt_slice(arm_all),
        }

    return {
        "experiment": experiment,
        "arms": arms_summary,
    }


def format_table(summary: dict[str, Any]) -> str:
    header = (
        f"{'ARM':<15} {'SLICE':<7} {'N':>2} {'VALID':>5} {'PASS':>4} "
        f"{'TMO':>3} {'PASS%(N)':>8} {'REWR%':>6} {'GUARD%':>6} {'MEAN_ALL_S':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for arm_name, data in summary["arms"].items():
        for slice_name in ("primary", "retry"):
            s = data.get(slice_name)
            if not s or s["attempts"] == 0:
                continue
            lines.append(
                f"{arm_name:<15} "
                f"{slice_name:<7} "
                f"{s['attempts']:>2d} "
                f"{s['valid_runs']:>5d} "
                f"{s['oracle_passes']:>4d} "
                f"{s['timeout_count']:>3d} "
                f"{s['oracle_pass_rate_total'] * 100:>8.1f} "
                f"{s['rewrite_attempt_rate'] * 100:>6.1f} "
                f"{s['guard_intervention_rate'] * 100:>6.1f} "
                f"{s['mean_runtime_all_s']:>10.1f}"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze M8.2 ablation run records.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/m8_2_ablation/runs"))
    parser.add_argument("--config", type=Path, default=Path("experiments/m8_2_ablation.json"))
    parser.add_argument("--out", type=Path, default=Path("results/m8_2_ablation_summary.json"))
    args = parser.parse_args()

    summary = analyze_directory(args.runs_dir, args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    print(format_table(summary))
    print(f"\nWrote summary to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
