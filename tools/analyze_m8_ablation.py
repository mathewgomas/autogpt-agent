#!/usr/bin/env python3
"""Aggregate M8.2 ablation run records by cohort and per-seed row."""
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

    oracle_passes = sum(1 for r in records if not r.get("invalid") and r.get("oracle_passed"))
    raw_oracle_passes = sum(1 for r in records if r.get("oracle_passed"))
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
        "raw_oracle_passes": raw_oracle_passes,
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




def select_effective_seed_runs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select one effective record per (arm, seed): always keep a valid primary over any retry."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["arm"], int(r["seed"])), []).append(r)

    effective: list[dict[str, Any]] = []
    for (_, _), group in sorted(grouped.items()):
        primaries = [r for r in group if r["run_id"].endswith("-primary")]
        retries = sorted(
            [r for r in group if not r["run_id"].endswith("-primary")],
            key=lambda x: x["run_id"],
        )
        if primaries:
            p = primaries[0]
            if not p.get("invalid"):
                effective.append(p)
                continue
            valid_retry = next((r for r in retries if not r.get("invalid")), None)
            effective.append(valid_retry if valid_retry is not None else p)
        elif retries:
            valid_retry = next((r for r in retries if not r.get("invalid")), None)
            effective.append(valid_retry if valid_retry is not None else retries[0])
    return effective


def _summarize_records(
    records: list[dict[str, Any]],
    arm_order: list[str],
) -> dict[str, Any]:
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
    return arms_summary


def analyze_directory(
    runs_dir: Path,
    config_path: Path | None = None,
    seed_filter: set[int] | None = None,
) -> dict[str, Any]:
    records = [
        d
        for p in sorted(runs_dir.glob("*.json"))
        if not p.name.startswith(("checkpoint_", "config"))
        for d in [json.loads(p.read_text(encoding="utf-8"))]
        if "run_id" in d and "arm" in d and "seed" in d
    ]
    if seed_filter is not None:
        records = [r for r in records if int(r["seed"]) in seed_filter]
    if not records:
        raise FileNotFoundError(f"No matching JSON run files found in {runs_dir}")

    experiment = records[0].get("experiment", "m8_2_ablation")
    arm_order: list[str] = []
    if config_path and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        experiment = cfg.get("experiment", experiment)
        arm_order = [a["name"] for a in cfg.get("arms", [])]

    pilot_seeds = {1, 3, 5}
    followup_seeds = {2, 4, 6, 7, 8}
    pilot_records = [r for r in records if int(r["seed"]) in pilot_seeds]
    followup_records = [r for r in records if int(r["seed"]) in followup_seeds]

    return {
        "experiment": experiment,
        "arms": _summarize_records(records, arm_order),
        "effective_arms": _summarize_records(select_effective_seed_runs(records), arm_order),
        "cohorts": {
            "pilot_1_3_5": _summarize_records(pilot_records, arm_order) if pilot_records else {},
            "followup_2_4_6_7_8": _summarize_records(followup_records, arm_order) if followup_records else {},
        },
        "per_seed_rows": sorted(
            [
                {
                    "seed": int(r["seed"]),
                    "arm": r["arm"],
                    "slice": "primary" if r["run_id"].endswith("-primary") else r["run_id"].rsplit("-", 1)[-1],
                    "outcome": r["outcome"],
                    "oracle_passed": bool(r["oracle_passed"]),
                    "post_tests": (
                        f"{r['post_tests_passed_count']}/{r['post_tests_passed_count'] + r['post_tests_failed_count']}"
                        if r.get("post_tests_passed_count") is not None and r.get("post_tests_failed_count") is not None
                        else "None"
                    ),
                    "timed_out": bool(r["timed_out"]),
                    "marker_count": int(r["marker_count"]),
                    "rewrite_attempted": bool(r["rewrite_attempted"]),
                    "guard_count": int(r["guard_count"]),
                    "elapsed_s": float(r["elapsed_s"]),
                    "effective_config": r.get("effective_config"),
                }
                for r in records
            ],
            key=lambda x: (x["seed"], x["arm"], x["slice"]),
        ),
    }


def _format_arms_block(arms_dict: dict[str, Any]) -> list[str]:
    header = (
        f"{'ARM':<15} {'SLICE':<7} {'N':>2} {'VALID':>5} {'PASS':>4} "
        f"{'TMO':>3} {'PASS%(N)':>8} {'TMO%':>6} {'REWR%':>6} {'GUARD%':>6} {'MEAN_ALL_S':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for arm_name, data in arms_dict.items():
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
                f"{s['timeout_rate'] * 100:>6.1f} "
                f"{s['rewrite_attempt_rate'] * 100:>6.1f} "
                f"{s['guard_intervention_rate'] * 100:>6.1f} "
                f"{s['mean_runtime_all_s']:>10.1f}"
            )
    return lines


def format_table(summary: dict[str, Any]) -> str:
    sections: list[str] = ["=== DIRECTORY SUMMARY (ALL INCLUDED SEEDS) ===", *_format_arms_block(summary["arms"])]
    for label, key in (
        ("=== COHORT 1: PILOT (SEEDS 1, 3, 5) ===", "pilot_1_3_5"),
        ("=== COHORT 2: FOLLOW-UP (SEEDS 2, 4, 6, 7, 8) ===", "followup_2_4_6_7_8"),
    ):
        cohort_data = summary.get("cohorts", {}).get(key)
        if cohort_data:
            sections.extend(["", label, *_format_arms_block(cohort_data)])
            if key == "pilot_1_3_5":
                sections.append("Note: Pilot (seeds 1, 3, 5) validator state is unknown (ENABLE_CALL_SIGNATURE_GUARD defaulted to 1 and was unrecorded); treat pilot as hint on/off, validator uncontrolled.")
    return "\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze M8.2 ablation run records.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/m8_2_ablation/runs"))
    parser.add_argument("--config", type=Path, default=Path("experiments/m8_2_ablation.json"))
    parser.add_argument("--out", type=Path, default=Path("results/m8_2_ablation_summary.json"))
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Optional subset of seeds to analyze.")
    args = parser.parse_args()

    seed_filter = set(args.seeds) if args.seeds else None
    summary = analyze_directory(args.runs_dir, args.config, seed_filter=seed_filter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    print(format_table(summary))
    print(f"\nWrote summary to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
