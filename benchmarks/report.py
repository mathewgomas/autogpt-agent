"""Summarize JSONL benchmark archives with trajectory diversity and saturation status."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.archive import DEFAULT_RESULTS_DIR
from benchmarks.runner import OUTCOME_FAIL, OUTCOME_PASS

VALID_OUTCOMES = {OUTCOME_PASS, OUTCOME_FAIL}


def load_records(benchmark: str, results_dir: Path = DEFAULT_RESULTS_DIR) -> List[Dict[str, Any]]:
    """Read all JSONL entries for `benchmark`."""
    path = Path(results_dir) / f"{benchmark}.jsonl"
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def summarize_benchmark(
    benchmark: str,
    records: List[Dict[str, Any]],
    *,
    model: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute pass rate, distinct trajectory count, and saturation classification."""
    filtered = [
        r
        for r in records
        if (model is None or r.get("model") == model)
        and (provider is None or (r.get("provider") or "ollama") == provider)
    ]
    valid = [r for r in filtered if r.get("outcome") in VALID_OUTCOMES]
    invalid = [r for r in filtered if r.get("outcome") not in VALID_OUTCOMES]
    passes = [r for r in valid if r.get("outcome") == OUTCOME_PASS]
    det_passes = [r for r in passes if bool(r.get("deterministic_fix"))]
    pure_passes = [r for r in passes if not bool(r.get("deterministic_fix"))]

    valid_count = len(valid)
    pass_count = len(passes)
    det_pass_count = len(det_passes)
    pure_pass_count = len(pure_passes)
    pass_rate = round((pass_count / valid_count) * 100, 1) if valid_count else 0.0
    pure_pass_rate = round((pure_pass_count / valid_count) * 100, 1) if valid_count else 0.0

    trajectories = {
        str(r["trajectory_hash"])
        for r in valid
        if r.get("trajectory_hash")
    }

    if valid_count >= 5 and pass_count == valid_count:
        status = "ceiling"
    elif valid_count >= 5 and pass_count == 0:
        status = "floor"
    elif valid_count >= 3 and 10.0 < pass_rate < 90.0:
        status = "discriminating"
    else:
        status = "active"

    return {
        "benchmark": benchmark,
        "total_runs": len(filtered),
        "valid_runs": valid_count,
        "invalid_runs": len(invalid),
        "passes": pass_count,
        "pure_model_passes": pure_pass_count,
        "deterministic_passes": det_pass_count,
        "pass_rate": pass_rate,
        "pure_model_pass_rate": pure_pass_rate,
        "distinct_trajectories": len(trajectories),
        "status": status,
    }


def format_report(summary: Dict[str, Any]) -> str:
    """Format a benchmark summary dictionary as human-readable CLI output."""
    lines = [
        f"Benchmark: {summary['benchmark']}",
        "",
        f"Valid runs: {summary['valid_runs']} (invalid: {summary['invalid_runs']})",
        f"Passes: {summary['passes']}"
        + (
            f" (pure-model: {summary['pure_model_passes']}, deterministic_fix: {summary['deterministic_passes']})"
            if summary.get("deterministic_passes", 0) > 0
            else ""
        ),
        f"Pass rate: {summary['pass_rate']:g}%"
        + (
            f" (pure-model: {summary['pure_model_pass_rate']:g}%)"
            if summary.get("deterministic_passes", 0) > 0
            else ""
        ),
        "",
        f"Distinct trajectories: {summary['distinct_trajectories']}",
        "",
        f"Status: {summary['status']}",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize archived benchmark results.")
    parser.add_argument("benchmark", nargs="?", default=None, help="Benchmark name (omit for all)")
    parser.add_argument("--model", default=None, help="Filter records to a specific model")
    parser.add_argument("--provider", default=None, help="Filter records to a specific provider (e.g. z.ai, ollama)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    if args.benchmark:
        names = [args.benchmark]
    else:
        names = sorted(p.stem for p in Path(args.results_dir).glob("*.jsonl"))

    if not names:
        print("No archived benchmark results found.")
        return 0

    blocks: List[str] = []
    for name in names:
        recs = load_records(name, results_dir=args.results_dir)
        summary = summarize_benchmark(name, recs, model=args.model, provider=args.provider)
        blocks.append(format_report(summary))

    print("\n---\n".join(blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
