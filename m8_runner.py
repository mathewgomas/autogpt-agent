import ast
import contextlib
import json
import os
import re
import time
from pathlib import Path

from benchmarks.runner import run_benchmark

BASE = Path("/tmp/m8_experiment")
MARKER = "M8_STATE_MODEL_HINT_V1 present in outgoing request"

FIXED_ENV = {
    "ENABLE_REPAIR_PLAN": "0",
    "ENABLE_CASE_FIX_TEMPLATE": "0",
    "ENABLE_TRACE_PROMPT": "0",
    "LLM_TIMEOUT": "180",
}


def find_run_json(results, trajectory_hash):
    if not trajectory_hash:
        return None, None

    matches = []
    for path in (results / "diagnostics").glob("*/run.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("trajectory_hash") == trajectory_hash:
            matches.append((path, data))

    if len(matches) > 1:
        raise RuntimeError(
            f"Expected one run.json for {trajectory_hash}, found {len(matches)}"
        )
    return matches[0] if matches else (None, None)


def normalize_output(text):
    """Decode old diagnostic files containing repr(bytes), if present."""
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="replace")
    stripped = text.lstrip()
    if stripped.startswith(("b'", 'b"')):
        try:
            value = ast.literal_eval(stripped)
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
        except (ValueError, SyntaxError):
            pass
    return text


def extract_summary(agent_stdout, post_stdout):
    agent_stdout = normalize_output(agent_stdout)
    post_stdout = normalize_output(post_stdout)
    lines = agent_stdout.splitlines()

    marker_lines = [
        i + 1 for i, line in enumerate(lines) if MARKER in line
    ]
    turn1_lines = [
        i + 1 for i, line in enumerate(lines) if "Turn 1/30" in line
    ]
    action_lines = [
        i + 1 for i, line in enumerate(lines)
        if line.lstrip().startswith("Action:")
    ]

    rewrite_attempt_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if (
            "Edit Guard Fallback: requesting rewrite" in line
            or "forcing ast rewrite" in line.lower()
        )
    ]
    rewrite_validated_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "Validated rewrite applied to" in line
    ]
    rewrite_rejected_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "Rewrite rejected (" in line
    ]

    guard_event_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "Loop Guard" in line or "Stagnation Guard" in line
    ]
    termination_lines = [
        item for item in guard_event_lines
        if (
            "aborting" in item["text"].lower()
            or "abort" in item["text"].lower()
        )
    ] + [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(lines)
        if "Rewrite budget spent" in line
    ]

    pytest_summary_lines = [
        line.strip()
        for line in post_stdout.splitlines()
        if re.search(
            r"\b\d+\s+(?:passed|failed|error|errors|skipped|xfailed|xpassed)\b",
            line,
            re.IGNORECASE,
        )
    ]
    pytest_summary = pytest_summary_lines[-1] if pytest_summary_lines else ""
    passed_matches = re.findall(
        r"(\d+)\s+passed", pytest_summary, re.IGNORECASE
    )
    failed_matches = re.findall(
        r"(\d+)\s+failed", pytest_summary, re.IGNORECASE
    )
    passed_count = int(passed_matches[-1]) if passed_matches else (
        0 if failed_matches else None
    )
    failed_count = int(failed_matches[-1]) if failed_matches else (
        0 if passed_matches else None
    )

    return {
        "marker_lines": marker_lines,
        "marker_count": len(marker_lines),
        "turn_1_lines": turn1_lines,
        "action_lines": action_lines,
        "marker_before_first_action": bool(
            marker_lines and action_lines and marker_lines[0] < action_lines[0]
        ),
        "post_tests_passed_count": passed_count,
        "post_tests_failed_count": failed_count,
        "rewrite_attempted": bool(rewrite_attempt_lines),
        "rewrite_validated": bool(rewrite_validated_lines),
        "rewrite_rejected": bool(rewrite_rejected_lines),
        "rewrite_attempt_lines": rewrite_attempt_lines,
        "rewrite_validated_lines": rewrite_validated_lines,
        "rewrite_rejected_lines": rewrite_rejected_lines,
        "guard_event_lines": guard_event_lines,
        "termination_evidence_lines": termination_lines,
        "pytest_summary_line": pytest_summary or None,
        "agent_stdout_tail": lines[-20:],
    }


def run_one(seed, flag, attempt="primary"):
    BASE.mkdir(parents=True, exist_ok=True)

    tag = (
        f"s{seed}-{'on' if flag == '1' else 'off'}-"
        f"{attempt}-{time.time_ns()}"
    )
    workdir = BASE / "work" / tag
    results = BASE / "results" / tag

    workdir.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=False)

    log_path = results / f"{tag}.log"

    os.environ.update(FIXED_ENV)
    os.environ["ENABLE_STATE_MODEL_TEMPLATE"] = flag

    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            record = run_benchmark(
                "unlocalized_stateful",
                model="glm-4.7-flash",
                seed=seed,
                repo_graph=1,
                timeout_s=600,
                workdir=workdir,
                results_dir=results,
            )
    elapsed = time.monotonic() - started

    trajectory = record.get("trajectory_hash")
    run_json_path, meta = find_run_json(results, trajectory)

    if run_json_path is None or meta is None:
        result = {
            "tag": tag,
            "seed": seed,
            "flag": flag,
            "attempt": attempt,
            "harness_error": (
                "No matching diagnostics run.json; cannot verify run or marker"
            ),
            "record": record,
            "elapsed_s": round(elapsed, 2),
            "results_dir": str(results),
            "runner_log": str(log_path),
        }
        summary_path = results / "m8_summary.json"
        summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        print(f"SUMMARY_FILE={summary_path}")
        return {
            "tag": tag,
            "harness_error": True,
            "invalid": False,
            "marker_failure": False,
            "result": result,
        }

    diag_dir = run_json_path.parent
    agent_stdout_path = diag_dir / "agent.stdout.txt"
    post_stdout_path = diag_dir / "post_test.stdout.txt"

    agent_stdout = normalize_output(
        agent_stdout_path.read_text(encoding="utf-8", errors="replace")
        if agent_stdout_path.exists() else ""
    )
    post_stdout = normalize_output(
        post_stdout_path.read_text(encoding="utf-8", errors="replace")
        if post_stdout_path.exists() else ""
    )

    extracted = extract_summary(agent_stdout, post_stdout)

    outcome = record.get("outcome")
    timed_out = bool(meta.get("timed_out"))
    provider_error = record.get("provider_error")

    invalid_reasons = []
    if outcome in ("TIMEOUT", "PROVIDER_ERROR"):
        invalid_reasons.append(f"outcome={outcome}")
    if timed_out:
        invalid_reasons.append("diagnostics timed_out=true")
    if provider_error:
        invalid_reasons.append(f"provider_error={provider_error}")
    if outcome not in ("PASS", "FAIL"):
        invalid_reasons.append(f"unexpected outcome={outcome}")

    marker_ok = (
        extracted["marker_count"] > 0
        and extracted["marker_before_first_action"]
        if flag == "1"
        else extracted["marker_count"] == 0
    )

    result = {
        "tag": tag,
        "seed": seed,
        "flag": flag,
        "arm": "hint-assisted" if flag == "1" else "control",
        "attempt": attempt,
        "outcome": outcome,
        "trajectory_hash": trajectory,
        "elapsed_s": round(elapsed, 2),
        "timed_out": timed_out,
        "provider_error": provider_error,
        "post_test_passed": meta.get("post_test_passed"),
        "oracle_passed": meta.get("oracle_passed"),
        "post_tests_passed_count": extracted["post_tests_passed_count"],
        "post_tests_failed_count": extracted["post_tests_failed_count"],
        "marker_lines": extracted["marker_lines"],
        "marker_count": extracted["marker_count"],
        "turn_1_lines": extracted["turn_1_lines"],
        "action_lines": extracted["action_lines"],
        "marker_before_first_action": extracted["marker_before_first_action"],
        "marker_ok": marker_ok,
        "rewrite_attempted": extracted["rewrite_attempted"],
        "rewrite_validated": extracted["rewrite_validated"],
        "rewrite_rejected": extracted["rewrite_rejected"],
        "rewrite_attempt_lines": extracted["rewrite_attempt_lines"],
        "rewrite_validated_lines": extracted["rewrite_validated_lines"],
        "rewrite_rejected_lines": extracted["rewrite_rejected_lines"],
        "guard_event_lines": extracted["guard_event_lines"],
        "termination_evidence_lines": extracted["termination_evidence_lines"],
        "pytest_summary_line": extracted["pytest_summary_line"],
        "agent_stdout_tail": extracted["agent_stdout_tail"],
        "diagnostics_dir": str(diag_dir),
        "run_json": str(run_json_path),
        "agent_stdout": str(agent_stdout_path),
        "post_test_stdout": str(post_stdout_path),
        "runner_log": str(log_path),
        "invalid_reasons": invalid_reasons,
    }

    summary_path = results / "m8_summary.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))
    print(f"SUMMARY_FILE={summary_path}")

    return {
        "tag": tag,
        "harness_error": False,
        "invalid": bool(invalid_reasons),
        "marker_failure": not marker_ok,
        "result": result,
    }


def main(mode):
    if mode == "dry":
        result = run_one(1, "1", "dry")
        if result["harness_error"]:
            raise SystemExit("DRY RUN FAILED: diagnostics/harness error")
        if result["invalid"]:
            raise SystemExit("DRY RUN FAILED: provider/timeout/invalid outcome")
        if result["marker_failure"]:
            raise SystemExit("DRY RUN FAILED: marker missing or after Turn 1")
        print("DRY RUN GATE PASSED")
        return

    if mode != "batch":
        raise SystemExit("Usage: python m8_runner.py dry|batch")

    invalid_runs = []
    completed = []
    harness_errors = []
    consecutive_harness_errors = 0

    # Seed 1 ON was completed as the M8 dry-run observation.
    # Run the remaining arms in interleaved order.
    runs = [(1, "0"), (1, "1"), (3, "0"), (3, "1"), (5, "0"), (5, "1")]
    for seed, flag in runs:
        result = run_one(seed, flag)

        if result["harness_error"]:
            harness_errors.append(result["tag"])
            consecutive_harness_errors += 1
            print(
                f"HARNESS ERROR {result['tag']} "
                f"({consecutive_harness_errors} consecutive)"
            )
            if consecutive_harness_errors >= 2:
                raise SystemExit(
                    "Two consecutive harness errors; stop and inspect diagnostics"
                )
            continue

        consecutive_harness_errors = 0

        if result["marker_failure"]:
            raise SystemExit(
                f"MARKER GATE FAILED at {result['tag']}; stop experiment"
            )

        if result["invalid"]:
            print(f"INVALID {result['tag']}: set aside for rerun")
            invalid_runs.append((seed, flag))
            continue

        completed.append(result["tag"])

    still_invalid = []
    for seed, flag in invalid_runs:
        print(f"RETRY seed={seed} flag={flag}")
        result = run_one(seed, flag, "retry")

        if result["harness_error"]:
            harness_errors.append(result["tag"])
            consecutive_harness_errors += 1
            print(
                f"HARNESS ERROR during retry {result['tag']} "
                f"({consecutive_harness_errors} consecutive)"
            )
            if consecutive_harness_errors >= 2:
                raise SystemExit(
                    "Two consecutive harness errors during retries; inspect diagnostics"
                )
            continue

        consecutive_harness_errors = 0

        if result["marker_failure"]:
            raise SystemExit(
                f"MARKER GATE FAILED during retry at {result['tag']}"
            )
        if result["invalid"]:
            still_invalid.append((seed, flag))

    print("BATCH COMPLETE")
    print(f"Completed valid primary runs: {completed}")
    print(f"Initially invalid runs: {invalid_runs}")
    print(f"Still invalid after one retry: {still_invalid}")
    print(f"Harness errors recorded: {harness_errors}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python m8_runner.py dry|batch")
    main(sys.argv[1])
