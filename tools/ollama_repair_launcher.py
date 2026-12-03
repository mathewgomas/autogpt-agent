#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WarmupResult:
    success: bool
    attempts: int
    elapsed_s: float | None = None
    timed_out: bool = False
    error: str | None = None


def start_background_warmup(model: str):
    """
    Fire-and-forget model warmup.
    """
    return subprocess.Popen(
        ["ollama", "run", model, "warmup"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def readiness_probe(model: str, timeout_s: int):
    start = time.time()

    try:
        proc = subprocess.run(
            ["ollama", "run", model, "ok"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ready": False,
            "timed_out": True,
            "elapsed_s": time.time() - start,
            "error": "probe_timeout",
        }

    return {
        "ready": proc.returncode == 0,
        "timed_out": False,
        "elapsed_s": time.time() - start,
        "error": None if proc.returncode == 0 else proc.stderr.strip(),
    }


def ensure_model_ready(
    model: str,
    retries: int,
    probe_timeout_s: int,
) -> WarmupResult:
    last_error = None
    timed_out = False

    for attempt in range(1, retries + 1):
        result = readiness_probe(
            model=model,
            timeout_s=probe_timeout_s,
        )

        if result["ready"]:
            return WarmupResult(
                success=True,
                attempts=attempt,
                elapsed_s=result["elapsed_s"],
            )

        last_error = result["error"]
        timed_out = result["timed_out"]

        backoff = min(2 ** attempt, 30)

        print(
            f"[warmup] attempt={attempt}/{retries} "
            f"failed error={last_error} "
            f"sleep={backoff}s",
            file=sys.stderr,
        )

        time.sleep(backoff)

    return WarmupResult(
        success=False,
        attempts=retries,
        error=last_error,
        timed_out=timed_out,
    )


def classify_health(elapsed_s: float | None) -> str:
    if elapsed_s is None:
        return "FAILED"

    if elapsed_s < 5:
        return "HEALTHY"

    if elapsed_s < 20:
        return "WARNING"

    return "DEGRADED"


def run_repair_command(
    command: list[str],
    timeout_s: int,
):
    start = time.time()

    try:
        proc = subprocess.run(
            command,
            timeout=timeout_s,
        )

        return {
            "success": proc.returncode == 0,
            "returncode": proc.returncode,
            "timed_out": False,
            "elapsed_s": time.time() - start,
        }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "returncode": None,
            "timed_out": True,
            "elapsed_s": time.time() - start,
        }


def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="qwen2.5-coder:7b",
    )

    parser.add_argument(
        "--probe-timeout-s",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--warmup-retries",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--background-warmup",
        action="store_true",
    )

    parser.add_argument(
        "--healthcheck-only",
        action="store_true",
    )

    parser.add_argument(
        "--repair-timeout-s",
        type=int,
        default=1800,
        help="total timeout for repair command",
    )

    parser.add_argument(
        "--telemetry-json",
        type=Path,
    )

    parser.add_argument(
        "repair_cmd",
        nargs=argparse.REMAINDER,
        help="repair command after '--'",
    )

    args = parser.parse_args(argv)

    if args.background_warmup:
        start_background_warmup(args.model)

    warmup = ensure_model_ready(
        model=args.model,
        retries=args.warmup_retries,
        probe_timeout_s=args.probe_timeout_s,
    )

    telemetry = {
        "model": args.model,
        "warmup_success": warmup.success,
        "warmup_attempts": warmup.attempts,
        "warmup_elapsed_s": warmup.elapsed_s,
        "warmup_timed_out": warmup.timed_out,
        "warmup_error": warmup.error,
        "warmup_status": classify_health(
            warmup.elapsed_s
        ),
    }

    if args.healthcheck_only:
        print(json.dumps(telemetry, indent=2))
        return 0 if warmup.success else 1

    if not warmup.success:
        telemetry.update(
            {
                "outcome": "INVALID_ENV",
                "invalid": True,
                "invalid_reasons": [
                    warmup.error
                    or "local_model_unresponsive"
                ],
            }
        )

        if args.telemetry_json:
            args.telemetry_json.write_text(
                json.dumps(telemetry, indent=2)
            )

        print(json.dumps(telemetry, indent=2))
        return 2

    repair_cmd = args.repair_cmd

    if repair_cmd and repair_cmd[0] == "--":
        repair_cmd = repair_cmd[1:]

    if not repair_cmd:
        print(
            json.dumps(telemetry, indent=2)
        )
        return 0

    repair = run_repair_command(
        repair_cmd,
        timeout_s=args.repair_timeout_s,
    )

    telemetry.update(
        {
            "repair_success": repair["success"],
            "repair_returncode": repair["returncode"],
            "repair_timed_out": repair["timed_out"],
            "repair_elapsed_s": repair["elapsed_s"],
        }
    )

    if args.telemetry_json:
        args.telemetry_json.write_text(
            json.dumps(telemetry, indent=2)
        )

    print(json.dumps(telemetry, indent=2))

    if repair["timed_out"]:
        return 3

    return repair["returncode"] or 0


if __name__ == "__main__":
    raise SystemExit(main())
