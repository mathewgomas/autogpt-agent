#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class WarmupResult:
    success: bool
    attempts: int
    elapsed_s: float | None = None
    error: str | None = None


def run_cmd(
    cmd: list[str],
    timeout_s: int,
) -> tuple[int, str, str]:
    """
    Run command and return:
      rc, stdout, stderr
    """
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return (
        proc.returncode,
        proc.stdout,
        proc.stderr,
    )


def start_background_warmup(model: str):
    """
    Fire-and-forget warmup.
    """
    return subprocess.Popen(
        ["ollama", "run", model, "warmup"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def readiness_probe(
    model: str,
    timeout_s: int,
) -> tuple[bool, float]:
    """
    Small generation used as a health check.
    """
    start = time.time()

    rc, stdout, stderr = run_cmd(
        ["ollama", "run", model, "ok"],
        timeout_s,
    )

    elapsed = time.time() - start

    if rc != 0:
        raise RuntimeError(
            f"probe failed ({rc}): {stderr}"
        )

    return True, elapsed


def ensure_model_ready(
    model: str,
    retries: int,
    timeout_s: int,
) -> WarmupResult:
    """
    Probe model repeatedly until ready.
    """
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            _, elapsed = readiness_probe(
                model,
                timeout_s,
            )

            return WarmupResult(
                success=True,
                attempts=attempt,
                elapsed_s=elapsed,
            )

        except Exception as exc:
            last_error = str(exc)

            wait_s = min(2**attempt, 30)

            print(
                f"[warmup] "
                f"attempt={attempt}/{retries} "
                f"failed, retrying in {wait_s}s",
                file=sys.stderr,
            )

            time.sleep(wait_s)

    return WarmupResult(
        success=False,
        attempts=retries,
        error=last_error,
    )


def classify_health(
    elapsed_s: float | None,
) -> str:
    """
    Simple health rating.
    """
    if elapsed_s is None:
        return "FAILED"

    if elapsed_s < 5:
        return "HEALTHY"

    if elapsed_s < 20:
        return "WARNING"

    return "DEGRADED"


def build_invalid_env_record(
    model: str,
    result: WarmupResult,
) -> dict[str, Any]:
    return {
        "outcome": "INVALID_ENV",
        "invalid": True,
        "provider_error": False,
        "model": model,
        "warmup_attempts": result.attempts,
        "warmup_success": False,
        "invalid_reasons": [
            "local_model_unresponsive"
        ],
        "error": result.error,
    }


def build_health_record(
    model: str,
    result: WarmupResult,
) -> dict[str, Any]:
    return {
        "model": model,
        "ready": result.success,
        "warmup_attempts": result.attempts,
        "warmup_elapsed_s": result.elapsed_s,
        "status": classify_health(
            result.elapsed_s
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Warm and probe Ollama models."
    )

    parser.add_argument(
        "--model",
        default="qwen2.5-coder:7b",
    )

    parser.add_argument(
        "--probe-timeout-s",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--background",
        action="store_true",
        help="start warmup asynchronously",
    )

    parser.add_argument(
        "--healthcheck-only",
        action="store_true",
    )

    args = parser.parse_args(argv)

    print(
        f"[warmup] target model: {args.model}",
        file=sys.stderr,
    )

    if args.background:
        start_background_warmup(
            args.model
        )

        print(
            "[warmup] background warmup started",
            file=sys.stderr,
        )

    result = ensure_model_ready(
        model=args.model,
        retries=args.max_retries,
        timeout_s=args.probe_timeout_s,
    )

    if args.healthcheck_only:
        print(
            json.dumps(
                build_health_record(
                    args.model,
                    result,
                ),
                indent=2,
            )
        )

        return 0 if result.success else 1

    if not result.success:
        print(
            json.dumps(
                build_invalid_env_record(
                    args.model,
                    result,
                ),
                indent=2,
            )
        )
        return 2

    print(
        json.dumps(
            build_health_record(
                args.model,
                result,
            ),
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
