#!/usr/bin/env python3
"""Standalone CLI wrapper around repair_skill for reproducing, classifying, repairing,
and verifying failing GitHub repository commits with M8.2 provenance and telemetry.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repair_skill import (  # noqa: E402, F401
    OUTCOME_CLASSES,
    FailureReport,
    RepairRequest,
    RepairResult,
    build_single_line_task_prompt,
    classify_failure,
    clone_at_commit,
    compute_config_sha256,
    detect_test_command,
    get_workspace_diff,
    parse_agent_forensics,
    run_repair,
    sha256_text,
)

# Backward-compatible alias for existing callers and tests
RepairRunRecord = RepairResult


def run_github_repair(args: argparse.Namespace) -> RepairRunRecord:
    """Adapt CLI/worker Namespace arguments to RepairRequest and invoke repair_skill.run_repair."""
    request = RepairRequest(
        repo=args.repo,
        head_sha=args.head_sha,
        pr_number=getattr(args, "pr", None),
        test_cmd=getattr(args, "test_cmd", None),
        provider=getattr(args, "provider", None),
        model=getattr(args, "model", "qwen2.5-coder:1.5b"),
        seed=int(getattr(args, "seed", 2)),
        timeout_s=int(getattr(args, "timeout_s", 300)),
        enable_repo_graph=bool(getattr(args, "enable_repo_graph", True)),
        enable_state_model_template=bool(getattr(args, "enable_state_model_template", True)),
        enable_call_signature_guard=bool(getattr(args, "enable_call_signature_guard", True)),
        enable_repair_memory=bool(getattr(args, "enable_repair_memory", True)),
        output_dir=getattr(args, "output_dir", "results/github_repair"),
        keep_workspace=bool(getattr(args, "keep_workspace", False)),
        execute=bool(getattr(args, "execute", False)),
        job_id=getattr(args, "job_id", None),
    )
    return run_repair(request)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone CLI prototype for GitHub commit failure classification and verified repair."
    )
    parser.add_argument("--repo", required=True, help="GitHub owner/repo or local git repository path")
    parser.add_argument("--head-sha", required=True, help="Failing commit SHA to checkout and reproduce")
    parser.add_argument("--pr", type=int, default=None, help="Optional pull request number to fetch ref")
    parser.add_argument("--test-cmd", default=None, help="Override test command (default: auto-detect pytest/vitest)")
    parser.add_argument("--provider", default=None, help="LLM provider override (default: inferred from --model)")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b", help="Model identifier (default: qwen2.5-coder:1.5b)")
    parser.add_argument("--seed", type=int, default=2, help="Deterministic seed passed to agent.py")
    parser.add_argument("--timeout-s", type=int, default=300, help="Agent execution timeout in seconds")
    parser.add_argument("--enable-repo-graph", action="store_true", default=True)
    parser.add_argument("--enable-state-model-template", action="store_true", default=True)
    parser.add_argument("--enable-call-signature-guard", action="store_true", default=True)
    parser.add_argument("--output-dir", default="results/github_repair", help="Directory for provenance records & patches")
    parser.add_argument("--keep-workspace", action="store_true", help="Keep cloned /tmp workspace after completion")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Authorize LLM execution (without --execute, runs clone + failure classification dry run only)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    record = run_github_repair(args)
    print(json.dumps(asdict(record), indent=2))
    if record.outcome == "PASS":
        return 0
    if record.outcome == "PROVIDER_ERROR":
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
