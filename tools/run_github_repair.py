#!/usr/bin/env python3
"""Standalone CLI prototype for reproducing, classifying, repairing, and verifying
failing GitHub repository commits with M8.2 provenance and forensic telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


OUTCOME_CLASSES = ("PASS", "FAIL", "PROVIDER_ERROR", "TIMEOUT", "INVALID_ENV")


@dataclass(frozen=True)
class FailureReport:
    runner: str
    command: list[str]
    exit_code: int
    failing_files: list[str]
    failing_nodes: list[str]
    error_types: list[str]
    failure_signature_hash: str
    excerpt: str


@dataclass
class RepairRunRecord:
    job_id: str
    repo: str
    pr_number: int | None
    head_sha: str
    outcome: str
    invalid: bool
    utc_started_at: str
    utc_finished_at: str
    elapsed_s: float
    config_sha256: str
    diff_sha256: str | None
    trajectory_hash: str | None
    failure_report: dict[str, Any] | None
    telemetry: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    patch_file: str | None = None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def compute_config_sha256(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return sha256_text(canonical)


def detect_test_command(workspace: Path, override_cmd: str | None = None) -> tuple[str, list[str]]:
    """Detect pytest or vitest in the cloned workspace unless explicitly overridden."""
    if override_cmd:
        parts = override_cmd.strip().split()
        lower = override_cmd.lower()
        runner = "vitest" if "vitest" in lower else "pytest" if "pytest" in lower else "custom"
        return runner, parts

    pkg_json = workspace / "package.json"
    if pkg_json.exists():
        try:
            pkg = json.loads(pkg_json.read_text(encoding="utf-8"))
            scripts = pkg.get("scripts", {})
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if "vitest" in deps or "vitest" in str(scripts.get("test", "")):
                pm = "pnpm" if (workspace / "pnpm-lock.yaml").exists() else "npm"
                cmd = ["pnpm", "exec", "vitest", "run"] if pm == "pnpm" else ["npx", "vitest", "run"]
                return "vitest", cmd
        except Exception:
            pass

    return "pytest", [sys.executable, "-m", "pytest", "-q"]


def classify_failure(runner: str, command: list[str], exit_code: int, output: str) -> FailureReport:
    """Extract failing files, test nodes, and error types from pytest or vitest output."""
    failing_files: set[str] = set()
    failing_nodes: list[str] = []
    error_types: set[str] = set()

    if runner == "pytest":
        for line in output.splitlines():
            stripped = line.strip()
            m_fail = re.match(r"^FAILED\s+([^\s:]+)(?:::([^\s]+))?", stripped)
            if m_fail:
                failing_files.add(m_fail.group(1))
                node = f"{m_fail.group(1)}::{m_fail.group(2)}" if m_fail.group(2) else m_fail.group(1)
                if node not in failing_nodes:
                    failing_nodes.append(node)
            m_tb = re.match(r"^([^\s:]+\.py):(\d+):(?:\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\b)?", stripped)
            if m_tb:
                failing_files.add(m_tb.group(1))
                if m_tb.group(3):
                    error_types.add(m_tb.group(3))
            m_err = re.match(r"^E\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):", stripped)
            if m_err:
                error_types.add(m_err.group(1))
    elif runner == "vitest":
        for line in output.splitlines():
            stripped = line.strip()
            m_vfail = re.match(r"^(?:FAIL|❯)\s+([^\s>]+\.(?:test|spec)\.[jt]sx?)(?:\s*>\s*(.+))?$", stripped)
            if m_vfail:
                failing_files.add(m_vfail.group(1))
                node = f"{m_vfail.group(1)} > {m_vfail.group(2)}" if m_vfail.group(2) else m_vfail.group(1)
                if node not in failing_nodes:
                    failing_nodes.append(node)
            m_verr = re.search(r"\b(AssertionError|TypeError|ReferenceError|SyntaxError|Error)\b", line)
            if m_verr:
                error_types.add(m_verr.group(1))
    else:
        for line in output.splitlines():
            m_any = re.search(r"([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx)):\d+", line)
            if m_any:
                failing_files.add(m_any.group(1))

    sorted_files = sorted(failing_files)
    sorted_errors = sorted(error_types)
    sig_payload = json.dumps(
        {
            "runner": runner,
            "failing_files": sorted_files,
            "failing_nodes": failing_nodes[:20],
            "error_types": sorted_errors,
        },
        sort_keys=True,
    )
    excerpt = "\n".join(output.splitlines()[-40:])
    return FailureReport(
        runner=runner,
        command=command,
        exit_code=exit_code,
        failing_files=sorted_files,
        failing_nodes=failing_nodes,
        error_types=sorted_errors,
        failure_signature_hash=sha256_text(sig_payload)[:16],
        excerpt=excerpt,
    )


def run_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout_s: int = 300,
) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout or "", time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, f"{partial}\n[TIMEOUT after {timeout_s}s]", time.perf_counter() - t0


def clone_at_commit(repo: str, head_sha: str, workspace: Path, pr_number: int | None = None) -> None:
    """Clone local path or GitHub repo into workspace and checkout exact head_sha."""
    repo_path = Path(repo)
    if repo_path.exists():
        clone_url = str(repo_path.resolve())
    elif repo.startswith(("https://", "git@", "file://")):
        clone_url = repo
    else:
        try:
            from service.github_client.app_auth import get_installation_token

            token = get_installation_token(repo)
        except Exception:
            token = os.environ.get("GITHUB_TOKEN", "").strip()
        if token:
            clone_url = f"https://x-access-token:{token}@github.com/{repo}.git"
        else:
            clone_url = f"https://github.com/{repo}.git"

    sys_cfg = workspace.parent / "gitconfig_safe"
    sys_cfg.write_text("[safe]\n\tdirectory = *\n", encoding="utf-8")
    git_env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_SYSTEM": str(sys_cfg),
    }
    rc, out, _ = run_subprocess(["git", "clone", "--no-checkout", clone_url, str(workspace)], cwd=REPO_ROOT, env=git_env, timeout_s=180)
    if rc != 0:
        raise RuntimeError(f"git clone failed ({rc}): {out}")

    if pr_number is not None:
        run_subprocess(
            ["git", "fetch", "origin", f"pull/{pr_number}/head:pr-{pr_number}"],
            cwd=workspace,
            timeout_s=120,
        )

    rc, out, _ = run_subprocess(["git", "checkout", head_sha], cwd=workspace, timeout_s=60)
    if rc != 0:
        rc_fetch, out_fetch, _ = run_subprocess(["git", "fetch", "--depth=1", "origin", head_sha], cwd=workspace, timeout_s=120)
        if rc_fetch == 0:
            rc, out, _ = run_subprocess(["git", "checkout", head_sha], cwd=workspace, timeout_s=60)
    if rc != 0:
        raise RuntimeError(f"git checkout {head_sha} failed ({rc}): {out}")


def parse_agent_forensics(stdout_text: str, telem_path: Path | None, diff_text: str) -> tuple[dict[str, Any], str]:
    """Extract M8.2 forensic telemetry fields from AGENT_TELEMETRY_PATH JSON and stdout."""
    turns_seen = [int(m) for m in re.findall(r"──\s*Turn\s+(\d+)/", stdout_text)]
    telemetry: dict[str, Any] = {
        "turn_count": max(turns_seen) if turns_seen else 0,
        "first_provider_error_turn": None,
        "llm_calls": 0,
        "attempts_total": 0,
        "endpoint": None,
        "prompt_tokens_total": 0,
        "completion_tokens_total": 0,
        "total_tokens": 0,
        "latency_ms_total": 0,
        "provider_error": None,
        "provider_error_detected": False,
    }

    if telem_path and telem_path.exists() and telem_path.stat().st_size > 0:
        try:
            rj = json.loads(telem_path.read_text(encoding="utf-8"))
            if rj.get("calls") is not None:
                telemetry["llm_calls"] = rj["calls"]
            for key in (
                "turn_count",
                "first_provider_error_turn",
                "llm_calls",
                "attempts_total",
                "endpoint",
                "prompt_tokens_total",
                "completion_tokens_total",
                "total_tokens",
                "latency_ms_total",
                "provider_error",
            ):
                if key in rj and rj[key] is not None:
                    telemetry[key] = rj[key]
            if rj.get("provider_error"):
                telemetry["provider_error_detected"] = True
        except Exception:
            pass

    if re.search(r"(PROVIDER_ERROR|RateLimitError|HTTP 429|code['\"]?:\s*['\"]?1305)", stdout_text):
        telemetry["provider_error_detected"] = True

    canonical = stdout_text + "\n---DIFF---\n" + diff_text.strip()
    trajectory_hash = sha256_text(canonical)[:16]
    return telemetry, trajectory_hash


def get_workspace_diff(workspace: Path) -> str:
    """Return unified diff of tracked source edits in workspace, ignoring bytecode caches."""
    _, diff_out, _ = run_subprocess(
        ["git", "diff", "HEAD", "--no-color", "--", ".", ":(exclude)__pycache__", ":(exclude)*.pyc"],
        cwd=workspace,
        timeout_s=30,
    )
    return diff_out


def build_single_line_task_prompt(
    repo: str, head_sha: str, report: FailureReport, memory_hint: str = ""
) -> str:
    """Build single-line task prompt compatible with agent.py's Prompt.ask stdin protocol."""
    nodes_str = ", ".join(report.failing_nodes[:10]) or "see test output"
    files_str = ", ".join(report.failing_files[:10]) or "repository workspace"
    raw = (
        f"Fix the failing {report.runner} checks on {repo} @ {head_sha[:12]} "
        f"(signature={report.failure_signature_hash}). "
        f"Failing files: {files_str}. "
        f"Failing targets: {nodes_str}. "
        f"Verification command: {' '.join(report.command)}. "
        "Do not modify test files; fix the underlying implementation bug and verify tests pass."
    )
    if memory_hint:
        raw = f"{raw} {memory_hint}"
    return " ".join(raw.split())


def run_github_repair(args: argparse.Namespace) -> RepairRunRecord:
    utc_started_at = datetime.now(timezone.utc).isoformat()
    t_start = time.perf_counter()

    effective_config = {
        "repo": args.repo,
        "pr_number": args.pr,
        "head_sha": args.head_sha,
        "provider": args.provider,
        "model": args.model,
        "seed": args.seed,
        "test_cmd": args.test_cmd,
        "timeout_s": args.timeout_s,
        "enable_repo_graph": args.enable_repo_graph,
        "enable_state_model_template": args.enable_state_model_template,
        "enable_call_signature_guard": args.enable_call_signature_guard,
        "execute": args.execute,
    }
    config_sha256 = compute_config_sha256(effective_config)
    job_id = f"gh-{args.head_sha[:10]}-{config_sha256[:8]}"

    output_dir = Path(args.output_dir).resolve()
    artifact_dir = output_dir / job_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    ws_parent = Path(tempfile.mkdtemp(prefix="gh_repair_ws_"))
    workspace = ws_parent / "repo"
    diag_dir = artifact_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    failure_report: FailureReport | None = None
    outcome = "INVALID_ENV"
    diff_sha256: str | None = None
    trajectory_hash: str | None = None
    telemetry: dict[str, Any] = {}
    patch_file_path: str | None = None

    try:
        clone_at_commit(args.repo, args.head_sha, workspace, pr_number=args.pr)
        runner_kind, test_cmd = detect_test_command(workspace, override_cmd=args.test_cmd)

        # Baseline reproduction gate: failure must reproduce before invoking LLM
        base_rc, base_out, base_elapsed = run_subprocess(test_cmd, cwd=workspace, timeout_s=180)
        (diag_dir / "baseline_test.log").write_text(base_out, encoding="utf-8")

        if base_rc == 0:
            outcome = "INVALID_ENV"
            telemetry["reason"] = "baseline_tests_already_passing"
            telemetry["baseline_elapsed_s"] = round(base_elapsed, 3)
        else:
            failure_report = classify_failure(runner_kind, test_cmd, base_rc, base_out)
            (diag_dir / "failure_report.json").write_text(
                json.dumps(asdict(failure_report), indent=2), encoding="utf-8"
            )

            if not args.execute:
                outcome = "INVALID_ENV"
                telemetry["reason"] = "dry_run_mode_pass_--execute_to_invoke_agent"
                telemetry["baseline_elapsed_s"] = round(base_elapsed, 3)
            else:
                from providers.zai import resolve_provider_config

                pcfg = resolve_provider_config(args.model)
                resolved_provider = args.provider or pcfg["provider"]

                memory_matches: list[dict[str, Any]] = []
                memory_hint = ""
                try:
                    from service.db.repository import format_repair_memory_hint, lookup_similar_repairs

                    memory_matches = lookup_similar_repairs(
                        failure_signature_hash=failure_report.failure_signature_hash,
                        repo_full_name=args.repo,
                        runner=failure_report.runner,
                        error_types=failure_report.error_types,
                    )
                    memory_hint = format_repair_memory_hint(memory_matches)
                except Exception:
                    memory_matches = []
                    memory_hint = ""

                task_prompt = build_single_line_task_prompt(
                    args.repo, args.head_sha, failure_report, memory_hint=memory_hint
                )
                stdin_payload = f"{task_prompt}\n{workspace}\nn\n"
                telem_path = diag_dir / "agent_telemetry.json"

                agent_env = os.environ.copy()
                agent_env["MODEL"] = args.model
                agent_env["CODER_MODEL"] = args.model
                agent_env["LLM_MODEL"] = args.model
                agent_env["LLM_PROVIDER"] = resolved_provider
                agent_env["SEED"] = str(args.seed)
                agent_env["ENABLE_REPO_GRAPH"] = "1" if args.enable_repo_graph else "0"
                agent_env["ENABLE_STATE_MODEL_TEMPLATE"] = "1" if args.enable_state_model_template else "0"
                agent_env["ENABLE_CALL_SIGNATURE_GUARD"] = "1" if args.enable_call_signature_guard else "0"
                agent_env["AGENT_TELEMETRY_PATH"] = str(telem_path)

                agent_rc, agent_out, agent_elapsed = run_subprocess(
                    [sys.executable, str(REPO_ROOT / "agent.py")],
                    cwd=REPO_ROOT,
                    env=agent_env,
                    stdin_text=stdin_payload,
                    timeout_s=args.timeout_s,
                )
                agent_stdout_path = diag_dir / "agent.stdout.txt"
                agent_stdout_path.write_text(agent_out, encoding="utf-8")

                diff_text = get_workspace_diff(workspace)
                telemetry, trajectory_hash = parse_agent_forensics(agent_out, telem_path, diff_text)
                telemetry["agent_exit_code"] = agent_rc
                telemetry["repair_memory_hits"] = len(memory_matches)
                telemetry["agent_elapsed_s"] = round(agent_elapsed, 3)

                if diff_text.strip():
                    diff_sha256 = sha256_text(diff_text)
                    p_path = artifact_dir / "verified.patch"
                    p_path.write_text(diff_text, encoding="utf-8")
                    patch_file_path = str(p_path)

                if agent_rc == 124:
                    outcome = "TIMEOUT"
                elif telemetry.get("provider_error_detected"):
                    outcome = "PROVIDER_ERROR"
                elif not diff_text.strip():
                    outcome = "FAIL"
                    telemetry["reason"] = "empty_workspace_diff"
                else:
                    # Independent post-patch verification gate
                    post_rc, post_out, post_elapsed = run_subprocess(test_cmd, cwd=workspace, timeout_s=180)
                    (diag_dir / "post_patch_test.log").write_text(post_out, encoding="utf-8")
                    telemetry["post_test_exit_code"] = post_rc
                    telemetry["post_test_elapsed_s"] = round(post_elapsed, 3)
                    outcome = "PASS" if post_rc == 0 else "FAIL"
    finally:
        if not args.keep_workspace:
            shutil.rmtree(ws_parent, ignore_errors=True)
        else:
            telemetry["preserved_workspace"] = str(workspace)

    utc_finished_at = datetime.now(timezone.utc).isoformat()
    record = RepairRunRecord(
        job_id=job_id,
        repo=args.repo,
        pr_number=args.pr,
        head_sha=args.head_sha,
        outcome=outcome,
        invalid=outcome in ("PROVIDER_ERROR", "TIMEOUT", "INVALID_ENV"),
        utc_started_at=utc_started_at,
        utc_finished_at=utc_finished_at,
        elapsed_s=round(time.perf_counter() - t_start, 3),
        config_sha256=config_sha256,
        diff_sha256=diff_sha256,
        trajectory_hash=trajectory_hash,
        failure_report=asdict(failure_report) if failure_report else None,
        telemetry=telemetry,
        artifacts={
            "artifact_dir": str(artifact_dir),
            "diagnostics_dir": str(diag_dir),
        },
        patch_file=patch_file_path,
    )

    record_path = artifact_dir / f"{job_id}.json"
    record_path.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
    return record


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
