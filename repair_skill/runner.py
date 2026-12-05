from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from repair_skill.build_prompt import build_single_line_task_prompt
from repair_skill.classify_failure import (
    classify_failure,
    compute_config_sha256,
    detect_test_command,
    sha256_text,
)
from repair_skill.contracts import FailureReport, RepairRequest, RepairResult
from repair_skill.memory_lookup import lookup_repair_memory
from repair_skill.state_graph import run_repair_state_graph
from repair_skill.verify_patch import get_workspace_diff, verify_workspace_patch

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _looks_like_local_path(repo: str) -> bool:
    return repo.startswith(("/", "./", "../", "~")) or Path(repo).exists()


def clone_at_commit(
    repo: str,
    head_sha: str,
    workspace: Path,
    pr_number: int | None = None,
    *,
    repo_type: str = "auto",
) -> None:
    """Clone local path or GitHub repo into workspace and checkout exact head_sha."""
    if repo.startswith("file://"):
        clone_url = repo
    elif repo_type == "local" or (repo_type == "auto" and _looks_like_local_path(repo)):
        repo_path = Path(repo).expanduser()
        if not repo_path.exists():
            raise FileNotFoundError(f"Local repository path does not exist: {repo_path}")
        clone_url = str(repo_path.resolve())
    elif repo.startswith(("https://", "git@")):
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
    rc, out, _ = run_subprocess(
        ["git", "clone", "--no-checkout", clone_url, str(workspace)],
        cwd=REPO_ROOT,
        env=git_env,
        timeout_s=180,
    )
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
        rc_fetch, out_fetch, _ = run_subprocess(
            ["git", "fetch", "--depth=1", "origin", head_sha], cwd=workspace, timeout_s=120
        )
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
        "calls_started": 0,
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
                "calls_started",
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


def run_repair(request: RepairRequest) -> RepairResult:
    """Execute end-to-end reproduction, failure classification, memory lookup, repair, and verification."""
    t_start = time.perf_counter()
    utc_started_at = datetime.now(timezone.utc).isoformat()
    job_id = request.job_id or f"gh-{request.head_sha[:10]}-{sha256_text(utc_started_at)[:8]}"

    run_config = {
        "repo": request.repo,
        "pr_number": request.pr_number,
        "head_sha": request.head_sha,
        "test_cmd": request.test_cmd,
        "provider": request.provider,
        "model": request.model,
        "seed": request.seed,
        "timeout_s": request.timeout_s,
        "enable_repo_graph": request.enable_repo_graph,
        "enable_state_model_template": request.enable_state_model_template,
        "enable_call_signature_guard": request.enable_call_signature_guard,
        "enable_repair_memory": request.enable_repair_memory,
    }
    use_state_graph = bool(request.enable_state_graph or os.environ.get("ENABLE_REPAIR_STATE_GRAPH") == "1")
    if use_state_graph:
        run_config["enable_state_graph"] = True
    config_sha256 = compute_config_sha256(run_config)

    output_root = Path(request.output_dir).resolve()
    artifact_dir = output_root / job_id
    diag_dir = artifact_dir / "diagnostics"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    ws_parent = Path(tempfile.mkdtemp(prefix=f"repair_{job_id}_"))
    workspace = ws_parent / "repo"

    failure_report: FailureReport | None = None
    telemetry: dict[str, Any] = {}
    diff_sha256: str | None = None
    trajectory_hash: str | None = None
    patch_file_path: str | None = None
    outcome = "INVALID_ENV"

    try:
        clone_at_commit(request.repo, request.head_sha, workspace, pr_number=request.pr_number, repo_type=request.repo_type)
        runner_kind, test_cmd = detect_test_command(workspace, request.test_cmd)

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

            if not request.execute:
                outcome = "INVALID_ENV"
                telemetry["reason"] = "dry_run_mode_pass_--execute_to_invoke_agent"
                telemetry["baseline_elapsed_s"] = round(base_elapsed, 3)
            else:
                from providers.zai import resolve_provider_config

                pcfg = resolve_provider_config(request.model)
                resolved_provider = request.provider or pcfg["provider"]

                memory_matches: list[dict[str, Any]] = []
                memory_errors: list[str] = []
                memory_hint = ""
                if request.enable_repair_memory:
                    memory_matches, memory_hint = lookup_repair_memory(
                        repo=request.repo,
                        report=failure_report,
                        errors=memory_errors,
                    )

                sg_calls = 0
                sg_prompt_tokens = 0
                sg_completion_tokens = 0
                sg_total_tokens = 0
                sg_latency_ms = 0
                sg_stage = "DISABLED"
                sg_rejections: list[str] = []
                sg_solved = False

                if use_state_graph:
                    t_sg = time.perf_counter()
                    llm_timeout_s = float(os.environ.get("LLM_TIMEOUT", "120"))
                    graph_state = run_repair_state_graph(
                        workspace=workspace,
                        report=failure_report,
                        model=request.model,
                        seed=request.seed,
                        memory_hint=memory_hint,
                        max_attempts=3,
                        llm_timeout_s=llm_timeout_s,
                    )
                    sg_elapsed = time.perf_counter() - t_sg
                    sg_calls = graph_state.llm_calls
                    sg_prompt_tokens = graph_state.prompt_tokens_total
                    sg_completion_tokens = graph_state.completion_tokens_total
                    sg_total_tokens = graph_state.total_tokens
                    sg_latency_ms = graph_state.latency_ms_total
                    sg_stage = graph_state.stage
                    sg_rejections = [f"{r.category}:{r.detail}" for r in graph_state.rejections]

                    if graph_state.outcome == "PASS" and graph_state.verified_patch.strip():
                        sg_solved = True
                        diff_text = graph_state.verified_patch
                        diff_sha256 = sha256_text(diff_text)
                        p_path = artifact_dir / "verified.patch"
                        p_path.write_text(diff_text, encoding="utf-8")
                        patch_file_path = str(p_path)
                        trajectory_hash = sha256_text(
                            json.dumps(
                                {"stage": sg_stage, "calls": sg_calls, "diff_sha256": diff_sha256},
                                sort_keys=True,
                            )
                        )[:16]
                        outcome = "PASS"
                        telemetry = {
                            "mode": "state_graph",
                            "state_graph_stage": sg_stage,
                            "state_graph_rejections": sg_rejections,
                            "llm_calls": sg_calls,
                            "attempts_total": sg_calls,
                            "prompt_tokens_total": sg_prompt_tokens,
                            "completion_tokens_total": sg_completion_tokens,
                            "total_tokens": sg_total_tokens,
                            "latency_ms_total": sg_latency_ms,
                            "repair_memory_hits": len(memory_matches),
                            "memory_error": memory_errors[0] if memory_errors else None,
                            "memory_matches": [
                                {"id": m.get("id"), "type": "exact" if m.get("match_tier") == 1 else "related"}
                                for m in memory_matches
                            ],
                            "agent_elapsed_s": round(sg_elapsed, 3),
                        }

                if not sg_solved:
                    task_prompt = build_single_line_task_prompt(
                        request.repo, request.head_sha, failure_report, memory_hint=memory_hint
                    )
                    stdin_payload = f"{task_prompt}\n{workspace}\nn\n"
                    telem_path = diag_dir / "agent_telemetry.json"

                    agent_env = os.environ.copy()
                    agent_env["MODEL"] = request.model
                    agent_env["CODER_MODEL"] = request.model
                    agent_env["LLM_MODEL"] = request.model
                    agent_env["LLM_PROVIDER"] = resolved_provider
                    agent_env["SEED"] = str(request.seed)
                    agent_env["ENABLE_REPO_GRAPH"] = "1" if request.enable_repo_graph else "0"
                    agent_env["ENABLE_STATE_MODEL_TEMPLATE"] = "1" if request.enable_state_model_template else "0"
                    agent_env["ENABLE_CALL_SIGNATURE_GUARD"] = "1" if request.enable_call_signature_guard else "0"
                    agent_env["AGENT_TELEMETRY_PATH"] = str(telem_path)
                    agent_env["PYTHONUNBUFFERED"] = "1"

                    agent_rc, agent_out, agent_elapsed = run_subprocess(
                        [sys.executable, str(REPO_ROOT / "agent.py")],
                        cwd=REPO_ROOT,
                        env=agent_env,
                        stdin_text=stdin_payload,
                        timeout_s=request.timeout_s,
                    )
                    agent_stdout_path = diag_dir / "agent.stdout.txt"
                    agent_stdout_path.write_text(agent_out, encoding="utf-8")

                    diff_text = get_workspace_diff(workspace)
                    telemetry, trajectory_hash = parse_agent_forensics(agent_out, telem_path, diff_text)
                    telemetry["agent_exit_code"] = agent_rc
                    telemetry["repair_memory_hits"] = len(memory_matches)
                    telemetry["memory_error"] = memory_errors[0] if memory_errors else None
                    telemetry["memory_matches"] = [
                        {"id": m.get("id"), "type": "exact" if m.get("match_tier") == 1 else "related"}
                        for m in memory_matches
                    ]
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
                        passed, post_rc, post_out, post_elapsed = verify_workspace_patch(
                            workspace, test_cmd, timeout_s=180
                        )
                        (diag_dir / "post_patch_test.log").write_text(post_out, encoding="utf-8")
                        telemetry["post_test_exit_code"] = post_rc
                        telemetry["post_test_elapsed_s"] = round(post_elapsed, 3)
                        outcome = "PASS" if passed else "FAIL"
                    if use_state_graph:
                        telemetry["mode"] = "state_graph_fallback"
                        telemetry["state_graph_stage"] = sg_stage
                        telemetry["state_graph_rejections"] = sg_rejections
                        telemetry["llm_calls"] = int(telemetry.get("llm_calls") or 0) + sg_calls
                        telemetry["attempts_total"] = int(telemetry.get("attempts_total") or 0) + sg_calls
                        telemetry["prompt_tokens_total"] = int(telemetry.get("prompt_tokens_total") or 0) + sg_prompt_tokens
                        telemetry["completion_tokens_total"] = int(telemetry.get("completion_tokens_total") or 0) + sg_completion_tokens
                        telemetry["total_tokens"] = int(telemetry.get("total_tokens") or 0) + sg_total_tokens
                        telemetry["latency_ms_total"] = int(telemetry.get("latency_ms_total") or 0) + sg_latency_ms
    finally:
        if not request.keep_workspace:
            shutil.rmtree(ws_parent, ignore_errors=True)
        else:
            telemetry["preserved_workspace"] = str(workspace)

    utc_finished_at = datetime.now(timezone.utc).isoformat()
    result = RepairResult(
        job_id=job_id,
        repo=request.repo,
        pr_number=request.pr_number,
        head_sha=request.head_sha,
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
    record_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result
