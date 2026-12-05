from __future__ import annotations

import os
from typing import Any

from repair_skill import RepairRequest, run_repair
from service.db.repository import find_latest_pr_for_signature, mark_job_invalid_env, mark_job_running, record_job_completion
from service.github_client.app_auth import apply_patch_and_open_pr, post_commit_status, post_issue_comment
from service.worker.celery_app import celery_app


def _maybe_report_commit_status(
    repo_full_name: str,
    head_sha: str,
    *,
    state: str,
    description: str,
) -> None:
    if os.environ.get("GITHUB_REPORT_STATUS", "0") != "1":
        return
    try:
        post_commit_status(repo_full_name, head_sha, state=state, description=description)
    except Exception:
        pass


@celery_app.task(name="service.worker.tasks.execute_repair_job")
def execute_repair_job(job_id: str) -> dict[str, Any]:
    job = mark_job_running(job_id)

    model = os.environ.get("REPAIR_MODEL", "qwen2.5-coder:1.5b")
    timeout_s = int(os.environ.get("REPAIR_TIMEOUT_S", "180"))
    execute_flag = os.environ.get("REPAIR_EXECUTE", "0") == "1"
    auto_open_pr = os.environ.get("AUTO_OPEN_PR", "0") == "1"
    enable_memory = os.environ.get("ENABLE_REPAIR_MEMORY", "1") == "1"

    _maybe_report_commit_status(
        job["repo_full_name"],
        job["head_sha"],
        state="pending",
        description=f"AutoGPT repair running ({job_id})",
    )

    request = RepairRequest(
        repo=job["repo_full_name"],
        head_sha=job["head_sha"],
        pr_number=job.get("pr_number"),
        model=model,
        timeout_s=timeout_s,
        enable_repair_memory=enable_memory,
        execute=execute_flag,
        job_id=job_id,
    )

    try:
        record = run_repair(request)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        mark_job_invalid_env(job_id, err_msg)
        _maybe_report_commit_status(
            job["repo_full_name"],
            job["head_sha"],
            state="error",
            description=f"AutoGPT repair env error ({job_id})",
        )
        return {"job_id": job_id, "outcome": "INVALID_ENV", "invalid": True, "error": err_msg}

    pr_url: str | None = None
    if auto_open_pr and record.outcome == "PASS" and record.diff_sha256:
        try:
            fr = getattr(record, "failure_report", None) or {}
            sig_hash = str(fr.get("failure_signature_hash") or "")
            try:
                existing_pr = find_latest_pr_for_signature(job["repo_full_name"], sig_hash) if sig_hash else None
            except Exception:
                existing_pr = None
            pr_url = apply_patch_and_open_pr(
                repo_full_name=job["repo_full_name"],
                base_branch=job.get("base_branch") or "main",
                head_sha=job["head_sha"],
                record=record,
                existing_pr_url=existing_pr,
            )
            if pr_url and job.get("pr_number") is not None:
                try:
                    post_issue_comment(
                        job["repo_full_name"],
                        int(job["pr_number"]),
                        f"Autonomous repair verified (`{record.job_id}`). Opened fix PR: {pr_url}",
                    )
                except Exception as comment_exc:
                    record.telemetry["pr_comment_error"] = f"{type(comment_exc).__name__}: {comment_exc}"
        except Exception as exc:
            record.telemetry["pr_creation_error"] = f"{type(exc).__name__}: {exc}"

    final_state = "success" if record.outcome == "PASS" else ("error" if record.invalid else "failure")
    _maybe_report_commit_status(
        job["repo_full_name"],
        job["head_sha"],
        state=final_state,
        description=f"AutoGPT repair {record.outcome} ({job_id})",
    )

    record_job_completion(job_id, record, model=model, pr_url=pr_url)
    return {
        "job_id": job_id,
        "outcome": record.outcome,
        "invalid": record.invalid,
        "pr_url": pr_url,
        "repair_memory_hits": int(record.telemetry.get("repair_memory_hits") or 0),
    }
