from __future__ import annotations

import os
from typing import Any

from service.db.repository import mark_job_invalid_env, mark_job_running, record_job_completion
from service.github_client.app_auth import apply_patch_and_open_pr
from service.worker.celery_app import celery_app
from tools.run_github_repair import parse_args, run_github_repair


@celery_app.task(name="service.worker.tasks.execute_repair_job")
def execute_repair_job(job_id: str) -> dict[str, Any]:
    job = mark_job_running(job_id)

    model = os.environ.get("REPAIR_MODEL", "qwen2.5-coder:1.5b")
    timeout_s = os.environ.get("REPAIR_TIMEOUT_S", "180")
    execute_flag = os.environ.get("REPAIR_EXECUTE", "0") == "1"
    auto_open_pr = os.environ.get("AUTO_OPEN_PR", "0") == "1"

    argv = [
        "--repo",
        job["repo_full_name"],
        "--head-sha",
        job["head_sha"],
        "--model",
        model,
        "--timeout-s",
        timeout_s,
    ]
    if job.get("pr_number") is not None:
        argv.extend(["--pr", str(job["pr_number"])])
    if execute_flag:
        argv.append("--execute")

    try:
        record = run_github_repair(parse_args(argv))
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        mark_job_invalid_env(job_id, err_msg)
        return {"job_id": job_id, "outcome": "INVALID_ENV", "invalid": True, "error": err_msg}

    pr_url: str | None = None
    if auto_open_pr and record.outcome == "PASS" and record.diff_sha256:
        try:
            pr_url = apply_patch_and_open_pr(
                repo_full_name=job["repo_full_name"],
                base_branch=job.get("base_branch") or "main",
                head_sha=job["head_sha"],
                record=record,
            )
        except Exception as exc:
            record.telemetry["pr_creation_error"] = f"{type(exc).__name__}: {exc}"

    record_job_completion(job_id, record, model=model, pr_url=pr_url)
    return {"job_id": job_id, "outcome": record.outcome, "invalid": record.invalid, "pr_url": pr_url}
