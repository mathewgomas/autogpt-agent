from __future__ import annotations

import hashlib
import hmac
import json
import os
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Request

from service.db.repository import enqueue_job
from service.worker.tasks import execute_repair_job

router = APIRouter(prefix="/webhooks", tags=["github"])


def verify_github_signature(secret: str, raw_body: bytes, signature_header: str | None) -> bool:
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)


@router.post("/github")
async def github_webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str | None = Header(default=None),
) -> dict[str, object]:
    raw_body = await request.body()
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()
    if secret and not verify_github_signature(secret, raw_body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256")

    payload = json.loads(raw_body.decode("utf-8"))
    repo_full_name = (payload.get("repository") or {}).get("full_name")
    if not repo_full_name:
        return {"accepted": False, "reason": "missing_repository"}

    if x_github_event == "workflow_run":
        wf = payload.get("workflow_run") or {}
        if payload.get("action") != "completed" or wf.get("conclusion") != "failure":
            return {"accepted": False, "reason": "ignored_workflow_state"}

        head_sha = wf.get("head_sha")
        workflow_run_id = wf.get("id")
        base_branch = wf.get("head_branch") or "main"
        prs = wf.get("pull_requests") or []
        pr_number = prs[0].get("number") if prs else None
        if not head_sha:
            return {"accepted": False, "reason": "missing_head_sha"}

        job_id = f"gh-{head_sha[:10]}-{uuid4().hex[:8]}"
        row, created = enqueue_job(
            job_id=job_id,
            repo_full_name=repo_full_name,
            head_sha=head_sha,
            trigger_event="workflow_run.failure",
            pr_number=pr_number,
            base_branch=base_branch,
            workflow_run_id=workflow_run_id,
        )
        if created:
            execute_repair_job.delay(row["job_id"])
        return {"accepted": True, "created": created, "job_id": row["job_id"]}

    if x_github_event == "issue_comment":
        comment_body = ((payload.get("comment") or {}).get("body") or "").strip()
        issue = payload.get("issue") or {}
        if payload.get("action") != "created" or not comment_body.startswith("/repair") or "pull_request" not in issue:
            return {"accepted": False, "reason": "ignored_comment"}

        pr_number = issue.get("number")
        head_sha = os.environ.get("MANUAL_HEAD_SHA_OVERRIDE") or f"pr-{pr_number}"
        job_id = f"gh-pr{pr_number}-{uuid4().hex[:8]}"
        row, created = enqueue_job(
            job_id=job_id,
            repo_full_name=repo_full_name,
            head_sha=head_sha,
            trigger_event="issue_comment.repair",
            pr_number=pr_number,
        )
        if created:
            execute_repair_job.delay(row["job_id"])
        return {"accepted": True, "created": created, "job_id": row["job_id"]}

    return {"accepted": False, "reason": f"unsupported_event:{x_github_event}"}
