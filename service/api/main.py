from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query

from service.api.webhooks import router as webhooks_router
from service.db.repository import get_job_with_telemetry, list_recent_jobs, list_repair_memory

app = FastAPI(title="AutoGPT GitHub Repair Control Plane", version="0.1.0")
app.include_router(webhooks_router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/jobs")
def get_jobs(
    status: str | None = Query(default=None),
    repo: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    items = list_recent_jobs(status=status, repo_full_name=repo, limit=limit)
    return {"count": len(items), "jobs": items}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    record = get_job_with_telemetry(job_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return record


@app.get("/memory")
def get_memory(
    signature: str | None = Query(default=None),
    repo: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    items = list_repair_memory(failure_signature_hash=signature, repo_full_name=repo, limit=limit)
    return {"count": len(items), "entries": items}
