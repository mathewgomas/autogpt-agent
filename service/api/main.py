from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from service.api.webhooks import router as webhooks_router
from service.db.repository import get_job_with_telemetry

app = FastAPI(title="AutoGPT GitHub Repair Control Plane", version="0.1.0")
app.include_router(webhooks_router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    record = get_job_with_telemetry(job_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return record
