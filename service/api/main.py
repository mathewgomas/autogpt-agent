from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from service.api.webhooks import router as webhooks_router
from service.db.repository import (
    get_job_with_telemetry,
    get_metrics_failures,
    get_metrics_latency,
    get_metrics_memory,
    get_metrics_models,
    get_metrics_summary,
    list_recent_jobs,
    list_repair_memory,
)

app = FastAPI(title="AutoGPT GitHub Repair Control Plane", version="0.2.0")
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
    error_type: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    items = list_repair_memory(
        failure_signature_hash=signature,
        repo_full_name=repo,
        error_type=error_type,
        limit=limit,
    )
    return {"count": len(items), "entries": items}


@app.get("/memory/{failure_signature_hash}")
def get_memory_by_signature(
    failure_signature_hash: str,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    items = list_repair_memory(failure_signature_hash=failure_signature_hash, limit=limit)
    return {"failure_signature_hash": failure_signature_hash, "count": len(items), "entries": items}


@app.get("/metrics/summary")
def metrics_summary() -> dict[str, Any]:
    return get_metrics_summary()


@app.get("/metrics/failures")
def metrics_failures() -> dict[str, Any]:
    return get_metrics_failures()


@app.get("/metrics/models")
def metrics_models() -> dict[str, Any]:
    return get_metrics_models()


@app.get("/metrics/latency")
def metrics_latency() -> dict[str, Any]:
    return get_metrics_latency()


@app.get("/metrics/memory")
def metrics_memory() -> dict[str, Any]:
    return get_metrics_memory()


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AutoGPT GitHub Repair Benchmark &amp; Telemetry Dashboard</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    h1, h2 { margin: 0 0 12px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }
    .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; }
    .val { font-size: 24px; font-weight: 700; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; margin-bottom: 24px; background: #1e293b; }
    th, td { padding: 8px 10px; border: 1px solid #334155; text-align: left; font-size: 13px; }
    th { background: #0b1220; color: #94a3b8; }
    code { color: #38bdf8; }
    .pass { color: #4ade80; font-weight: 600; }
    .invalid { color: #fbbf24; font-weight: 600; }
    .fail { color: #f87171; font-weight: 600; }
  </style>
</head>
<body>
  <h1>AutoGPT GitHub Repair — Evidence &amp; Telemetry Dashboard</h1>
  <p style="color:#94a3b8">Separates raw primary outcomes from execution-invalid provider/environment runs.</p>
  <div class="grid" id="summary-cards"></div>
  <h2>Memory Retrieval Cohorts (Memory Enabled vs. Memory Retrieved)</h2>
  <table id="memory-cohorts-table"><thead><tr><th>Cohort</th><th>Valid Runs</th><th>Passes</th><th>Pass Rate</th><th>Avg Calls</th><th>Avg Tokens</th><th>Avg Elapsed (s)</th></tr></thead><tbody></tbody></table>
  <h2>Model Performance</h2>
  <table id="models-table"><thead><tr><th>Model</th><th>Provider</th><th>Attempts</th><th>Passes</th><th>Invalid</th><th>Tokens</th><th>Avg Elapsed (s)</th></tr></thead><tbody></tbody></table>
  <h2>Failure Types</h2>
  <table id="failures-table"><thead><tr><th>Error Type</th><th>Total</th><th>Passes</th></tr></thead><tbody></tbody></table>
  <h2>Recent Repair Jobs</h2>
  <table id="jobs-table"><thead><tr><th>Job ID</th><th>Repo</th><th>Status</th><th>Signature</th><th>Diff SHA-256</th><th>PR</th></tr></thead><tbody></tbody></table>
  <script>
    async function load() {
      const [sum, lat, mem, mods, fails, jobs] = await Promise.all([
        fetch('/metrics/summary').then(r => r.json()),
        fetch('/metrics/latency').then(r => r.json()),
        fetch('/metrics/memory').then(r => r.json()),
        fetch('/metrics/models').then(r => r.json()),
        fetch('/metrics/failures').then(r => r.json()),
        fetch('/jobs?limit=15').then(r => r.json()),
      ]);
      const cards = [
        ['Jobs Total', sum.jobs_total],
        ['PASS', sum.pass],
        ['FAIL', sum.fail],
        ['PROVIDER_ERROR', sum.provider_error],
        ['TIMEOUT / INVALID_ENV', (sum.timeout || 0) + (sum.invalid_env || 0)],
        ['Valid Runs (PASS+FAIL)', sum.valid_runs ?? ((sum.pass || 0) + (sum.fail || 0))],
        ['Valid Pass Rate', ((sum.valid_pass_rate || 0) * 100).toFixed(1) + '%'],
        ['Raw Pass Rate', ((sum.raw_pass_rate || 0) * 100).toFixed(1) + '%'],
        ['Provider Error Rate', ((sum.provider_error_rate || 0) * 100).toFixed(1) + '%'],
        ['Invalid Env Rate', ((sum.invalid_env_rate || 0) * 100).toFixed(1) + '%'],
        ['Memory Entries', sum.memory_entries],
        ['Memory Hit Rate (Retrieved / Enabled)', `${mem.memory_hit_runs || 0} / ${mem.memory_enabled_runs || 0} (${((mem.memory_hit_rate || 0) * 100).toFixed(1)}%)`],
        ['P50 Latency (s)', lat.p50_s ?? 'N/A'],
        ['P95 Latency (s)', lat.p95_s ?? 'N/A'],
      ];
      document.getElementById('summary-cards').innerHTML = cards.map(
        ([k, v]) => `<div class="card"><div class="label">${k}</div><div class="val">${v}</div></div>`
      ).join('');
      document.querySelector('#memory-cohorts-table tbody').innerHTML = (mem.retrieval_cohorts || []).map(
        c => `<tr><td><code>${c.cohort}</code></td><td>${c.valid_runs}</td><td>${c.passes}</td><td>${((c.pass_rate || 0) * 100).toFixed(1)}%</td><td>${c.avg_llm_calls ?? ''}</td><td>${c.avg_total_tokens ?? ''}</td><td>${c.avg_elapsed_s ?? ''}</td></tr>`
      ).join('');
      document.querySelector('#models-table tbody').innerHTML = (mods.models || []).map(
        m => `<tr><td><code>${m.model}</code></td><td>${m.provider}</td><td>${m.attempts}</td><td>${m.passes}</td><td>${m.invalid_runs}</td><td>${m.tokens}</td><td>${m.avg_elapsed_s ?? ''}</td></tr>`
      ).join('');
      document.querySelector('#failures-table tbody').innerHTML = (fails.breakdown || []).map(
        f => `<tr><td><code>${f.error_type}</code></td><td>${f.total}</td><td>${f.pass}</td></tr>`
      ).join('');
      document.querySelector('#jobs-table tbody').innerHTML = (jobs.jobs || []).map(
        j => `<tr><td><code>${j.job_id}</code></td><td>${j.repo_full_name}</td><td class="${j.status === 'PASS' ? 'pass' : (j.invalid ? 'invalid' : 'fail')}">${j.status}</td><td><code>${j.failure_signature_hash || ''}</code></td><td><code>${(j.diff_sha256 || '').slice(0, 12)}</code></td><td>${j.pr_url ? `<a href="${j.pr_url}">${j.pr_url}</a>` : ''}</td></tr>`
      ).join('');
    }
    load();
  </script>
</body>
</html>
"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
