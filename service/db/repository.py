from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from tools.run_github_repair import RepairRunRecord


def get_dsn() -> str:
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise RuntimeError("DATABASE_URL is not configured")
    return dsn


def init_schema(dsn: str | None = None) -> None:
    schema_sql = (Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8")
    with psycopg.connect(dsn or get_dsn(), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)


def enqueue_job(
    *,
    job_id: str,
    repo_full_name: str,
    head_sha: str,
    trigger_event: str,
    pr_number: int | None = None,
    base_branch: str = "main",
    workflow_run_id: int | None = None,
    dsn: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Insert QUEUED repair job idempotently. Returns (row, created)."""
    sql = """
    INSERT INTO repair_jobs (
        job_id, repo_full_name, pr_number, head_sha, base_branch,
        workflow_run_id, trigger_event, status
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, 'QUEUED')
    ON CONFLICT (repo_full_name, head_sha, workflow_run_id) DO NOTHING
    RETURNING *;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (job_id, repo_full_name, pr_number, head_sha, base_branch, workflow_run_id, trigger_event),
            )
            inserted = cur.fetchone()
            if inserted:
                return dict(inserted), True

            cur.execute(
                """
                SELECT * FROM repair_jobs
                WHERE repo_full_name = %s AND head_sha = %s
                  AND workflow_run_id IS NOT DISTINCT FROM %s
                LIMIT 1;
                """,
                (repo_full_name, head_sha, workflow_run_id),
            )
            existing = cur.fetchone()
            return dict(existing or {}), False


def mark_job_running(job_id: str, dsn: str | None = None) -> dict[str, Any]:
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE repair_jobs
                SET status = 'RUNNING', started_at = NOW()
                WHERE job_id = %s
                RETURNING *;
                """,
                (job_id,),
            )
            row = cur.fetchone()
            if not row:
                raise KeyError(f"Unknown repair job: {job_id}")
            return dict(row)


def mark_job_invalid_env(job_id: str, reason: str, dsn: str | None = None) -> None:
    """Transition a RUNNING job to INVALID_ENV when workspace setup or checkout fails."""
    with psycopg.connect(dsn or get_dsn(), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE repair_jobs
                SET status = 'INVALID_ENV',
                    invalid = TRUE,
                    finished_at = NOW()
                WHERE job_id = %s;
                """,
                (job_id,),
            )
            cur.execute(
                """
                INSERT INTO repair_telemetry (job_id, provider_error, raw_record)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (job_id) DO UPDATE SET
                    provider_error = EXCLUDED.provider_error,
                    raw_record = EXCLUDED.raw_record;
                """,
                (job_id, reason[:2000], json.dumps({"outcome": "INVALID_ENV", "invalid": True, "reason": reason[:2000]})),
            )


def _read_optional_json(path: Path) -> dict[str, Any]:
    if path.exists() and path.stat().st_size > 0:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def record_job_completion(
    job_id: str,
    record: RepairRunRecord,
    *,
    model: str = "unknown",
    pr_url: str | None = None,
    dsn: str | None = None,
) -> None:
    fr = record.failure_report or {}
    telem = record.telemetry or {}
    patch_text = ""
    if record.patch_file and Path(record.patch_file).exists():
        patch_text = Path(record.patch_file).read_text(encoding="utf-8", errors="replace")

    diag_dir = Path((record.artifacts or {}).get("diagnostics_dir", ""))
    failure_report_json = _read_optional_json(diag_dir / "failure_report.json") if diag_dir else fr
    agent_telemetry_json = _read_optional_json(diag_dir / "agent_telemetry.json") if diag_dir else telem
    raw_record_json = asdict(record)

    with psycopg.connect(dsn or get_dsn(), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE repair_jobs
                SET status = %s,
                    invalid = %s,
                    config_sha256 = %s,
                    diff_sha256 = %s,
                    trajectory_hash = %s,
                    failure_signature_hash = %s,
                    pr_url = COALESCE(%s, pr_url),
                    finished_at = NOW()
                WHERE job_id = %s;
                """,
                (
                    record.outcome,
                    record.invalid,
                    record.config_sha256,
                    record.diff_sha256,
                    record.trajectory_hash,
                    fr.get("failure_signature_hash"),
                    pr_url,
                    job_id,
                ),
            )

            cur.execute(
                """
                INSERT INTO repair_attempts (
                    job_id, attempt_number, model, provider, outcome, invalid,
                    config_sha256, diff_sha256, trajectory_hash, elapsed_s, started_at
                )
                VALUES (
                    %s,
                    COALESCE((SELECT MAX(attempt_number) + 1 FROM repair_attempts WHERE job_id = %s), 1),
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                );
                """,
                (
                    job_id,
                    job_id,
                    model,
                    agent_telemetry_json.get("provider"),
                    record.outcome,
                    record.invalid,
                    record.config_sha256,
                    record.diff_sha256,
                    record.trajectory_hash,
                    float(record.elapsed_s),
                    record.utc_started_at,
                ),
            )

            cur.execute(
                """
                INSERT INTO repair_artifacts (
                    job_id, verified_patch, failure_report, agent_telemetry, raw_record
                )
                VALUES (%s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
                ON CONFLICT (job_id) DO UPDATE SET
                    verified_patch = EXCLUDED.verified_patch,
                    failure_report = EXCLUDED.failure_report,
                    agent_telemetry = EXCLUDED.agent_telemetry,
                    raw_record = EXCLUDED.raw_record;
                """,
                (
                    job_id,
                    patch_text,
                    json.dumps(failure_report_json or fr),
                    json.dumps(agent_telemetry_json or telem),
                    json.dumps(raw_record_json),
                ),
            )

            cur.execute(
                """
                INSERT INTO repair_telemetry (
                    job_id, runner, failing_files, failing_nodes, error_types,
                    turn_count, first_provider_error_turn, llm_calls, attempts_total,
                    prompt_tokens_total, completion_tokens_total, total_tokens,
                    latency_ms_total, elapsed_s, provider_error, diagnostics_dir,
                    verified_patch, raw_record
                )
                VALUES (
                    %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                )
                ON CONFLICT (job_id) DO UPDATE SET
                    turn_count = EXCLUDED.turn_count,
                    llm_calls = EXCLUDED.llm_calls,
                    total_tokens = EXCLUDED.total_tokens,
                    latency_ms_total = EXCLUDED.latency_ms_total,
                    elapsed_s = EXCLUDED.elapsed_s,
                    provider_error = EXCLUDED.provider_error,
                    verified_patch = EXCLUDED.verified_patch,
                    raw_record = EXCLUDED.raw_record;
                """,
                (
                    job_id,
                    fr.get("runner"),
                    json.dumps(fr.get("failing_files", [])),
                    json.dumps(fr.get("failing_nodes", [])),
                    json.dumps(fr.get("error_types", [])),
                    int(telem.get("turn_count") or 0),
                    telem.get("first_provider_error_turn"),
                    int(telem.get("llm_calls") or 0),
                    int(telem.get("attempts_total") or 0),
                    int(telem.get("prompt_tokens_total") or 0),
                    int(telem.get("completion_tokens_total") or 0),
                    int(telem.get("total_tokens") or 0),
                    int(telem.get("latency_ms_total") or 0),
                    float(record.elapsed_s),
                    telem.get("provider_error"),
                    (record.artifacts or {}).get("diagnostics_dir"),
                    patch_text,
                    json.dumps(raw_record_json),
                ),
            )

            disable_mem_writes = os.environ.get("DISABLE_REPAIR_MEMORY_WRITES", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            if not disable_mem_writes and record.outcome == "PASS" and record.diff_sha256 and fr.get("failure_signature_hash"):
                cur.execute(
                    """
                    INSERT INTO repair_memory (
                        failure_signature_hash, repo_full_name, runner,
                        error_types, diff_sha256, verified_patch, job_id
                    )
                    VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s);
                    """,
                    (
                        fr["failure_signature_hash"],
                        record.repo,
                        fr.get("runner") or "unknown",
                        json.dumps(fr.get("error_types", [])),
                        record.diff_sha256,
                        patch_text,
                        job_id,
                    ),
                )


def get_job_with_telemetry(job_id: str, dsn: str | None = None) -> dict[str, Any] | None:
    """Fetch a repair_jobs row joined with telemetry and persisted artifacts."""
    sql = """
    SELECT
        j.job_id,
        j.repo_full_name,
        j.pr_number,
        j.head_sha,
        j.base_branch,
        j.workflow_run_id,
        j.trigger_event,
        j.status,
        j.invalid,
        j.config_sha256,
        j.diff_sha256,
        j.trajectory_hash,
        j.failure_signature_hash,
        j.pr_url,
        j.created_at,
        j.started_at,
        j.finished_at,
        t.runner,
        t.failing_files,
        t.failing_nodes,
        t.error_types,
        t.turn_count,
        t.first_provider_error_turn,
        t.llm_calls,
        t.attempts_total,
        t.prompt_tokens_total,
        t.completion_tokens_total,
        t.total_tokens,
        t.latency_ms_total,
        t.elapsed_s,
        t.provider_error,
        t.diagnostics_dir,
        COALESCE(a.verified_patch, t.verified_patch) AS verified_patch,
        a.failure_report,
        a.agent_telemetry
    FROM repair_jobs j
    LEFT JOIN repair_telemetry t ON t.job_id = j.job_id
    LEFT JOIN repair_artifacts a ON a.job_id = j.job_id
    WHERE j.job_id = %s
    LIMIT 1;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (job_id,))
            row = cur.fetchone()
            return dict(row) if row else None


def lookup_similar_repairs(
    *,
    failure_signature_hash: str,
    repo_full_name: str,
    runner: str,
    error_types: list[str] | None = None,
    limit: int = 2,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve prior verified repairs ranked by exact failure signature, repo, and error_types overlap."""
    resolved_dsn = (dsn or os.environ.get("DATABASE_URL", "")).strip()
    if not resolved_dsn:
        return []

    clean_errors = [str(e).strip() for e in (error_types or []) if str(e).strip()]
    sql = """
    SELECT
        id,
        failure_signature_hash,
        repo_full_name,
        runner,
        error_types,
        diff_sha256,
        verified_patch,
        job_id,
        created_at,
        CASE
            WHEN failure_signature_hash = %s THEN 1
            WHEN repo_full_name = %s AND runner = %s THEN 2
            ELSE 3
        END AS match_tier
    FROM repair_memory
    WHERE failure_signature_hash = %s
       OR (
            repo_full_name = %s
            AND runner = %s
            AND (
                jsonb_array_length(%s::jsonb) = 0
                OR EXISTS (
                    SELECT 1
                    FROM jsonb_array_elements_text(error_types) AS et(val)
                    WHERE et.val = ANY(%s::text[])
                )
            )
       )
    ORDER BY match_tier ASC, created_at DESC, id DESC
    LIMIT %s;
    """
    fetch_limit = max(limit * 3, 6)
    with psycopg.connect(resolved_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    failure_signature_hash,
                    repo_full_name,
                    runner,
                    failure_signature_hash,
                    repo_full_name,
                    runner,
                    json.dumps(clean_errors),
                    clean_errors,
                    fetch_limit,
                ),
            )
            rows = cur.fetchall()

    deduped: list[dict[str, Any]] = []
    seen_diffs: set[str] = set()
    for row in rows:
        item = dict(row)
        diff_hash = str(item.get("diff_sha256") or "")
        if diff_hash and diff_hash in seen_diffs:
            continue
        if diff_hash:
            seen_diffs.add(diff_hash)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def format_repair_memory_hint(matches: list[dict[str, Any]], *, max_patch_chars: int = 450) -> str:
    """Format retrieved repair_memory rows as a concise imperative hint safe for agent.py stdin."""
    if not matches:
        return ""
    parts: list[str] = []
    for m in matches:
        raw_patch = str(m.get("verified_patch") or "").strip()
        target_files: list[str] = []
        explicit_file = str(m.get("file") or m.get("target_file") or "").strip()
        if explicit_file:
            target_files.append(explicit_file)
        removed_lines: list[str] = []
        added_lines: list[str] = []
        for line in raw_patch.splitlines():
            if line.startswith("+++ b/"):
                fname = line[6:].strip()
                if fname and fname not in target_files:
                    target_files.append(fname)
            elif line.startswith("diff --git "):
                tokens = line.split()
                if len(tokens) >= 4 and tokens[3].startswith("b/"):
                    fname = tokens[3][2:].strip()
                    if fname and fname not in target_files:
                        target_files.append(fname)
            elif line.startswith("-") and not line.startswith("---"):
                removed_lines.append(line[1:].strip())
            elif line.startswith("+") and not line.startswith("+++"):
                added_lines.append(line[1:].strip())
        files_label = ", ".join(target_files) or "the implementation file"
        del_text = " ; ".join(removed_lines[:3])
        add_text = " ; ".join(added_lines[:3])
        if del_text and add_text:
            clause = f'in {files_label} replace "{del_text}" with "{add_text}"'
        elif add_text:
            clause = f'in {files_label} add "{add_text}"'
        elif del_text:
            clause = f'in {files_label} remove "{del_text}"'
        else:
            escaped = "\\n".join(raw_patch.splitlines())[:max_patch_chars]
            clause = f"in {files_label} apply: {escaped}"
        parts.append(clause)
    joined = " Known fix: " + " ; ".join(parts) + "."
    cap = max(80, int(max_patch_chars) + 60)
    if len(joined) > cap:
        joined = joined[: cap - 4].rstrip() + "..."
    return " ".join(joined.split())

def list_recent_jobs(
    *,
    status: str | None = None,
    repo_full_name: str | None = None,
    limit: int = 20,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """List recent repair_jobs rows optionally filtered by status and repository."""
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = %s")
        params.append(status.strip().upper())
    if repo_full_name:
        clauses.append("repo_full_name = %s")
        params.append(repo_full_name.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 100))
    params.append(safe_limit)

    sql = f"""
    SELECT
        job_id, repo_full_name, pr_number, head_sha, base_branch,
        workflow_run_id, trigger_event, status, invalid,
        failure_signature_hash, diff_sha256, trajectory_hash, pr_url,
        created_at, started_at, finished_at
    FROM repair_jobs
    {where_sql}
    ORDER BY created_at DESC
    LIMIT %s;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            return [dict(r) for r in cur.fetchall()]


def find_latest_pr_for_signature(
    repo_full_name: str,
    failure_signature_hash: str,
    *,
    dsn: str | None = None,
) -> str | None:
    """Return the most recent non-null pr_url for a passing repair with the same signature."""
    if not repo_full_name or not failure_signature_hash:
        return None
    sql = """
    SELECT pr_url
    FROM repair_jobs
    WHERE repo_full_name = %s
      AND failure_signature_hash = %s
      AND status = 'PASS'
      AND pr_url IS NOT NULL
      AND pr_url <> ''
    ORDER BY finished_at DESC NULLS LAST, created_at DESC
    LIMIT 1;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (repo_full_name.strip(), failure_signature_hash.strip()))
            row = cur.fetchone()
            return str(row["pr_url"]) if row and row.get("pr_url") else None


def list_repair_memory(
    *,
    failure_signature_hash: str | None = None,
    repo_full_name: str | None = None,
    error_type: str | None = None,
    limit: int = 20,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """List stored verified patches from repair_memory for operational inspection."""
    clauses: list[str] = []
    params: list[Any] = []
    if failure_signature_hash:
        clauses.append("failure_signature_hash = %s")
        params.append(failure_signature_hash.strip())
    if repo_full_name:
        clauses.append("repo_full_name = %s")
        params.append(repo_full_name.strip())
    if error_type:
        clauses.append("error_types ? %s")
        params.append(error_type.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 100))
    params.append(safe_limit)

    sql = f"""
    SELECT
        id, failure_signature_hash, repo_full_name, runner,
        error_types, diff_sha256, verified_patch, job_id, created_at
    FROM repair_memory
    {where_sql}
    ORDER BY created_at DESC, id DESC
    LIMIT %s;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            return [dict(r) for r in cur.fetchall()]



def get_metrics_summary(dsn: str | None = None) -> dict[str, Any]:
    """Return raw, valid-denominator, infrastructure quality, and repair memory reuse counts."""
    sql = """
    SELECT
        COUNT(*)::int AS jobs_total,
        COUNT(*) FILTER (WHERE j.status = 'PASS')::int AS pass,
        COUNT(*) FILTER (WHERE j.status = 'FAIL')::int AS fail,
        COUNT(*) FILTER (WHERE j.status = 'PROVIDER_ERROR')::int AS provider_error,
        COUNT(*) FILTER (WHERE j.status = 'TIMEOUT')::int AS timeout,
        COUNT(*) FILTER (WHERE j.status = 'INVALID_ENV')::int AS invalid_env,
        COUNT(*) FILTER (WHERE j.status = 'RUNNING')::int AS running,
        COUNT(*) FILTER (WHERE j.status = 'QUEUED')::int AS queued,
        (SELECT COUNT(*)::int FROM repair_memory) AS memory_entries,
        COUNT(*) FILTER (
            WHERE (t.raw_record->'telemetry') ? 'repair_memory_hits'
        )::int AS memory_queries,
        COUNT(*) FILTER (
            WHERE COALESCE((t.raw_record->'telemetry'->>'repair_memory_hits')::int, 0) > 0
        )::int AS memory_hits,
        COUNT(*) FILTER (
            WHERE j.status = 'PASS'
              AND COALESCE((t.raw_record->'telemetry'->>'repair_memory_hits')::int, 0) > 0
        )::int AS memory_assisted_repairs
    FROM repair_jobs j
    LEFT JOIN repair_telemetry t ON t.job_id = j.job_id;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            row = dict(cur.fetchone() or {})

    jobs_total = int(row.get("jobs_total") or 0)
    passed = int(row.get("pass") or 0)
    failed = int(row.get("fail") or 0)
    prov_err = int(row.get("provider_error") or 0)
    inv_env = int(row.get("invalid_env") or 0)
    valid_runs = passed + failed

    row["valid_runs"] = valid_runs
    row["raw_pass_rate"] = round(passed / jobs_total, 4) if jobs_total > 0 else 0.0
    row["valid_pass_rate"] = round(passed / valid_runs, 4) if valid_runs > 0 else 0.0
    mem_queries = int(row.get("memory_queries") or 0)
    mem_hits = int(row.get("memory_hits") or 0)
    row["provider_error_rate"] = round(prov_err / jobs_total, 4) if jobs_total > 0 else 0.0
    row["invalid_env_rate"] = round(inv_env / jobs_total, 4) if jobs_total > 0 else 0.0
    row["memory_hit_rate"] = round(mem_hits / mem_queries, 4) if mem_queries > 0 else 0.0
    return row


def get_metrics_failures(dsn: str | None = None) -> dict[str, Any]:
    """Aggregate frequency and pass counts by error_type from repair_telemetry."""
    sql = """
    SELECT
        err.value AS error_type,
        COUNT(*)::int AS total,
        COUNT(*) FILTER (WHERE j.status = 'PASS')::int AS pass
    FROM repair_telemetry t
    JOIN repair_jobs j ON j.job_id = t.job_id
    CROSS JOIN LATERAL jsonb_array_elements_text(t.error_types) AS err(value)
    GROUP BY err.value
    ORDER BY total DESC, err.value ASC;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = [dict(r) for r in cur.fetchall()]
    counts = {r["error_type"]: r["total"] for r in rows}
    return {"counts": counts, "breakdown": rows}


def get_metrics_models(dsn: str | None = None) -> dict[str, Any]:
    """Aggregate attempts, pass counts, tokens, and latency grouped by model and provider."""
    sql = """
    SELECT
        a.model,
        COALESCE(a.provider, 'unknown') AS provider,
        COUNT(*)::int AS attempts,
        COUNT(*) FILTER (WHERE a.outcome = 'PASS')::int AS passes,
        COUNT(*) FILTER (WHERE a.invalid IS TRUE)::int AS invalid_runs,
        COALESCE(SUM(t.total_tokens), 0)::bigint AS tokens,
        ROUND(AVG(a.elapsed_s)::numeric, 3)::float AS avg_elapsed_s
    FROM repair_attempts a
    LEFT JOIN repair_telemetry t ON t.job_id = a.job_id
    GROUP BY a.model, COALESCE(a.provider, 'unknown')
    ORDER BY attempts DESC, a.model ASC;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = [dict(r) for r in cur.fetchall()]
    return {"models": rows}


def get_metrics_latency(dsn: str | None = None) -> dict[str, Any]:
    """Compute P50, P95, and P99 elapsed_s across finished repair jobs."""
    sql = """
    SELECT
        COUNT(*) FILTER (WHERE finished_at IS NOT NULL)::int AS finished_count,
        ROUND(
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (finished_at - started_at)))
            FILTER (WHERE finished_at IS NOT NULL AND started_at IS NOT NULL)::numeric,
            3
        )::float AS p50_s,
        ROUND(
            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (finished_at - started_at)))
            FILTER (WHERE finished_at IS NOT NULL AND started_at IS NOT NULL)::numeric,
            3
        )::float AS p95_s,
        ROUND(
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (finished_at - started_at)))
            FILTER (WHERE finished_at IS NOT NULL AND started_at IS NOT NULL)::numeric,
            3
        )::float AS p99_s,
        ROUND(
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (finished_at - started_at)))
            FILTER (WHERE status = 'PASS' AND finished_at IS NOT NULL AND started_at IS NOT NULL)::numeric,
            3
        )::float AS pass_p50_s
    FROM repair_jobs;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return dict(cur.fetchone() or {})



def get_metrics_memory(dsn: str | None = None) -> dict[str, Any]:
    """Compare valid run efficiency separating Memory Enabled vs. Memory Retrieved cohorts."""
    sql = """
    SELECT
        CASE
            WHEN COALESCE((t.raw_record->'telemetry'->>'repair_memory_hits')::int, 0) > 0
            THEN 'memory_assisted'
            ELSE 'unassisted'
        END AS cohort,
        COUNT(*)::int AS valid_runs,
        COUNT(*) FILTER (WHERE j.status = 'PASS')::int AS passes,
        ROUND(AVG(t.llm_calls)::numeric, 2)::float AS avg_llm_calls,
        ROUND(AVG(t.total_tokens)::numeric, 1)::float AS avg_total_tokens,
        ROUND(AVG(t.elapsed_s)::numeric, 3)::float AS avg_elapsed_s
    FROM repair_jobs j
    JOIN repair_telemetry t ON t.job_id = j.job_id
    WHERE j.status IN ('PASS', 'FAIL')
    GROUP BY cohort
    ORDER BY cohort ASC;
    """
    retrieval_sql = """
    WITH classified AS (
        SELECT
            j.status,
            t.llm_calls,
            t.total_tokens,
            t.elapsed_s,
            COALESCE((t.raw_record->'telemetry'->>'repair_memory_hits')::int, 0) AS hits,
            CASE
                WHEN LOWER(COALESCE(
                    t.raw_record->'telemetry'->>'enable_repair_memory',
                    t.raw_record->'config'->>'enable_repair_memory',
                    'true'
                )) = 'false'
                THEN FALSE
                ELSE TRUE
            END AS memory_enabled
        FROM repair_jobs j
        JOIN repair_telemetry t ON t.job_id = j.job_id
        WHERE j.status IN ('PASS', 'FAIL')
    )
    SELECT
        CASE
            WHEN NOT memory_enabled THEN 'memory_disabled'
            WHEN hits > 0 THEN 'memory_retrieved'
            ELSE 'memory_enabled_no_hit'
        END AS cohort,
        COUNT(*)::int AS valid_runs,
        COUNT(*) FILTER (WHERE status = 'PASS')::int AS passes,
        ROUND(
            (COUNT(*) FILTER (WHERE status = 'PASS'))::numeric / NULLIF(COUNT(*), 0),
            4
        )::float AS pass_rate,
        ROUND(AVG(llm_calls)::numeric, 2)::float AS avg_llm_calls,
        ROUND(AVG(total_tokens)::numeric, 1)::float AS avg_total_tokens,
        ROUND(AVG(elapsed_s)::numeric, 3)::float AS avg_elapsed_s
    FROM classified
    GROUP BY 1
    ORDER BY 1 ASC;
    """
    with psycopg.connect(dsn or get_dsn(), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = [dict(r) for r in cur.fetchall()]
            cur.execute(retrieval_sql)
            retrieval_rows = [dict(r) for r in cur.fetchall()]

    by_cohort = {r["cohort"]: r for r in retrieval_rows}
    retrieved_runs = int((by_cohort.get("memory_retrieved") or {}).get("valid_runs") or 0)
    enabled_no_hit_runs = int((by_cohort.get("memory_enabled_no_hit") or {}).get("valid_runs") or 0)
    memory_enabled_runs = retrieved_runs + enabled_no_hit_runs
    memory_hit_rate = round(retrieved_runs / memory_enabled_runs, 4) if memory_enabled_runs > 0 else 0.0

    return {
        "memory_enabled_runs": memory_enabled_runs,
        "memory_hit_runs": retrieved_runs,
        "memory_hit_rate": memory_hit_rate,
        "retrieval_cohorts": retrieval_rows,
        "cohorts": rows,
    }
