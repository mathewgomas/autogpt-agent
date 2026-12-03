CREATE TABLE IF NOT EXISTS repair_jobs (
    job_id TEXT PRIMARY KEY,
    repo_full_name TEXT NOT NULL,
    pr_number INTEGER,
    head_sha TEXT NOT NULL,
    base_branch TEXT NOT NULL DEFAULT 'main',
    workflow_run_id BIGINT,
    trigger_event TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    invalid BOOLEAN NOT NULL DEFAULT FALSE,
    config_sha256 TEXT,
    diff_sha256 TEXT,
    trajectory_hash TEXT,
    failure_signature_hash TEXT,
    pr_url TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    UNIQUE (repo_full_name, head_sha, workflow_run_id)
);

CREATE TABLE IF NOT EXISTS repair_telemetry (
    job_id TEXT PRIMARY KEY REFERENCES repair_jobs(job_id) ON DELETE CASCADE,
    runner TEXT,
    failing_files JSONB NOT NULL DEFAULT '[]'::jsonb,
    failing_nodes JSONB NOT NULL DEFAULT '[]'::jsonb,
    error_types JSONB NOT NULL DEFAULT '[]'::jsonb,
    turn_count INTEGER NOT NULL DEFAULT 0,
    first_provider_error_turn INTEGER,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    attempts_total INTEGER NOT NULL DEFAULT 0,
    prompt_tokens_total INTEGER NOT NULL DEFAULT 0,
    completion_tokens_total INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms_total INTEGER NOT NULL DEFAULT 0,
    elapsed_s DOUBLE PRECISION NOT NULL DEFAULT 0,
    provider_error TEXT,
    diagnostics_dir TEXT,
    verified_patch TEXT,
    raw_record JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS repair_memory (
    id BIGSERIAL PRIMARY KEY,
    failure_signature_hash TEXT NOT NULL,
    repo_full_name TEXT NOT NULL,
    runner TEXT NOT NULL,
    error_types JSONB NOT NULL DEFAULT '[]'::jsonb,
    diff_sha256 TEXT NOT NULL,
    verified_patch TEXT NOT NULL,
    job_id TEXT REFERENCES repair_jobs(job_id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_repair_jobs_status ON repair_jobs(status);
CREATE INDEX IF NOT EXISTS idx_repair_memory_sig ON repair_memory(failure_signature_hash);

CREATE TABLE IF NOT EXISTS repair_attempts (
    id BIGSERIAL PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES repair_jobs(job_id) ON DELETE CASCADE,
    attempt_number INTEGER NOT NULL DEFAULT 1,
    model TEXT NOT NULL,
    provider TEXT,
    outcome TEXT NOT NULL,
    invalid BOOLEAN NOT NULL DEFAULT FALSE,
    config_sha256 TEXT,
    diff_sha256 TEXT,
    trajectory_hash TEXT,
    elapsed_s DOUBLE PRECISION NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS repair_artifacts (
    job_id TEXT PRIMARY KEY REFERENCES repair_jobs(job_id) ON DELETE CASCADE,
    verified_patch TEXT,
    failure_report JSONB NOT NULL DEFAULT '{}'::jsonb,
    agent_telemetry JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_record JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_repair_attempts_job_id ON repair_attempts(job_id);
