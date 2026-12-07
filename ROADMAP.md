# Roadmap

## Stage A: Tooling and Repository Inspection ✅

Completed (`milestone-v1` – `milestone-v2`)

### Goals

- Repository scanning and AST/symbol resolution
- File and test discovery
- Dependency graph indexing (`tools/repo_graph.py`)
- Tool dispatch framework (`tools/registry.py`)

### Results

- Repository inspection, symbol resolution, and dependency graph surfacing operational
- Tool registry and `tree_view` sanity checks integrated into `make ci-local`
- Automated `pytest` execution and model routing established across local Ollama models

---

## Stage B: Autonomous Repair & Guarded AST Fallbacks ✅

Completed (`milestone-v2` – `milestone-v3`)

### Goals

- Failure analysis and traceback target ranking
- Patch generation and AST rewrite fallback
- Undefined-name and reasoning-loop guards (`tools/name_check.py`)
- Controlled multi-seed benchmark validation (`BENCHMARKS.md`)

### Results

- Repair loop operational with `354` passing unit tests
- AST rewrite fallback, loop detection, and undefined-symbol validation guards active
- Single-file autonomous repair benchmark (`make benchmark`) passing (`2 passed in 0.01s`)

---

## Stage C: GitHub Issue / Workflow → Fix → PR Service ✅

Completed (`milestone-v4` — Service Architecture & GitHub Integration)

### Goals

- Ingest GitHub `workflow_run.failure` and `/repair` PR `issue_comment` webhooks
- Reproduce failures and execute repairs in isolated background workers
- Persist jobs, attempts, artifacts, telemetry, and repair memory in PostgreSQL
- Push verified fixes to `fix/repair-<job_id>` and open pull requests automatically

### Results

- FastAPI control plane (`POST /webhooks/github` with HMAC-SHA256 verification) and Celery/Redis worker (`execute_repair_job`) implemented in `service/` and `docker-compose.service.yml`
- PostgreSQL persistence (`repair_jobs`, `repair_attempts`, `repair_artifacts`, `repair_telemetry`, `repair_memory`) and byte-exact snapshot checksum verification (`benchmarks/memory_ablation.py`) operational
- GitHub App RS256 authentication (`service/github_client/app_auth.py`) with installation-token caching, `--force-with-lease` branch pushes, and HTTP `422` PR reuse verified

---

## Stage D: Milestone V5 — Multi-Hop Attribution, Memory Validation & Role-Separated Pipeline

In Progress (`milestone-v4` → `v5`)

### Goals

1. **Finalize V6 Forward-Seeded Memory Ablation:** Complete V6 evaluation runs against frozen `v5_reference_seeded.json` (`REPAIR_MAX_TOKENS=512`, `OLLAMA_REPEAT_PENALTY=1.0`, `LLM_MAX_RETRIES=0`, `LLM_TIMEOUT=150`), verify `snapshot_immutability_verified: True` across all seeds, and record pooled pass-rate lift in `BENCHMARKS.md`.
2. **Multi-Hop Attribution & Target-Pivoting (`benchmark-2hop`):** Update `pick_target()` and `describe_rewrite_rejection()` in `agent.py` so that when `ENABLE_REPO_GRAPH=1` surfaces an implicated leaf module and an entry-point caller rewrite triggers `undefined_name_error`, the loop pivots directly to the ranked leaf module rather than exhausting 3 rewrite rejections on the caller.
3. **Role-Separated Multi-Agent Pipeline:** Decompose the single-loop repair flow into typed Pydantic stages (**Triage / Graph Ranker** → **Patcher / Coder** → **Verifier / Reviewer**) running against local Ollama (`http://127.0.0.1:11434`), persisting per-stage artifacts into PostgreSQL (`repair_attempts`, `repair_artifacts`, `repair_telemetry`).
4. **Service Hardening & Multi-Runner Support:** Triage and patch the 6 Dependabot alerts (`2 moderate, 4 low`) on `mathewgomas/autogpt-agent`, add `vitest` / TypeScript monorepo runner support alongside `pytest` in the Celery worker, and verify webhook retry idempotency end-to-end.

### Deliverables

- Validated V6 memory-ablation summary table in `BENCHMARKS.md`
- Target-pivoting repair loop with positive McNemar lift on `benchmark-2hop` (`ENABLE_REPO_GRAPH=1` vs. `ENABLE_REPO_GRAPH=0`)
- Typed multi-stage repair pipeline (`Triage` → `Patcher` → `Verifier`) wired into `agent.py` and `service/`
- Clean Dependabot security status and dual `pytest` / `vitest` worker execution

### Exit Criteria

- All V6 seeds pass integrity checks (`snapshot_immutability_verified: True`) with zero infrastructure stalls
- `benchmark-2hop` moves off `0/10` under `ENABLE_REPO_GRAPH=1` with all unit tests passing
- Multi-stage repair pipeline and `vitest` worker support verified in CI

---

## Stage E: Multi-Repository Autonomous Operation

Planned (`v6+`)

### Goals

- Manage and prioritize repair queues across multiple repositories (`autogpt-agent`, `matrix-ready-build-system`, and monorepo workspaces)
- Maintain repository-scoped and cross-repository repair memory retrieval
- Surface live job telemetry, pass-rate trends, and PR provenance in a web dashboard

### Deliverables

- Multi-repository scheduling and priority queue
- Cross-repository memory indexing and retrieval benchmarks
- Operational telemetry dashboard and reporting

### Success Criteria

- Agent operates continuously across multiple repositories with bounded token budgets, verified test suites, and automated PR creation

---

## Long-Term Vision

Build an autonomous software engineering agent that:

1. Ingests failing CI runs and `/repair` requests across repositories
2. Investigates root causes across multi-hop module graphs and repair memory
3. Generates guarded, minimal patches across specialized reasoning stages
4. Runs `pytest` and `vitest` verification suites
5. Opens or updates pull requests with full provenance
6. Persists verified fixes into repair memory for future runs

while preserving user changes, snapshot immutability, and repository safety.
