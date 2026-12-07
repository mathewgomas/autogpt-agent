# AutoGPT Agent Architecture

## Overview

AutoGPT-style autonomous software engineering agent built on Ollama-hosted models.

Current capabilities:

- Repository inspection
- Test discovery
- Tool calling
- Automated repair attempts
- Benchmark execution
- Failure analysis
- AST rewrite fallback

## Core Components

### agent.py

Main execution loop responsible for:

- Task execution
- Tool dispatch
- Model interactions
- Repair workflow
- Result evaluation

### planner.py

Responsible for:

- Planning
- Task decomposition
- Repair strategy generation

### tools/

Provides:

- Repository search
- File inspection
- Code modification
- Test execution

## Model Routing

### qwen2.5:0.5b

Purpose:

- Smoke tests
- Fast decisions
- Lightweight routing

### qwen2.5-coder:1.5b

Purpose:

- Repository inspection
- Root-cause analysis
- File editing

### qwen2.5-coder:3b / 7b

Purpose:

- Complex repairs
- Multi-file reasoning
- Benchmark execution

## Repair Pipeline

1. Run tests
2. Analyze failures
3. Generate repair plan
4. Create patch
5. Apply changes
6. Re-run tests
7. Evaluate outcome
8. Retry if necessary

## Safety Rules

- Never run git clean
- Never run git reset
- Never discard user changes
- Preserve untracked files
- Require successful tests before completion

## Future Enhancements

- GitHub Issue ingestion
- Automatic branch creation
- Automatic pull-request creation
- Multi-repository execution
- Long-running autonomous jobs

### repair_skill/ (V4.12 3-Stage Repair Pipeline & Memory Telemetry)

- **`repair_skill/state_graph.py` (`ENABLE_REPAIR_STATE_GRAPH=1`):** Deterministic 3-stage repair state machine (`localize -> generate -> verify`) that extracts the failing symbol and traceback context, generates candidate patches with temperature-escalated retries (`0.0 -> 0.22 -> 0.44`) and explicit `no_diff` rejection guidance, validates AST/diff and test execution before accepting, and falls back to `agent.py` (`state_graph_fallback`) if bounded attempts exhaust.
- **`repair_skill/memory_lookup.py` & `service/db/repository.py`:** Queries `repair_memory` by `failure_signature_hash`, repository, runner, and `error_types`, and reports separated `memory_retrieved`, `memory_enabled_no_hit`, and `memory_disabled` cohorts via `GET /metrics/memory` and `/dashboard`.

### service/github_client/ & CI (V4.13 GitHub App Auth & Automated PRs)

- **`service/github_client/app_auth.py`:** Mints short-lived GitHub App installation tokens from `GITHUB_APP_ID` / `GITHUB_APP_PRIVATE_KEY[_PATH]` (with `GITHUB_TOKEN` fallback), pushes verified fixes to `fix/repair-<job_id>` via `--force-with-lease`, opens pull requests with provenance tables, and reuses existing open PRs on HTTP `422` retries.
- **`.github/workflows/ci.yml`:** Runs ShellCheck, Python bytecode compilation, and the offline `pytest` suite on push and pull request.


### Service Architecture and GitHub Integration (V4)

- **Control Plane and Worker (`service/`, `docker-compose.service.yml`):** FastAPI webhook ingestion with HMAC-SHA256 verification for GitHub workflow failures and `/repair` PR issue-comment events. Celery and Redis provide background execution.
- **Persistence:** PostgreSQL stores repair jobs, attempts, artifacts, telemetry, and repair memory.
- **GitHub Authentication:** GitHub App RS256 authentication with installation-token caching and `GITHUB_TOKEN` fallback.
- **Automated Pull Requests:** Verified fixes are pushed to `fix/repair-<job_id>` branches, followed by automated PR creation. Existing open PRs are reused on HTTP 422 retries.
- **Repair Memory:** Retrieved repair-memory context can be injected into repair prompts, with retrieval and no-hit states tracked separately.
