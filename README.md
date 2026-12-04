# AutoGPT Autonomous GitHub Coding Agent

## Local CI & Model Benchmark Tiers

The agent harness isolates rewrites at the AST function level (`apply_function_rewrite`), validates signatures and imports before writing to disk, and gates completion on `pytest -x --tb=short`.

| Target | Scope | Recommended Model | Expected Behavior |
|---|---|---|---|
| `make test` | Unit & AST splicing tests (`tests/test_agent_core.py`) | None (offline) | Byte-compiles modules and verifies AST validation, target picking, and tool parsing. |
| `make benchmark-auto` | Single-file TDD bug repair (`/tmp/benchmark_project`) | `qwen2.5-coder:1.5b` | Repairs `calculator.py::multiply` via stubbed function rewrite and passes `pytest`. |
| `make ci-local` | Fast local CI gate (`test` + `benchmark-auto`) | `qwen2.5-coder:1.5b` | Runs unit tests followed by the single-file autonomous repair benchmark. |
| `make benchmark-multifile` | Multi-module dependency & arithmetic repair (`/tmp/benchmark_multifile`) | `qwen2.5-coder:3b` (local ceiling) | Passes intermittently on `qwen2.5-coder:3b` (`price * (1 - discount_pct / 100)` and `discounted * (1 + tax_rate)`). `qwen2.5-coder:7b` (`5.1 GB`) runs 100% on CPU (~12 min/response on this WSL2 host) and is reserved only for optional offline diff review (`ENABLE_DEEP_REVIEW=1`), not iterative loops. Override model/seed via `SEED=1 make benchmark-multifile MODEL=qwen2.5-coder:3b`. |

## V4.12 Repair Pipeline & Observability

- **3-Stage State Graph (`ENABLE_REPAIR_STATE_GRAPH=1`):** `repair_skill/state_graph.py` runs deterministic fault localization (`localize`), bounded candidate generation with retry temperature escalation (`generate`), and `pytest` verification (`verify`) before falling back to the full `agent.py` loop (`state_graph_fallback`).
- **Separated Memory Telemetry (`GET /metrics/memory` & `GET /dashboard`):** Reports `memory_enabled_runs`, `memory_hit_runs`, `memory_hit_rate`, and 3-way `retrieval_cohorts` (`memory_retrieved`, `memory_enabled_no_hit`, `memory_disabled`) backed by PostgreSQL.

## V4.13 GitHub CI & Automated PR Workflow

- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs `shellcheck scripts/*.sh`, `py_compile`, and offline `pytest -q` on `push` and `pull_request`.
- **Automated Pull Requests (`AUTO_OPEN_PR=1`):** Verified `PASS` jobs in `service/worker/tasks.py` authenticate via GitHub App installation tokens (`GITHUB_APP_ID` + `GITHUB_APP_PRIVATE_KEY[_PATH]`) or `GITHUB_TOKEN`, push `fix/repair-<job_id>`, open a PR with failure signature and verification telemetry, and persist `pr_url` to PostgreSQL and `/dashboard`.
