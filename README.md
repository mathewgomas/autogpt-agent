# AutoGPT Autonomous GitHub Coding Agent

## Local CI & Model Benchmark Tiers

The agent harness isolates rewrites at the AST function level (`apply_function_rewrite`), validates signatures and imports before writing to disk, and gates completion on `pytest -x --tb=short`.

| Target | Scope | Recommended Model | Expected Behavior |
|---|---|---|---|
| `make test` | Unit & AST splicing tests (`tests/test_agent_core.py`) | None (offline) | Byte-compiles modules and verifies AST validation, target picking, and tool parsing. |
| `make benchmark-auto` | Single-file TDD bug repair (`/tmp/benchmark_project`) | `qwen2.5-coder:1.5b` | Repairs `calculator.py::multiply` via stubbed function rewrite and passes `pytest`. |
| `make ci-local` | Fast local CI gate (`test` + `benchmark-auto`) | `qwen2.5-coder:1.5b` | Runs unit tests followed by the single-file autonomous repair benchmark. |
| `make benchmark-multifile` | Multi-module dependency & arithmetic repair (`/tmp/benchmark_multifile`) | `qwen2.5-coder:3b` (local ceiling) | Passes intermittently on `qwen2.5-coder:3b` (`price * (1 - discount_pct / 100)` and `discounted * (1 + tax_rate)`). `qwen2.5-coder:7b` (`5.1 GB`) runs 100% on CPU (~12 min/response on this WSL2 host) and is reserved only for optional offline diff review (`ENABLE_DEEP_REVIEW=1`), not iterative loops. Override model/seed via `SEED=1 make benchmark-multifile MODEL=qwen2.5-coder:3b`. |
