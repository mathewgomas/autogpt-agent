---
name: benchmark-triage
description: Triage failing autogpt-agent benchmark fixtures by comparing trajectories and patches against the oracle, classifying root causes, and isolating single-variable M7 experiments. Use when diagnosing benchmark-2hop, unlocalized_stateful, or single_file failures.
---

# Benchmark Triage

Diagnose failing benchmark fixtures systematically before editing `agent.py`, retrieval heuristics, or prompt templates.

## Workflow

1. **Reproduce the failing fixture in isolation**
   - Run the single failing fixture with `.venv/bin/python` and a fixed seed.
   - Verify whether the failure reproduces deterministically or stems from an environment/provider error (`PROVIDER_ERROR`, rate limit, missing `.venv/bin` on `PATH`).

2. **Compare workspace state against the oracle**
   - Diff the agent's final workspace patch against `oracle/fix.patch`.
   - Check whether the agent edited the owning module/boundary (e.g., `storage.py::BucketStore.save`) or patched symptoms in a caller.

3. **Inspect the trajectory**
   - Check tool call sequence, prompt token growth, repeated file reads, and rejected `patch_file` retries.
   - For stateful fixtures, verify sequential state transitions (`updated_at`, `last_ts`, `popleft()`, capacity caps, resource deductions) across consecutive calls rather than a single call.

4. **Classify the root cause**
   Assign one primary failure class per gap:
   - **provider-error**: API timeout, HTTP 401/402/429, malformed provider response, or subprocess environment error.
   - **retrieval**: Relevant file, callee, or state definition was omitted or truncated from context (`build_excerpt`, `repo_graph`).
   - **ranking**: Target symbol appeared in candidates (`pick_target`), but a lower-priority file or symbol was selected first.
   - **diagnosis**: Target file was inspected, but the model misidentified state ownership, unused parameters, or invariants.
   - **patch-generation / tool-ergonomics**: Right root cause identified, but the emitted edit broke syntax, failed AST rewrite guard, or retried a stale `target_block`.

5. **Design a single-variable experiment**
   - Formulate explicit `H0` / `H1` hypotheses and change one isolated variable at a time.
   - Archive baseline runs before re-running the identical fixture/seed set, and verify `pytest -q` stays green.
