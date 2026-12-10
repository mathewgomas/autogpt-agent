# Benchmarks

## Table of Contents

- [Overview](#overview)
- [Test Suite Status](#test-suite-status)
  - [Latest Verified Result](#latest-verified-result)
- [Historical Validation Evidence](#historical-validation-evidence)
  - [Resolver Stabilization](#resolver-stabilization)
  - [AST Rewrite Fallback](#ast-rewrite-fallback)
  - [Autonomous Repair Loop](#autonomous-repair-loop)
- [M7A–M7G: Trajectory Control and Diagnosis Improvements](#m7am7g-trajectory-control-and-diagnosis-improvements)
- [M7H: Patch Dispatch Guardrails Evaluation](#m7h-patch-dispatch-guardrails-evaluation)
- [M6.7 Cross-Provider Evaluation: Z.AI `glm-4.7-flash` vs. Local `qwen2.5-coder:3b`](#m67-cross-provider-evaluation-zai-glm-47-flash-vs-local-qwen25-coder3b)
- [M6.6.1 Post-Edit `pytest` Recovery Against Baseline Source](#m661-post-edit-pytest-recovery-against-baseline-source)
- [M6.6 Indentation-Aware `patch_file` & Gated Stale-Cursor Recovery](#m66-indentation-aware-patchfile--gated-stale-cursor-recovery)
- [M6.5.1 Stateful Token-Cap & Prompt-Preservation Evaluation](#m651-stateful-token-cap--prompt-preservation-evaluation)
- [M6.5 Live State-Transition Execution Trace Evaluation](#m65-live-state-transition-execution-trace-evaluation)
- [M6.4 Stateful Trace & Rewrite-Preservation Checkpoint](#m64-stateful-trace--rewrite-preservation-checkpoint)
- [M6.3 Stateful Diagnosis Evaluation](#m63-stateful-diagnosis-evaluation)
- [M6.3 Numeric Diagnosis Evaluation](#m63-numeric-diagnosis-evaluation)
- [M6.2 Prompt Attribution Study](#m62-prompt-attribution-study)
- [M5.1 Calibration Baseline (M6 Before-State)](#m51-calibration-baseline-m6-before-state)
- [Seeded Benchmark Runs](#seeded-benchmark-runs)
  - [2-Hop Hidden-Dependency Benchmark (`benchmark-2hop`)](#2-hop-hidden-dependency-benchmark-benchmark-2hop)
- [Model Evaluation](#model-evaluation)
  - [qwen2.5:0.5b](#qwen2505b)
  - [qwen2.5-coder:1.5b](#qwen25-coder15b)
  - [qwen2.5-coder:3b](#qwen25-coder3b)
  - [qwen2.5-coder:7b](#qwen25-coder7b)
- [Safety Validation](#safety-validation)
- [Future Benchmark Goals](#future-benchmark-goals)
  - [Attribution Caveat (`ENABLE_REPAIR_PLAN` vs. Numeric Diagnosis)](#attribution-caveat-enablerepairplan-vs-numeric-diagnosis)
  - [M8 State-Model Hint Experiment (`unlocalized_stateful`, `glm-4.7-flash`, Seeds 1 / 3 / 5)](#m8-state-model-hint-experiment-unlocalizedstateful-glm-47-flash-seeds-1--3--5)
    - [M8.2 State-Model Guard Validation (`glm-4.7-flash`, `unlocalized_stateful`)](#m82-state-model-guard-validation-glm-47-flash-unlocalizedstateful)
  - [M8.2 Ablation Study (`glm-4.7-flash` on `unlocalized_stateful`)](#m82-ablation-study-glm-47-flash-on-unlocalizedstateful)
    - [Provenance & Outcome Class Definitions](#provenance--outcome-class-definitions)
    - [Cohort 2 Controlled Set (`results/m8_2_ablation/runs/`, Seeds `2, 4, 6, 7, 8`)](#cohort-2-controlled-set-resultsm82ablationruns-seeds-2-4-6-7-8)
    - [Isolated Seed 6 Rerun Batch (`results/m8_2_ablation/runs_rerun_provider_cells/`)](#isolated-seed-6-rerun-batch-resultsm82ablationrunsrerunprovidercells)
    - [Cohort 3 Set (`results/m8_2_ablation/runs_cohort3/`, Seeds `9, 10, 11, 12` — `16` Primaries, Mostly Provider Noise)](#cohort-3-set-resultsm82ablationrunscohort3-seeds-9-10-11-12--16-primaries-mostly-provider-noise)
    - [Pooled Controlled Summary (`Cohort 2 [2,4,6,7,8]` + `Cohort 3 [9,10,11,12]`, `N=9` Seeds, Pilot Excluded)](#pooled-controlled-summary-cohort-2-24678--cohort-3-9101112-n9-seeds-pilot-excluded)
    - [Evidentiary Synthesis & Statistical Power](#evidentiary-synthesis--statistical-power)
  - [Milestone V4 — Autonomous GitHub Repair Service Verification (`2026-12-03` – `2026-12-04`)](#milestone-v4--autonomous-github-repair-service-verification-2026-12-03--2026-12-04)
    - [Measured End-to-End & Unit Verification](#measured-end-to-end--unit-verification)
  - [Smoke run 20261205T185544Z (n=1 per arm)](#smoke-run-20261205t185544z-n1-per-arm)
  - [Batch 20261205T190114Z (3 seeds × 6 fixtures × 2 arms — frozen `v5_reference_seeded.json`)](#batch-20261205t190114z-3-seeds--6-fixtures--2-arms--frozen-v5referenceseededjson)
  - [Smoke batch 20261206T003808Z (1 fixture `wrong_operator`, 3 seeds per arm)](#smoke-batch-20261206t003808z-1-fixture-wrongoperator-3-seeds-per-arm)
  - [Smoke batch 20261206T003808Z (1 fixture `wrong_operator`, 3 seeds per arm)](#smoke-batch-20261206t003808z-1-fixture-wrongoperator-3-seeds-per-arm)
  - [Batch 20261206T031955Z (6 fixtures × 3 seeds × 2 arms — frozen `v5_reference_seeded.json`, exact-bug reuse)](#batch-20261206t031955z-6-fixtures--3-seeds--2-arms--frozen-v5referenceseededjson-exact-bug-reuse)
  - [Batch 20261206T054621Z (2 fixtures `missing_return,wrong_import` × 3 seeds `3,2,1` × 2 arms — post-hint & path-filter fix)](#batch-20261206t054621z-2-fixtures-missingreturnwrongimport--3-seeds-321--2-arms--post-hint--path-filter-fix)
  - [Batch 20261206T064020Z (6 fixtures × 3 seeds `3,2,1` × 2 arms — frozen `v5_reference_seeded.json`, exact-bug reuse)](#batch-20261206t064020z-6-fixtures--3-seeds-321--2-arms--frozen-v5referenceseededjson-exact-bug-reuse)
  - [Diagnostic & Partial Batches `20261206T074248Z`–`20261206T100651Z` (Isolation & Sampling Parameter Checks)](#diagnostic--partial-batches-20261206t074248z20261206t100651z-isolation--sampling-parameter-checks)
  - [Batch `20261207T040116Z` (6 fixtures × forward seeds `1,2,3` × 2 arms — incomplete, infrastructure-confounded; commit `4804c941`)](#batch-20261207t040116z-6-fixtures--forward-seeds-123--2-arms--incomplete-infrastructure-confounded-commit-4804c941)
  - [Harness & Hint Comparability Note (`unlocalized_stateful`, `2026-12-09`)](#harness--hint-comparability-note-unlocalizedstateful-2026-12-09)
    - [Post-`0c0d8648` 3-Arm Capability & Budget Check on `unlocalized_stateful` (`2026-12-09`)](#post-0c0d8648-3-arm-capability--budget-check-on-unlocalizedstateful-2026-12-09)
    - [V6 Calibrated Forward-Seed A/B Sweep (`qwen2.5-coder:3b`, `2026-12-09`)](#v6-calibrated-forward-seed-ab-sweep-qwen25-coder3b-2026-12-09)
    - [V6 Replication & Combined 72-Run Summary (`qwen2.5-coder:3b`, `2026-12-10`)](#v6-replication--combined-72-run-summary-qwen25-coder3b-2026-12-10)

---




















































## Overview

This document tracks verified benchmark and validation results for the AutoGPT Agent project.

---

## Test Suite Status

### Latest Verified Result

370/370 tests passing

Status: PASS

Notes:

- Resolver tests passing
- Tool-call handling validated
- AST rewrite fallback integrated
- Regression coverage maintained
- 2-hop repo graph context & oracle acceptance guards validated

---

## Historical Validation Evidence

### Resolver Stabilization

Status: PASS

Results:

- Resolver test suite completed successfully
- Stage A validation completed
- Repository inspection workflow verified

---

### AST Rewrite Fallback

Status: PASS

Results:

- AST function rewrite fallback implemented
- Recovery path activated after repeated failures
- Additional test coverage added

Observed Output:

Added AST function-rewrite fallback at same_failure_count == 3

---

### Autonomous Repair Loop

Status: PASS

Capabilities Validated:

- Failure detection
- Failure classification
- Patch generation
- Patch application
- Test rerun workflow
- Repair retry logic

---

## M7A–M7G: Trajectory Control and Diagnosis Improvements

Controlled single-variable evaluation on `unlocalized_stateful` (`seed=1`, `glm-4.7-flash` on Z.AI, `--repo-graph 1`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_CASE_FIX_TEMPLATE=0`, `ENABLE_TRACE_PROMPT=0`, `244/244` unit tests passing):

**Changes Evaluated (`m7-benchmark-triage`):**
- **M7A (`f754a6b3`):** Included live target function source in `patch_file` rejection errors (`Current <fn> in '<path>':`) so the model can self-correct stale `target_block` snippets without re-reading the file.
- **M7B (`815927a5`):** Bounded `reasoning_loop_streak` to abort after 3 consecutive Loop Guard cycles instead of burning full 30-turn / 600s timeouts.
- **M7C (`a88c17d9`, `366c6c72`):** Allowed one function-context recovery turn per `(file, function)` on `patch_file` mismatch before escalating to forced rewrite, preventing cross-module `storage.py` edits from being hijacked into rewriting `limiter.py::allow`.
- **M7D (`46cd1a94`):** Resolved `self.<attr>` instance calls in `tools/repo_graph.py` (`TenantLimiter.allow -> storage.py::BucketStore.save`) and added static AST detection of unused parameters on cross-module callees (`BucketStore.save ignores parameter 'now'`).
- **M7E (`27e23bd5`):** Wired `_build_repo_context` into the initial repair bootstrap prompt when `--repo-graph 1` is active and `ENABLE_REPAIR_PLAN=0`.
- **M7F (`d7364934`):** Prioritized `Unused callee parameters:` ahead of definition snippets in `format_repo_context` so tight character budgets (`budget=1200`) never truncate callee warnings.
- **M7G (`317d9a4d`):** Added `detect_repetitive_reasoning_block` to catch intra-turn single-paragraph sentence and n-gram degeneration before burning additional turns.

| Run / Trajectory | Commit | Step | Outcome | Calls | Prompt Tokens | Duration | Key Observation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `35d810a2` | `8d888d0` | Baseline (`--repo-graph 1`) | `TIMEOUT` | 10 | 46,831 | 600.51s | Repeated patch rejections & diagnosis oscillation |
| `33e21edc` | `f754a6b3` | **M7A** (function context on rejection) | `PROVIDER_ERROR` (429) | 30 | 85,856 | 469.77s | Self-corrected patches, hit Z.AI 429 overload |
| `31fdc8c8` | `815927a5` | **M7A + M7B** (3-strike Loop Guard abort) | `FAIL` (clean exit) | **6** | **12,849** | **130.51s** | **-78% duration**, **-73% prompt tokens** vs. baseline |
| `2ae5b41a` | `a88c17d9` | **M7C** (function-context recovery pre-rewrite) | `TIMEOUT` | 22 | 136,228 | 600.41s | Unblocked `storage.py` edits; unbounded retry turns |
| `e1989a5a` | `27e23bd5` | **M7C-bound + M7D + M7E** (Turn 1 repo-graph) | `FAIL` (clean exit) | **13** | **51,603** | **191.92s** | 5 clean `patch_file` edits across `storage.py` & `limiter.py` |
| `a65edb7d` | `d7364934` | **M7F** (prioritized unused-param warning) | `TIMEOUT` | 29 | — | 600.44s | Turn 19 intra-turn token degeneration (addressed by M7G) |

**Conclusions (Validated vs. Unproven):**
- **Validated — Guardrails & Recovery Efficiency:** Bounded patch-rejection recovery (`M7A`/`M7C`) and 3-strike Loop Guard termination (`M7B`) cut wasted `unlocalized_stateful` runtimes from `600.51s` (`35d810a2`) down to `130.51s` (`31fdc8c8`) and `191.92s` (`e1989a5a`) with clean non-timeout exits.
- **Validated — Diagnosis Bottleneck (`BucketStore.save`):** Even when `Primary target: storage.py`, `TenantLimiter.allow -> storage.py::BucketStore.save`, and `BucketStore.save ignores parameter 'now'` were surfaced at Turn 1, `glm-4.7-flash` (with `ENABLE_REPAIR_PLAN=0` and `ENABLE_CASE_FIX_TEMPLATE=0`) still failed to infer cross-module state ownership across `BucketStore.save` + `TenantLimiter.allow`/`remaining`. The bottleneck is **diagnosis scaffolding**, not symbol retrieval or module ranking.
- **Next Hypothesis (M8 / Diagnosis Attribution):** Test `ENABLE_REPAIR_PLAN=1` (`ENABLE_CASE_FIX_TEMPLATE=0`, `seed=1`, `glm-4.7-flash`) on the M7G codebase (`317d9a4d`) to isolate whether structured diagnosis scaffolding resolves `unlocalized_stateful`.


## M7H: Patch Dispatch Guardrails Evaluation

M7H implemented no-op patch rejection, repeated rejected-patch signature detection, a per-path `patch_file` dispatch cap of 6, and a run-level consecutive no-op streak bound (`040097fc`, `80e40154`). These protections are covered by unit tests; the latest verified full-suite baseline is **256/256 passing**. The benchmark runs below used commit `80e40154`.

**Controlled benchmark configuration:** `unlocalized_stateful`, `glm-4.7-flash` on Z.AI, `--repo-graph 1`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_CASE_FIX_TEMPLATE=0`, `ENABLE_TRACE_PROMPT=0`. The runner's wall-clock timeout was configured at 600 seconds; all three runs completed without timing out. The archived per-run configuration also records `LLM_TIMEOUT=180`, which is a separate setting.

| Seed | Trajectory | Outcome | Calls | Duration | Post-tests | Case-fix template | Cross-module diagnosis in first request | No-op rejects | Repeat rejects | Dispatch cap | Forced AST rewrite | Rewrite result | Stagnation Guard (5) | Final termination |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 1 | `cbd22410` | `FAIL` | 20 | 311.14s | 0/4 | 0 | Unverified | 0 | 0 | 0 | 0 | — | 1 | Stagnation Guard |
| 3 | `3a0ca829` | `FAIL` | 28 | 329.10s | 2/4 | 0 | Unverified | 0 | 0 | 0 | 1 | Rejected: unknown `rec.idle_ttl` attribute | 0 | Loop Guard: repeated reasoning |
| 5 | `2eb6d056` | `FAIL` | 25 | 261.35s | 2/4 | 0 | Unverified | 0 | 0 | 0 | 0 | — | 1 | Stagnation Guard |

**Guard utilization:** No-op rejection, repeated-patch rejection, and the six-dispatch-per-path cap had zero hits in all three runs. Seed 3's one forced AST rewrite was rejected by validation (`Unknown attribute 'rec.idle_ttl' on 'BucketRecord'`). The five-turn Stagnation Guard aborted seeds 1 and 5. Seed 3 ended at Turn 28/30 when the Loop Guard aborted after three repeated-reasoning turns without progress.

**Provenance:** The archived run records are in `/tmp/autogpt_m7_seed135_results_retry_20261128/unlocalized_stateful.jsonl`. Per-seed diagnostics, including `run.json`, `agent.stdout.txt`, and `post_test.stdout.txt`, are under `/tmp/autogpt_m7_seed135_results_retry_20261128/diagnostics/` in directories named with the corresponding timestamp, seed, and trajectory hash. The archived records identify commit `80e40154`, the configuration, trajectory hashes, durations, outcomes, and `timed_out=false`.

**Comparability caveat:** These runs used `ENABLE_CASE_FIX_TEMPLATE=0`; earlier comparison bundles used `ENABLE_CASE_FIX_TEMPLATE=1`. Z.AI latency also varied substantially in earlier rounds. Therefore, durations should not be treated as directly comparable across those rounds.

**Conclusion (limited to these runs):** M7H's patch-dispatch protections were implemented and unit-tested, but none of the three runs triggered the no-op, repeated-patch, or dispatch-cap guards. Each run ended `FAIL`. The zero hits mean these guardrails neither helped nor hurt these particular runs because they were not activated. This is a null result for M7H's benchmark effect, not evidence establishing the cause of the failures. Seed 3's forced AST rewrite was attempted but rejected; it did not produce a validated repair.
---

## M6.7 Cross-Provider Evaluation: Z.AI `glm-4.7-flash` vs. Local `qwen2.5-coder:3b`

Archived in `benchlogs/m6.7_glm47flash_zai.txt` (`ENABLE_STATEFUL_AUTOFIX=0`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`):

| Benchmark | `qwen2.5-coder:3b` (`ollama`) | `glm-4.7-flash` (`z.ai`) | Valid / `PROVIDER_ERROR` | Avg Latency | Avg Tokens | Distinct Trajectories |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `multifile_2` | 50.0% (27/54) | **100.0% (4/4)** | 4 valid, 2 `PROVIDER_ERROR` | 53.60s | 5,806 | 4 |
| `multifile_3` | 71.1% (32/45) | **100.0% (5/5)** | 5 valid, 0 `PROVIDER_ERROR` | 35.46s | 6,137 | 2 |
| `twohop` | 60.7% (17/28) | **100.0% (5/5)** | 5 valid, 0 `PROVIDER_ERROR` | 26.41s | 7,067 | 3 |
| `stateful` | 9.2% pure (18.5% w/ autofix) | **100.0% (5/5)** | 5 valid, 1 `PROVIDER_ERROR` | 17.18s | 6,753 | 1 |

**Outcome:** `glm-4.7-flash` on Z.AI achieved **100.0%** across all evaluated discriminating benchmarks—including solving `stateful` (`100.0%`, trajectory `57571bfc`) without deterministic AST fallback (`ENABLE_STATEFUL_AUTOFIX=0`), confirming that the remaining `stateful` gap on local 3B/7B models was model reasoning capacity rather than a harness defect.

---

## M6.6.1 Post-Edit `pytest` Recovery Against Baseline Source

Archived in `benchlogs/m6.6.1_post_edit_autofix.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, `215/215` unit tests passing):

**Change Evaluated:**
- Snapshotted pre-edit implementation files (`baseline_sources`) during repair bootstrap and triggered `try_deterministic_stale_cursor` against `baseline_sources[target]` when `ENABLE_STATEFUL_AUTOFIX=1` and post-edit `pytest` still fails (recovering cases like `f01f38b2` where a model patch passed syntax checks without triggering `edit_rejected`).

| Configuration | Marginal Sweep (Seeds 1–5) | Cumulative `stateful` Pass Rate | Attribution Breakdown | Status |
| :--- | :--- | :--- | :--- | :--- |
| `ENABLE_STATEFUL_AUTOFIX=0` (default) | 1/5 (20.0% pure-model) | 9.2% (6/65) | `pure-model: 6` | Pure Model |
| `ENABLE_STATEFUL_AUTOFIX=1` (opt-in recovery) | **5/5 (100.0%)** | **18.5% (12/65)** | `pure-model: 6 (9.2%)`, `deterministic_fix: 6` | **Discriminating** |

**Outcome:** Eliminated the remaining post-edit `pytest` failure loophole (`5/5` marginal pass rate under `ENABLE_STATEFUL_AUTOFIX=1`), raising cumulative `stateful` pass rate to **18.5%** (`12/65`) while preserving clean attribution between pure-model passes (`6`) and deterministic stale-cursor recoveries (`6`).

---

## M6.6 Indentation-Aware `patch_file` & Gated Stale-Cursor Recovery

Archived in `benchlogs/m6.6_reindent_and_autofix.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, `214/214` unit tests passing):

**Changes Evaluated:**
- Added `reindent_replacement` in `tools/file_tools.py` so continuation lines in mid-function `patch_file` replacements inherit the matched line's leading indentation instead of failing syntax validation at column 0.
- Added sibling `test_*.py` block detection in `patch_file` so copying a test snippet into an implementation file returns an explicit file-mismatch hint.
- Added gated AST-based stale-cursor recovery (`ENABLE_STATEFUL_AUTOFIX`, off by default) on `edit_rejected` and extended `benchmarks/runner.py` + `benchmarks/report.py` to separate `pure-model` passes from `deterministic_fix` passes.

| Benchmark | Valid Runs | Passes | Pass Rate | Attribution | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `single_file` | 38 | **38** | **100.0%** | pure-model: 38 | 1 | Ceiling |
| `multifile_2` | 54 | **27** | **50.0%** | pure-model: 27 | 21 | Discriminating |
| `multifile_3` | 45 | **32** | **71.1%** | pure-model: 32 | 19 | Discriminating |
| `twohop` | 28 | **17** | **60.7%** | pure-model: 17 | 5 | Discriminating |
| `stateful` | 60 | **7** | **11.7%** | pure-model: 6 (10.0%), `deterministic_fix`: 1 | 13 | **Discriminating** |

**Outcome:** `stateful` crossed the 10% threshold into **Discriminating** status (`11.7%` cumulative across 60 valid runs; `10.0%` pure-model across `6` pure-model passes + `1` `deterministic_fix` pass). Mid-method indentation rejections (`86ed5aa8`) were eliminated, and `benchmarks/report.py` now tracks pure-model vs. deterministic-fallback pass attribution automatically.

---

## M6.5.1 Stateful Token-Cap & Prompt-Preservation Evaluation

Archived in `benchlogs/m6.5.1_stateful_neutral.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`):

| Benchmark | Pre-M6.5.1 Cumulative | Post-M6.5.1 Cumulative | Marginal M6.5.1 Batch | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `stateful` | 8.9% (4/45) | **8.0%** (4/50) | **0.0%** (0/5 PASS: `c85f1005` ×2, `6a8c9722` ×3) | 11 | Active |
| `single_file` | 100.0% (34/34) | **100.0%** (36/36) | 2/2 (100.0%) | 1 | Ceiling |
| `multifile_2` | 50.0% (27/54) | **50.0%** (27/54) | — | 21 | Discriminating |
| `multifile_3` | 71.1% (32/45) | **71.1%** (32/45) | — | 19 | Discriminating |
| `twohop` | 60.7% (17/28) | **60.7%** (17/28) | — | 5 | Discriminating |

**Outcome:** **Neutral.** The `REPAIR_MAX_TOKENS=1024` adjustment produced `0/5` passes in the evaluation sweep (`c85f1005` ×2, `6a8c9722` ×3). Aggregate `stateful` pass rate remains non-zero at **8.0%** (`4/50` valid runs) from the M6.5 live state-trace and invariant-preservation work, but no uplift can be attributed to the M6.5.1 token-cap adjustment.

---

## M6.5 Live State-Transition Execution Trace Evaluation

Archived in `benchlogs/m6.5_live_stateful_trace.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`):

**Changes Evaluated:**
- Extended `tools/trace_eval.py` (`PYTEST_RUNNER`) to capture post-call instance attribute snapshots (`-> ret [ClassName(attr=val)]`) across sequential method calls.
- Wired live sequential object-state tracing (`trace_failing_call`) and existing replenishment-line preservation (`Existing state-replenishment lines`) directly into `build_stateful_diagnosis(...)` and the repair bootstrap / rewrite fallback loop.

| Benchmark | Post-M6.4 Baseline | Post-M6.5 Cumulative | Marginal M6.5 Batch | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `stateful` | 0.0% (0/33, Floor) | **2.6%** (1/38) | **20.0%** (1/5 PASS) | 8 (`86ed5aa8` ×4, `b002e99a` ×1) | **Active** |
| `single_file` | 100.0% (27/27) | **100.0%** (30/30) | 3/3 (100.0%) | 1 | Ceiling |
| `multifile_2` | 50.0% (27/54) | **50.0%** (27/54) | — | 21 | Discriminating |
| `multifile_3` | 71.1% (32/45) | **71.1%** (32/45) | — | 19 | Discriminating |
| `twohop` | 60.7% (17/28) | **60.7%** (17/28) | — | 5 | Discriminating |

**Outcome:** First non-zero pass rate on `stateful` (`1/5` PASS, `20.0%` marginal; benchmark promoted from `floor` to `active`), while the remaining 4 runs converged onto a single deterministic failure trajectory (`86ed5aa8` ×4) with zero regressions across `single_file`, `multifile_2`, `multifile_3`, or `twohop`.

---

## M6.4 Stateful Trace & Rewrite-Preservation Checkpoint

Archived in `benchlogs/m6_4_final_snapshot.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`, `209/209` unit tests passing):

| Benchmark | Pass Rate | Valid Runs | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- |
| `single_file` | **100.0%** | 25 | 1 | Ceiling |
| `multifile_2` | **50.0%** | 54 | 21 | Discriminating |
| `multifile_3` | **71.1%** | 45 | 19 | Discriminating |
| `twohop` | **60.7%** | 28 | 5 | Discriminating |
| `stateful` | **0.0%** | 28 | 6 (`929e2b8a` ×13) | Floor |

**Key Diagnostic Finding:**
- Stateful diagnosis successfully shifted the dominant trajectory (`929e2b8a`, 13 runs) away from cooldown hallucinations toward preserving `self.tokens -= amount` and adding `self.last_ts = now`, but `qwen2.5-coder:3b` overfits to the newly injected invariants and drops the pre-existing replenishment and capacity clamping (`elapsed = max(0.0, now - self.last_ts)` and `self.tokens = min(float(self.capacity), ...)`).
- **M6.5 Direction:** Instead of adding another heuristic detector, execute the failing stateful call sequence against the live class (`TokenBucket` / stateful object) to render a concrete step-by-step state-transition trace (pre-state → replenishment → post-state per call) analogous to how arithmetic bound-input tracing unlocked `multifile_2` and `multifile_3`.

---

## M6.3 Stateful Diagnosis Evaluation

Archived in `benchlogs/m6.3_stateful_diagnosis.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`):

**Changes Evaluated:**
- Added `build_stateful_diagnosis(...)` with AST tracking for stale timestamp/cursor updates (`now - self.last_ts` without `self.last_ts = now`) and explicit resource deduction checks (`self.tokens -= amount` / `self.tokens = self.tokens - amount` distinguished from replenishment writes).
- Wired stateful invariant diagnosis into both `build_function_prompt(...)` and the multi-target repair bootstrap block.

| Benchmark | Pre-Stateful Baseline | Post-M6.3 Stateful | Delta | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `multifile_2` | 47.1% (24/51) | **49.1%** (26/53) | **+2.0 pp** | 21 | Discriminating |
| `multifile_3` | 71.4% (30/42) | **70.5%** (31/44) | **-0.9 pp** | 18 | Discriminating |
| `twohop` | 60.0% (15/25) | **63.0%** (17/27) | **+3.0 pp** | 5 | Discriminating |
| `single_file` | 100.0% (18/18) | **100.0%** (21/21) | **0.0 pp** | 1 | Ceiling |
| `stateful` | 0.0% (0/3) | **0.0%** (0/23, 0/5 post-`25fd0c3`) | **0.0 pp** | 6 (`929e2b8a` ×4, `04ce543a` ×1) | Floor |

**Observation:** Stateful diagnostics produced zero regressions on calibrated arithmetic and target-selection benchmarks (`multifile_2` 49.1%, `multifile_3` 70.5%, `twohop` 63.0%, `single_file` 100.0%), while `stateful` (`0/23` across `6` trajectories) is now confirmed as a floor benchmark (state-transition reasoning remains an unsolved capability area) requiring deeper trace/invariant inspection before adding further rules.

---

## M6.3 Numeric Diagnosis Evaluation

Archived in `benchlogs/m6.3_post_numeric_diagnosis.txt` (`qwen2.5-coder:3b`, `ENABLE_REPAIR_PLAN=0`):

**Changes Evaluated:**
- Refactored `build_percentage_diagnosis` into modular, pluggable AST + assertion detectors in `build_numeric_diagnosis` (`_detect_decimal_div_100`, `_detect_decimal_mul_100`, `_detect_undivided_pct`, `_detect_sign_inversion`, `_detect_div_100_note`).
- Extended repair bootstrap diagnosis to emit per-module `READ-ONLY ARITHMETIC DIAGNOSIS` blocks across all ranked failing implementation targets rather than only the single primary `pick_target` function.

| Benchmark | M6.2 Baseline | Post-M6.3 Cumulative | Delta | Marginal M6.3 Batch | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `multifile_2` | 44.9% (22/49) | **47.1%** (24/51) | **+2.2 pp** | 2/2 (100.0%) | 21 (+1) | Discriminating |
| `multifile_3` | 70.3% (26/37) | **71.4%** (30/42) | **+1.1 pp** | 4/5 (80.0%) | 17 (+1) | Discriminating |
| `twohop` | 62.5% (15/24) | **60.0%** (15/25) | **-2.5 pp** | 0/1 (0.0%) | 5 (+0) | Discriminating |
| `single_file` | 100.0% (17/17) | **100.0%** (18/18) | **0.0 pp** | 1/1 (100.0%) | 1 (+0) | Ceiling |
| `stateful` | 0.0% (0/3) | **0.0%** (0/3) | — | — | 2 | Active (needs calibration) |

**Decision:** Promoted modular `build_numeric_diagnosis` + multi-target bootstrap diagnosis into the default repair workflow (`ENABLE_REPAIR_PLAN=0`). Both multi-file benchmarks improved (`+2.2 pp` on `multifile_2`, `+1.1 pp` on `multifile_3`, with `80%–100%` marginal pass rates and minimal trajectory drift), while `twohop` remained within the `±5 pp` stability band and `single_file` held at 100%.

---

## M6.2 Prompt Attribution Study

Archived in `benchlogs/m6.2_attribution_report.txt` (`qwen2.5-coder:3b`, commit `f8a18c9`):

**Variables Tested:**
- **Arithmetic / Semantic Diagnosis (`build_percentage_diagnosis` + `diagnostic_fn_src`)**
- **Repair Plan Prompt Injection (`ENABLE_REPAIR_PLAN=0` vs. `ENABLE_REPAIR_PLAN=1`)**

| Benchmark | Pre-M6.2 Baseline | Arm A: Diagnosis Only (`ENABLE_REPAIR_PLAN=0`) | Arm B: Diagnosis + Plan (`ENABLE_REPAIR_PLAN=1`) |
| :--- | :--- | :--- | :--- |
| `multifile_2` | 13.3% (2/15, 9 trajectories) | **100.0% (4/4)** (`c66817fe` ×3, `f206812f` ×1) | 75.0% (3/4, 3 trajectories) |
| `multifile_3` | 53.8% (7/13, 4 trajectories) | **100.0% (4/4)** (`815b0859` ×3, `4bfb2c9b` ×1) | 75.0% (3/4, 4 trajectories) |

**Conclusion:** Explicit arithmetic/semantic diagnosis drove the jump to 100% pass rate across both multi-file benchmarks, whereas injecting additional `Repair Plan` prompt text into `qwen2.5-coder:3b` increased trajectory variance and reduced pass rates to 75%. `ENABLE_REPAIR_PLAN` remains `0` by default while `tools/repair_plan.py` remains active for bootstrap logging and per-run diagnostics (`results/diagnostics/`).

---

## M5.1 Calibration Baseline (M6 Before-State)

Archived in `benchlogs/m6_baseline_report.txt` (`qwen2.5-coder:3b`):

| Benchmark | Valid Runs | Passes | Pass Rate | Distinct Trajectories | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `single_file` | 7 | 7 | 100.0% | 1 | `ceiling` |
| `multifile_2` | 6 | 2 | 33.3% | 5 | `discriminating` (Primary M6 Evaluation) |
| `multifile_3` | 6 | 0 | 0.0% | 2 | `floor` |
| `stateful` | 3 | 0 | 0.0% | 2 | `active` (3 runs) |
| `twohop` | 1 | 1 | 100.0% | 0 | `active` (12/12 in pre-M5.1 sweep) |

Primary M6 Bottleneck Identified (`multifile_2`):

- Failing runs infer `discount_pct` as a decimal (`1 - discount_pct`) instead of percentage (`1 - discount_pct / 100`) and edit caller/callee out of dependency order without reading the unit test assertion contract (`test_apply_discount(200.0, 10.0) == 180.0`) first.

---

## Seeded Benchmark Runs

### 2-Hop Hidden-Dependency Benchmark (`benchmark-2hop`)

Measured A/B Sweep (`SEEDS="1 2 3"`, verified with `scripts/oracle_2hop.py`):

| Model | `REPO_GRAPH=0` | `REPO_GRAPH=1` | Oracle Verdict |
| :--- | :--- | :--- | :--- |
| `qwen2.5-coder:1.5b` | 3/3 PASS (avg 41.3s) | 3/3 PASS (avg 21.3s) | 6/6 `ORACLE PASS` |
| `qwen2.5-coder:3b` | 3/3 PASS (avg 37.0s) | 3/3 PASS (avg 30.3s) | 6/6 `ORACLE PASS` |

Key Mechanisms Validated:

- Sink-exception caller-first target routing in `pick_target()` (`KeyError`/`ValueError`/`TypeError` vs. callee-first `AssertionError`)
- 2-hop upstream lookup constraint extraction in `local_callee_context()` without exposing unimported function names
- Caller body preservation during multi-hop AST rewrite fallback and `dropped_imported_helper_error()` anti-hardcoding guard

---

## Model Evaluation

### qwen2.5:0.5b

Primary Role:

- Smoke testing
- Fast routing
- Lightweight decisions

Advantages:

- Low latency
- Low resource usage

Limitations:

- Limited repair capability
- Limited multi-file reasoning

---

### qwen2.5-coder:1.5b

Primary Role:

- Repository inspection
- Test diagnosis
- File editing

Advantages:

- Good speed-to-quality ratio
- Suitable for routine development tasks

---

### qwen2.5-coder:3b

Primary Role:

- Multifile reasoning
- Automated repair
- Benchmark execution

Advantages:

- Better repair quality
- Improved code understanding

---

### qwen2.5-coder:7b

Primary Role:

- Complex debugging
- Deep code analysis
- Advanced repair scenarios

Observed Notes:

- Highest reasoning capability tested
- Increased runtime and resource requirements
- `qwen2.5-coder:7b` (`5.1 GB` Q4_K_M on CPU in `7.6 GiB` WSL2 VM) is infeasible for multi-turn V6 sweeps: in `results/v7b_probe_20261209T100817Z` (`seed=1`, `snapshot_immutability_verified=True`), all 12 runs hit `APITimeoutError` at `llm_timeout=120s` (`0` prompt/completion tokens returned, ~361s per 3-attempt run even on `wrong_operator`) and are excluded as execution-invalid.

---

## Safety Validation

Verified Behaviors

- Preserve user modifications
- Preserve untracked files
- Avoid destructive git operations
- Require validation before completion

Restricted Operations

- git clean
- git reset
- forced checkout operations

---

## Future Benchmark Goals

- Issue-to-PR benchmark
- Cross-repository benchmark
- Long-running autonomy benchmark
- Repair success-rate tracking
- Time-to-fix measurement
- Model cost and latency comparison

### Attribution Caveat (`ENABLE_REPAIR_PLAN` vs. Numeric Diagnosis)

The arithmetic-only (`ENABLE_REPAIR_PLAN=0`) evaluation (`5/5` PASS on `multifile_2` and `multifile_3`) was conducted on a later commit (`8457812`) that already incorporated M6.3 numeric-diagnosis enhancements (`491221c`: decimal-rate scaling, sign-inversion detection, tax/fee arithmetic guidance) and assertion-binding fixes (`d5cbff9`). Therefore, those runs do not isolate the causal impact of `ENABLE_REPAIR_PLAN` and should be interpreted as confounded by concurrent diagnosis improvements.

**Planned Future Attribution Study (2×2 Factorial Design on a Single Fixed Commit):**
- **Config A:** `ENABLE_REPAIR_PLAN=0`, Numeric Diagnosis `ON`
- **Config B:** `ENABLE_REPAIR_PLAN=1`, Numeric Diagnosis `ON`
- **Config C:** `ENABLE_REPAIR_PLAN=0`, Numeric Diagnosis `OFF`
- **Config D:** `ENABLE_REPAIR_PLAN=1`, Numeric Diagnosis `OFF`
- Held constant: commit SHA, model (`qwen2.5-coder:3b`), seeds, timeout, and fixtures.

---

### M8 State-Model Hint Experiment (`unlocalized_stateful`, `glm-4.7-flash`, Seeds 1 / 3 / 5)

Controlled A/B matrix with `ENABLE_CASE_FIX_TEMPLATE=0`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, `LLM_TIMEOUT=180`, comparing Control (`ENABLE_STATE_MODEL_TEMPLATE=0`) vs. Hint-assisted (`ENABLE_STATE_MODEL_TEMPLATE=1`):

| Seed | Arm | Valid Outcome | Tests Passed | Markers | Duration | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Control (`0`) | *Invalid* (`PROVIDER_ERROR` / `TIMEOUT`) | `2` / `None` | `0` / `0` | `531.28s` / `600.71s` | Primary hit `APIConnectionError`; retry hit 600s wall-clock cap |
| 1 | Hint-assisted (`1`) | `FAIL` | `0/4` | `21` | `520.43s` | Trajectory `8c67bc40` |
| 3 | Control (`0`) | `FAIL` | `2/4` | `0` | `247.22s` | Trajectory `37c7a463` |
| 3 | Hint-assisted (`1`) | *Invalid* (`TIMEOUT` x2) | `None` / `None` | `15` / `8` | `600.42s` / `600.53s` | Slow Z.AI latency (`40–75s/turn`) |
| 5 | Control (`0`) | `FAIL` | `2/4` | `0` | `503.15s` | Trajectory `34431fbb` |
| 5 | Hint-assisted (`1`) | `FAIL` | **`3/4`** | `23` | `311.17s` | Trajectory `cfe7a29b`; aborted by Loop Guard at Turn 23 |

**Root-cause classification (`s5-on-retry`, `cfe7a29b`):**
- **Improved localization:** Immediately patched `storage.py::BucketStore.save` (`record.updated_at = float(now)`) on Turn 2 and clamped `elapsed = max(0.0, now - rec.last_ts)`.
- **Invariant enforcement failure:** Inverted `updated_at` vs. `last_ts` in `BucketStore.get_or_create` eviction (Turns 7–10) and rolled `rec.last_ts = float(now)` backward on out-of-order `now=8.0 < 10.0` (Turn 18), failing `test_backward_clock_skew_does_not_drain_tokens_or_isolate_tenants`.
- **M8.1 refinement:** Explicitly encodes `last_ts` monotonicity (`max(float(now), last_ts)`), advancement immediately after refill (before insufficient-balance rejection), and keeping `updated_at` as the idle-TTL timestamp.

#### M8.2 State-Model Guard Validation (`glm-4.7-flash`, `unlocalized_stateful`)

| Seed | Trajectory | Outcome | Oracle | Post-Tests | Runtime | LLM Turns | AST Rewrites | Guard Interventions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `078b0c9f` | **PASS** | **PASS** | `4/4` | `492.06s` | `10` | `0` | `0` |
| 3 | `f9d3538e` | **PASS** | **PASS** | `4/4` | `486.77s` | `8` | `0` | `0` |
| 5 | `1e22f8ab` | **PASS** | **PASS** | `4/4` | `61.58s` | `6` | `0` | `0` |

**Aggregate (Seeds 1, 3, 5):**
- `3/3` PASS (`3/3` Oracle PASS, `12/12` post-tests passing)
- `0` invalid runs, `0` retries required, `0` timeouts, `0` provider errors
- `0` AST rewrites (`rw=(False, False, False)`), `0` loop/stagnation guard interventions (`guard_event_lines=[]`)
- Treatment delivery verified in every trajectory (`marker_ok=true`, `marker_before_first_action=true`)

**Observed repair & conclusion:**
- Preserves `updated_at` as the storage activity/persistence timestamp (`if now is not None: record.updated_at = float(now)` in `BucketStore.save()`) and uses the strict TTL boundary (`(now - rec.updated_at) > self.idle_ttl`) without drifting into `last_ts`-based eviction.
- Enforces `last_ts` as a monotonic refill cursor (`max(float(now), rec.last_ts)`) advanced before insufficient-balance rejection, with clamped elapsed time (`max(0.0, now - rec.last_ts)`), capacity capping, and `save(tenant_id, rec, now=None)` on denied requests.
- Adding explicit state-model guardrails prevented the recurring `last_ts` cursor reinterpretation error observed in earlier M8 trajectories and yielded repeatable oracle-matching repairs across all validation seeds.

### M8.2 Ablation Study (`glm-4.7-flash` on `unlocalized_stateful`)

**Status:** Execution paused pending Z.AI quota/concurrency investigation (`9` controlled seeds collected across Cohort 2 [`2,4,6,7,8`] and Cohort 3 [`9–12`]; `36` primaries total, `26` execution-invalid)  
**Harness & Analyzer Commits:** `da8c384c` (outcome/provider-error preservation & recursive config parity) · `51a3f0eb` (`--execute` gate & non-clobbering provenance checkpoints) · `8e96d8a0` (`config_sha256` & `retry_policy` checkpoint provenance + orphaned-retry test) · `23be0645` (exclude invalid runs from `oracle_passes`) · `5f934d4b` (`main(argv)`, provider-error exponential backoff without retry, and consecutive provider-error circuit breaker `exit_code=3`; `23/23` unit tests passing)  
**Ambient Environment:** `LLM_TIMEOUT=180`, `ENABLE_CASE_FIX_TEMPLATE=0`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, wall-clock cap `timeout_s=600`

#### Provenance & Outcome Class Definitions
- **Pilot (`seeds = [1, 3, 5]`):** Hint on/off, validator uncontrolled (`ENABLE_CALL_SIGNATURE_GUARD` was unrecorded in pilot `run.json` and defaulted to `"1"` in `agent.py`). Excluded from controlled multi-arm comparisons.
- **`PASS` / `FAIL` (Completed Benchmark Outcomes, `invalid=False`):** Agent reached terminal completion or explicit task-loop exit without upstream provider/transport failures. `FAIL` is reserved strictly for completed benchmark runs that did not pass the post-test oracle.
- **`PROVIDER_ERROR` / `TIMEOUT` (Execution-Invalid Outcomes, `invalid=True`):** Upstream Z.AI API failures (`HTTP 429 RateLimitError`, `APITimeoutError`, `401 AuthenticationError`) or 600s wall-clock cap exhaustion. Preserved as distinct outcome classes rather than normalized away into `FAIL`.
- **Outcome vs. `oracle_passed` Edge Case (`guidance_only-s9-primary`):** Across all `79` JSON run records in `runs/`, `runs_rerun_provider_cells/`, and `runs_cohort3/`, `runs_cohort3/guidance_only-s9-primary.json` (`elapsed=430.4s`) is the sole run with `oracle_passed=True` and `outcome != "PASS"` (`outcome=PROVIDER_ERROR`, `invalid=True` after hitting `HTTP 429` post-edit). It is documented as **repair evidence observed, execution outcome invalid**—excluded from strict `PASS` primary counts and reported separately in oracle-endpoint sensitivity notes.
- **Reporting Views:**
  - **Raw Primary-Only (`*-primary.json`, primary report):** Reports strictly first-attempt outcomes across all planned seeds (`N=5` Cohort 2; `N=4` Cohort 3; `N=9` pooled).
  - **Effective-Seed (`select_effective_seed_runs()`):** Substitutes a valid `retry1` (`invalid=False`) when `primary` is `invalid=True` (Cohort 2 only; Cohort 3 ran with `retry_invalid_once=False`).
  - **Provider-Excluded & Symmetric All-Arm Exclusion (sensitivity views):** Because provider failures differ across arms (longer trajectories draw more API calls and `429` exposure), excluding provider-failed cells conditions on a post-treatment variable and is reported strictly as sensitivity alongside raw counts. Seeds `6` and `11` (`4/4` arms provider-failed) are treated symmetrically as uninformative.

#### Cohort 2 Controlled Set (`results/m8_2_ablation/runs/`, Seeds `2, 4, 6, 7, 8`)

| Arm | Flags (`TEMPLATE`, `GUARD`) | Raw Primary-Only `PASS` | Effective-Seed `PASS` | Sensitivity: Excl. Seed 6 (`PASS / 4`) | Execution-Invalid Primaries (`5` runs) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `control` | `0`, `0` | `0/5` | `0/5` | `0/4` | `4/5` (`s2, s4, s6, s7`; `s8` `FAIL`) |
| `guidance_only` | `1`, `0` | `1/5` (`s7`) | `1/5` (`s7`) | `1/4` | `3/5` (`s2, s4, s6`; `s7` `PASS`, `s8` `FAIL`) |
| `validator_only` | `0`, `1` | `0/5` | `0/5` | `0/4` | `4/5` (`s4, s6, s7, s8`; `s2` `FAIL`) |
| `combined` | `1`, `1` | `3/5` (`s4, s7, s8`) | `4/5` (`s2-retry1, s4, s7, s8`) | `3/4` (Primary) · `4/4` (Effective) | `2/5` (`s2, s6`; `s4, s7, s8` `PASS`) |

*Note: Under Effective-Seed rules, `combined-s2-retry1` (`PASS`) and `control-s7-retry1` (`FAIL`) replace their invalid primaries. Original 20 Cohort 2 primaries remain unmodified (`sha256sum` verified).*

#### Isolated Seed 6 Rerun Batch (`results/m8_2_ablation/runs_rerun_provider_cells/`)
- **Config & Checkpoints:** Archived `config_no_retry.json` (`sha256=a82eef74dbb3822d179637a59634ea1db5fed1c87ff80d5f9333b851b15c9e8e`, `retry_invalid_once=False`, `interleave=True`); `checkpoint_pre_execution_20261202T061702030706Z.json` and `checkpoint_post_execution_20261202T065609749749Z.json` (`exit_code=0`, `git_changed=False`).
- **Results & Disposition:** `control-s6`, `guidance_only-s6`, `validator_only-s6`, and `combined-s6` all ended in `PROVIDER_ERROR` (`HTTP 429 RateLimitError`, `invalid=True`; `0/4` completed). No arm completed Seed 6 in three draws; first `429` onset varied widely across turns `2, 3, 10, 10` over normal `13–19` turn trajectories, indicating the available evidence is more consistent with **provider-window instability** than with a seed-specific trajectory property (though a seed-specific effect cannot be ruled out). Marked execution-invalid (`uninformative`).
- **Token & Latency Forensics (`results/m8_2_ablation/cohort3_and_seed6_forensics.json`, 20 hash-linked runs):** `PROVIDER_ERROR` runs averaged **fewer calls** (`11.3` vs. `11.5`) and **20% fewer total tokens** (`51,868` vs. `64,852`) than `PASS` runs, yet exhibited **2.2× higher LLM latency** (`509.3s` vs. `229.3s`) and **5× slower per-1k-token latency** (`18.06s/1k tok` vs. `3.58s/1k tok`), with `HTTP 429` striking on Turns `1–3` in `8/14` runs—confirming upstream provider congestion/throttling rather than trajectory token bloat.

#### Cohort 3 Set (`results/m8_2_ablation/runs_cohort3/`, Seeds `9, 10, 11, 12` — `16` Primaries, Mostly Provider Noise)
- **Config & Checkpoints:** Archived `config_no_retry.json` (`sha256=a82eef74dbb3822d179637a59634ea1db5fed1c87ff80d5f9333b851b15c9e8e`, `retry_invalid_once=False`, `interleave=True`); Batch 1 (`s9`, `checkpoint_post_execution_20261202T081044594943Z.json`) and Batch 2 (`s10–s12`, `checkpoint_post_execution_20261202T101955083343Z.json`) both exited `0` with `git_changed=False`. Analyzer summary saved to `results/m8_2_ablation/cohort3_summary.json`.
- **Outcome Breakdown (`16` primaries: `10` `PROVIDER_ERROR`, `3` plain `TIMEOUT`, `3` completed runs):**
  - `control`: `0/4` `PASS` (`s12` `FAIL` [513.0s, 2/4 tests]; `s9, s10, s11` `PROVIDER_ERROR` [429])
  - `guidance_only`: `1/4` strict `PASS` (`s12` `PASS` [285.9s]; `s9` `PROVIDER_ERROR` [429, `oracle_passed=True` before loop abort, kept `invalid=True` — `2/4` under oracle-endpoint sensitivity]; `s10` plain `TIMEOUT` [600.6s]; `s11` `PROVIDER_ERROR` [429])
  - `validator_only`: `0/4` `PASS` (`s10` plain `TIMEOUT` [600.5s]; `s9, s11, s12` `PROVIDER_ERROR` [429])
  - `combined`: `1/4` `PASS` (`s9` `PASS` [213.2s]; `s10, s11` `PROVIDER_ERROR` [429]; `s12` plain `TIMEOUT` [600.5s])
- **Disposition:** Seed 11 failed across all four arms (`4/4` `PROVIDER_ERROR`) and is treated symmetrically with Seed 6 as uninformative.

#### Pooled Controlled Summary (`Cohort 2 [2,4,6,7,8]` + `Cohort 3 [9,10,11,12]`, `N=9` Seeds, Pilot Excluded)

| Arm | Raw Primary `PASS` (`N=9`) | Sensitivity: Recorded `PROVIDER_ERROR` Excl. | Sensitivity: Excl. Uninformative Seeds `6 & 11` (`N=7`) | Execution-Invalid Primaries (`N=9`) |
| :--- | ---: | ---: | ---: | :--- |
| `control` | `0/9` | `0/6` | `0/7` | `7/9` (`3` recorded `PROVIDER_ERROR`, `4` `TIMEOUT`; `2` `FAIL`) |
| `guidance_only` | `2/9` (`s7, s12`) | `2/7` | `2/7` | `6/9` (`2` recorded `PROVIDER_ERROR` [incl. `s9` `oracle=True`], `4` `TIMEOUT`; `1` `FAIL`) |
| `validator_only` | `0/9` | `0/6` | `0/7` | `8/9` (`3` recorded `PROVIDER_ERROR`, `5` `TIMEOUT`; `1` `FAIL`) |
| `combined` | `4/9` (`s4, s7, s8, s9`) | `4/7` | `4/7` | `5/9` (`2` recorded `PROVIDER_ERROR`, `3` `TIMEOUT`; `0` `FAIL`) |

*Note on Cohort 2 legacy labels: In pre-`da8c384c` Cohort 2 records (`runs/`), Seed 6 cells were logged as `outcome=TIMEOUT` before the isolated Seed 6 rerun confirmed `4/4` `HTTP 429` (`PROVIDER_ERROR`). Under the symmetric all-arm exclusion rule (`Seeds 6 & 11` excluded), `combined` is `4/7` vs. `control` `0/7`.*

#### Evidentiary Synthesis & Statistical Power
- **Directional signal, not conclusive:** Comparing `combined` (`4/9`) vs. `control` (`0/9`) yields two-sided Fisher exact $p pprox 0.082$ (one-sided $p pprox 0.041$), and `4/7` vs. `0/7` excluding uninformative Seeds 6 and 11 yields two-sided Fisher $p pprox 0.070$ (one-sided $p pprox 0.035$). Comparing `combined` (`4/9`) vs. `guidance_only` (`2/9`) yields two-sided Fisher $p pprox 0.62$ (no statistical separation at `N=9`).
- **Direct Endpoint Probe (`2026-12-03T05:08:25Z`, `https://api.z.ai/api/paas/v4/chat/completions`):** An isolated single-request `max_tokens=16` probe immediately returned `HTTP 429` (`8.29s`) with `{"code": "1305", "message": "The service may be temporarily overloaded, please try again later"}` and no `X-RateLimit-*` or `Retry-After` headers—confirming upstream `glm-4.7-flash` capacity saturation rather than client-side RPM or context exhaustion.
- **Next prerequisite:** Keep M8.2 cloud execution paused until `api.z.ai` passes a 3-call pre-flight probe (`200 OK`, `<5s` latency, zero `code: 1305` responses) or evaluate on an alternative model/endpoint.

### Milestone V4 — Autonomous GitHub Repair Service Verification (`2026-12-03` – `2026-12-04`)


#### Measured End-to-End & Unit Verification
- **Docker Compose End-to-End Repair Run (`job_id=gh-25f21a65db-2fd4380c`, `2026-12-03`):**
  - **Target & Model:** Local git repository (`/tmp/demo_failing_repo`, `head_sha=25f21a65db4163eeb6f2d06aa261c9cae66f2a42`, failing `test_calculator.py::test_add` with `AssertionError`, `failure_signature_hash=079ed7b94c207862`) executed via containerized Celery worker against host Ollama (`qwen2.5-coder:1.5b`).
  - **Measured Outcome:** `status=PASS`, `invalid=false`, `turn_count=2`, `llm_calls=2`, `total_tokens=2547` (`2455` prompt / `92` completion), `latency_ms_total=87327`, `elapsed_s=110.98`, verified `181`-byte patch (`diff_sha256=96fb3d6026f825c3550f5531b919a5c2c5d5f637b4b1006ade848c30d5428c0c`) persisted across `repair_jobs`, `repair_attempts`, `repair_artifacts`, `repair_telemetry`, and `repair_memory`.
- **Service, GitHub App, PR Automation & Repair Memory Unit Suite (`2026-12-04`):** `35/35` passing tests across `tests/test_github_app.py`, `tests/test_github_repair.py`, `tests/test_github_service.py`, and `tests/test_repair_memory.py`.
- **End-to-End Webhook -> Worker -> `repair_skill` -> `repair_memory` Run (`job_id=gh-4b661e72bd-909beb9b`, `2026-12-04`):**
  - **Target & Model:** `/tmp/demo_failing_repo` (`head_sha=4b661e72bde3785d9adbb15d818aeb3df8e33ce6`, `workflow_run_id=200013`, `failure_signature_hash=079ed7b94c207862`) dispatched via signed `POST /webhooks/github` to Celery worker (`repair_skill.run_repair`) against host Ollama (`qwen2.5-coder:1.5b`).
  - **Measured Outcome:** `status=PASS`, `invalid=false`, `repair_memory_hits=1`, `turn_count=7`, `llm_calls=7`, `total_tokens=12236` (`11845` prompt / `391` completion), `latency_ms_total=143083`, `elapsed_s=168.812`, `diff_sha256=96fb3d6026f825c3550f5531b919a5c2c5d5f637b4b1006ade848c30d5428c0c`.
- **V6 Controlled Repair-Memory A/B Pilot (`batch_id=20261204T022222Z`, `2026-12-04`):**
  - **Config & Scope:** `config_sha256=faba2023e2dccc10448aa9db6ef655b6b1b259baaf24bd03c310cb5a31c6ee3f`, `model=qwen2.5-coder:1.5b`, `fixtures=[wrong_operator, attribute_typo]`, `seeds=[1, 2]` (`8` total runs, `8` valid runs, `0` invalid runs).
  - **Measured Results:**
    - `unassisted` (`n=4` valid): `2 PASS / 2 FAIL` (`valid_pass_rate=0.50`), `memory_hits=0`, `avg_llm_calls=3.50`, `avg_total_tokens=5696.0`, `avg_elapsed_s=59.379` (`attribute_typo`: `2/2 PASS` in `2` calls / `~2916` tokens; `wrong_operator`: `0/2 PASS` in `4–6` calls).
    - `memory_assisted` (`n=4` valid): `2 PASS / 2 FAIL` (`valid_pass_rate=0.50`), `memory_hits=2`, `avg_llm_calls=3.00`, `avg_total_tokens=4329.0`, `avg_elapsed_s=35.002` (`attribute_typo`: `2/2 PASS` with `hits=0`; `wrong_operator`: `0/2 PASS` with `hits=1`, reducing `s=1` calls from `6` to `4` and tokens from `11652` to `5724`).
- **V6 Multi-Fixture Repair-Memory A/B Batch (`batch_id=20261204T024605Z`, `2026-12-04`):**
  - **Config & Scope:** `config_sha256=9b7b44c4a1af392bad278684f5872cec663ea7259bde42d890732b151bfc4255`, `model=qwen2.5-coder:1.5b`, `fixtures=[wrong_operator, off_by_one, missing_return, attribute_typo]`, `seeds=[1, 2, 3]` (`24` total runs: `15` valid runs, `9` invalid runs).
  - **Measured Results:**
    - `unassisted` (`7/12` valid, `5` invalid): `5 PASS / 2 FAIL` (`valid_pass_rate=0.7143`, `raw_pass_rate=0.4167`), `memory_hits=0`, `avg_llm_calls_valid=4.86`, `avg_total_tokens_valid=9883.6`, `avg_elapsed_s_valid=102.371`.
    - `memory_assisted` (`8/12` valid, `4` invalid): `3 PASS / 5 FAIL` (`valid_pass_rate=0.3750`, `raw_pass_rate=0.2500`), `memory_hits=9`, `avg_llm_calls_valid=3.75`, `avg_total_tokens_valid=6803.5`, `avg_elapsed_s_valid=86.167`.
  - **Interpretation:** Memory retrieval actively fired (`9` hits) and reduced valid-run calls (`-22.8%`), tokens (`-31.2%`), and elapsed time (`-15.8%`), while valid pass rate was lower (`37.5%` vs. `71.4%`) across the `15` valid runs; per-fixture hit-tier and invalid-run causes require decomposition before drawing causal conclusions.
- **V4.10 Live GitHub Repository PR Trial (`job_id=gh-8099908fcb-c543639a`, `2026-12-04`):**
  - **Scope & Provenance:** `repo=mathewgomas/autogpt-repair-sandbox`, `head_sha=8099908fcbb66d020091e6dd26dfad6ae79443b8`, `config_sha256=a2b9e26168a060408e820923d90abd933aced409a389fde0fcb7da915bd31dab`, `diff_sha256=1a385376d447f60406f7c8723c920c647911349344cfbe3a0472d5131ad0e401`, `trajectory_hash=eb928e863f199297`.
  - **Measured Result:** `status=PASS` (`invalid=false`), `model=qwen2.5-coder:1.5b`, `llm_calls=2`, `total_tokens=3370`, `elapsed_s=58.471`, branch `fix/repair-gh-8099908fcb-c543639a` pushed and PR `#1` opened at `https://github.com/mathewgomas/autogpt-repair-sandbox/pull/1`.
- **V9 Stability & Memory Pilot (`batch_id=20261204T083254Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `config_sha256=ce628aa03ecee0eebb456af66641345d186bdfcae18d6d8bacbd8fcc17f84b24`, `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512` (`512 MiB` prompt cache cap), `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[wrong_operator, off_by_one, missing_return, attribute_typo]`, `seed=1` (`8` total runs: `8` valid, `0` invalid).
  - **Measured Results:**
    - `unassisted` (`4/4` valid, `0` invalid): `2 PASS / 2 FAIL` (`valid_pass_rate=0.50`, `raw_pass_rate=0.50`), `memory_hits=0`, `avg_llm_calls_valid=5.75`, `avg_total_tokens_valid=12292.8`, `avg_elapsed_s_valid=120.611`.
    - `memory_assisted` (`4/4` valid, `0` invalid): `1 PASS / 3 FAIL` (`valid_pass_rate=0.25`, `raw_pass_rate=0.25`), `memory_hits=1`, `avg_llm_calls_valid=7.50`, `avg_total_tokens_valid=18311.8`, `avg_elapsed_s_valid=174.073`.
  - **Interpretation:** Capping `llama-server` prompt cache at `512 MiB` eliminated host swap stalls (`0` invalid runs vs. `4.44 GiB` RSS / `1.3 GiB` swap prior). Only `1/4` memory-assisted runs triggered a `repair_memory` hit (`3/4` misses), so this batch validates runtime stability rather than causal memory effectiveness.
- **V9 24-Run 3-Seed Stability & Memory Ablation (`batch_id=20261204T085736Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `config_sha256=f2536a3f71bc24a7c1baa1352a63f706eeba98d832791500a0e02a4d3039a016`, `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512` (`512 MiB` prompt cache cap; `llama-server` RSS `1.70 GiB`, `4.6 GiB` host RAM available), `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[wrong_operator, off_by_one, missing_return, attribute_typo]`, `seeds=[1, 2, 3]` (`24` total runs: `24` valid, `0` invalid).
  - **Measured Results:**
    - `unassisted` (`12/12` valid, `0` invalid): `6 PASS / 6 FAIL` (`valid_pass_rate=0.5000`, `raw_pass_rate=0.5000`), `memory_hits=0`, `avg_llm_calls_valid=5.42`, `avg_total_tokens_valid=11495.1`, `avg_elapsed_s_valid=107.378`.
    - `memory_assisted` (`12/12` valid, `0` invalid): `7 PASS / 5 FAIL` (`valid_pass_rate=0.5833`, `raw_pass_rate=0.5833`), `memory_hits=3`, `avg_llm_calls_valid=5.17`, `avg_total_tokens_valid=10823.4`, `avg_elapsed_s_valid=101.279`.
  - **Interpretation:** With `LLAMA_ARG_CACHE_RAM=512`, all `24` runs completed without swap stalls (`invalid_runs=0`). `memory_assisted` achieved a `+8.33 pp` higher pass rate (`58.33%` vs. `50.00%`) and lower average calls (`-4.6%`), tokens (`-5.8%`), and runtime (`-5.7%`), driven by the `3` Tier-1 hits (`9/12` runs were unseeded misses).
- **V10 3-Stage Repair State Graph Ablation (`batch_id=20261204T095154Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `config_sha256=88b9e20721489077bbe1f603d1005291a542cdc3fdee2a3f30d06a2c29317b94` (`ENABLE_REPAIR_STATE_GRAPH=1`, `repair_skill/state_graph.py` 3-stage `localize -> generate -> verify` with fallback), `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512`, `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[off_by_one, missing_return]`, `seeds=[1, 2, 3]` (`12` total runs: `12` valid, `0` invalid).
  - **Measured Results:**
    - `unassisted` (`6/6` valid, `0` invalid): `5 PASS / 1 FAIL` (`valid_pass_rate=0.8333`, `raw_pass_rate=0.8333`), `memory_hits=0`, `avg_llm_calls_valid=5.33`, `avg_total_tokens_valid=7884.5`, `avg_elapsed_s_valid=71.004`.
    - `memory_assisted` (`6/6` valid, `0` invalid): `5 PASS / 1 FAIL` (`valid_pass_rate=0.8333`, `raw_pass_rate=0.8333`), `memory_hits=0`, `avg_llm_calls_valid=4.50`, `avg_total_tokens_valid=6036.3`, `avg_elapsed_s_valid=51.395`.
  - **Interpretation:** Separating deterministic AST fault localization from bounded single-function patch generation and verification lifted combined pass rate on `off_by_one` and `missing_return` from `8.33%` (`1/12` in `20261204T085736Z`) to `83.33%` (`10/12`) with zero invalid runs.
- **V10.1 `off_by_one` State-Graph Retry Escalation Ablation (`batch_id=20261204T101128Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `config_sha256=33c176b7a305bfd38bf4977d2d7d9b3477086a2c29317b94` (`ENABLE_REPAIR_STATE_GRAPH=1` with retry temperature escalation `0.0 -> 0.22 -> 0.44` and `no_diff` guidance), `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512`, `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[off_by_one]`, `seeds=[1, 2, 3]` (`6` total runs: `6` valid, `0` invalid).
  - **Measured Results:**
    - `unassisted` (`3/3` valid, `0` invalid): `2 PASS / 1 FAIL` (`valid_pass_rate=0.6667`, `raw_pass_rate=0.6667`), `memory_hits=0`, `avg_llm_calls_valid=9.67`, `avg_total_tokens_valid=16651.7`, `avg_elapsed_s_valid=153.497`.
    - `memory_assisted` (`3/3` valid, `0` invalid): `3 PASS / 0 FAIL` (`valid_pass_rate=1.0000`, `raw_pass_rate=1.0000`), `memory_hits=0`, `avg_llm_calls_valid=10.00`, `avg_total_tokens_valid=16003.0`, `avg_elapsed_s_valid=147.558`.
  - **Interpretation:** Combined `off_by_one` pass rate rose from `16.67%` (`1/6` in `20261204T085736Z`) to `83.33%` (`5/6`) with zero invalid runs; all 6 `memory_enabled` runs were `memory_hit=0` misses (no seeded `off_by_one` memory entry).
- **V11 Controlled Retrieval-Coverage Ablation (`batch_id=20261204T104426Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `config_sha256=f2536a3f71bc24a7c1baa1352a63f706eeba98d832791500a0e02a4d3039a016` (`ENABLE_REPAIR_STATE_GRAPH=1`, `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512`, `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[wrong_operator, off_by_one, missing_return, attribute_typo]`, `seeds=[1, 2, 3]`, `24` paired runs: `24` valid, `0` invalid; seeded `repair_memory` signatures `off_by_one=4326d70822f9d2a9` and `missing_return=9e78e8c231ec0441` alongside existing `wrong_operator`, with `attribute_typo` left unseeded as a `memory_enabled_no_hit` control).
  - **Measured Results:**
    - `unassisted` (`12/12` valid, `0` invalid): `10 PASS / 2 FAIL` (`valid_pass_rate=0.8333`, `raw_pass_rate=0.8333`), `memory_hits=0`, `avg_llm_calls_valid=3.25`, `avg_total_tokens_valid=4686.6`, `avg_elapsed_s_valid=44.092`.
    - `memory_assisted` (`12/12` valid, `0` invalid): `12 PASS / 0 FAIL` (`valid_pass_rate=1.0000`, `raw_pass_rate=1.0000`), `memory_hits=9` (`memory_hit_rate=0.7500`), `avg_llm_calls_valid=1.00`, `avg_total_tokens_valid=427.4`, `avg_elapsed_s_valid=3.922`.
  - **Interpretation:** Separates `memory_retrieved` (`9/9` hits across seeded fixtures) from `memory_enabled_no_hit` (`3/3` negative-control runs on `attribute_typo`) under identical `ENABLE_REPAIR_STATE_GRAPH=1` runtime settings, showing single-call (`1.00`), sub-500-token (`427.4`), sub-4s (`3.922s`) resolution when prior verified patches are retrieved.
- **V12 Within-Fixture 3-Condition Causal Memory Ablation (`batch_id=20261204T105814Z`, `2026-12-04`):**
  - **Config & Runtime Environment:** `ENABLE_REPAIR_STATE_GRAPH=1`, `model=qwen2.5-coder:1.5b`, `LLAMA_ARG_CACHE_RAM=512`, `OLLAMA_KEEP_ALIVE=24h`, `LLM_TIMEOUT=120`, `fixtures=[wrong_operator, off_by_one]`, `seeds=[1, 2, 3]` across 3 isolated store states (`18` valid runs, `0` invalid): (1) `memory_disabled` (`enable_repair_memory=False`), (2) `memory_enabled_empty_store` (`TRUNCATE TABLE repair_memory RESTART IDENTITY`, `0` rows), and (3) `memory_enabled_seeded` (seeded exclusively with `seed-v12-wrong_operator` `id=1` and `seed-v12-off_by_one` `id=2`).
  - **Measured Results (`off_by_one`, `3` seeds per condition):**
    - `memory_disabled`: `0/3 PASS` (`0.0000`), `avg_llm_calls=10.67`, `avg_total_tokens=19882.3`, `avg_elapsed_s=197.87` (`100%` fell back to `state_graph_fallback`).
    - `memory_enabled_empty_store` (`hits=0`, `ids=[]`): `1/3 PASS` (`0.3333`), `avg_llm_calls=9.33`, `avg_total_tokens=15439.0`, `avg_elapsed_s=141.17` (`100%` fell back to `state_graph_fallback`).
    - `memory_enabled_seeded` (`hits=1`, `matched_job_ids=['seed-v12-off_by_one']`): `3/3 PASS` (`1.0000`), `avg_llm_calls=1.00`, `avg_total_tokens=506.0`, `avg_elapsed_s=3.37` (`100%` solved directly in `state_graph` on call 1).
  - **Measured Results (`wrong_operator`, `3` seeds per condition):**
    - `memory_disabled` & `memory_enabled_empty_store`: `3/3 PASS` (`1.0000`), `avg_llm_calls=1.00`, `avg_total_tokens=273.0`, `avg_elapsed_s=2.6–4.2s`.
    - `memory_enabled_seeded` (`hits=1`, `matched_job_ids=['seed-v12-wrong_operator']`): `3/3 PASS` (`1.0000`), `avg_llm_calls=1.00`, `avg_total_tokens=361.0` (`+88` prompt tokens), `avg_elapsed_s=3.20`.
  - **Interpretation:** Proves within identical `(fixture, seed)` pairs against an isolated empty store that retrieved memory—not merely enabling the memory subsystem—eliminates `state_graph_fallback` on `off_by_one` (`0/3` and `1/3` -> `3/3`, `-96.7%` tokens vs. empty store), while adding only ~88 tokens of prompt overhead on already-1-call fixtures like `wrong_operator`.

### Smoke run 20261205T185544Z (n=1 per arm)

Both arms passed with 2 LLM calls; the memory-assisted arm recorded 1 memory hit. No infra stalls. Sample size is too small to compare pass rate, token use or latency.

### Batch 20261205T190114Z (3 seeds × 6 fixtures × 2 arms — frozen `v5_reference_seeded.json`)

- **Snapshot & isolation:** `snapshot_immutability_verified=True` (`row_count=6`, `sha256=2f3c907619a830dc608df25425c0ca4a3d105f67bd3228fc8e2f493bf66bbb72`), `exact_hits=18`, `related_hits=0`.
- **Raw passes:** `unassisted` `1/18` (`0.0556`, avg `1.72` calls, `4131.1` tokens, `220.9s`), `memory_assisted` `3/18` (`0.1667`, avg `0.89` calls, `1991.1` tokens, `202.1s`).
- **Status (Inconclusive):** `key_lookup_bug` stalled in both arms (`0` LLM calls, `0` tokens, `241.8s` timeout) and multiple other runs hit the `240s` timeout with `0` completed LLM calls, deflating pass rates and confounding arm comparison.

### Smoke batch 20261206T003808Z (1 fixture `wrong_operator`, 3 seeds per arm)

`3/3` passes in both arms (`2.0` avg LLM calls each, `3318.3` vs. `3532.0` avg tokens, `30.3s` vs. `24.9s` avg elapsed), `exact_hits=3`, `related_hits=0`, `0` stalls, `snapshot_immutability_verified=True`. Fixture is at ceiling so no pass-rate effect is measured; confirms the `s2`/`s3` zero-call stall did not recur after harness hardening.

### Smoke batch 20261206T003808Z (1 fixture `wrong_operator`, 3 seeds per arm)

`3/3` passes in both arms (`2.0` avg LLM calls each, `3318.3` vs. `3532.0` avg tokens, `30.3s` vs. `24.9s` avg elapsed), `exact_hits=3`, `related_hits=0`, `0` stalls, `snapshot_immutability_verified=True`. Fixture is at ceiling so no pass-rate effect is measured; confirms the `s2`/`s3` zero-call stall did not recur after harness hardening.

### Batch 20261206T031955Z (6 fixtures × 3 seeds × 2 arms — frozen `v5_reference_seeded.json`, exact-bug reuse)

- **Snapshot & retrieval:** `snapshot_immutability_verified=True` (`row_count=6`, `sha256=2f3c907619a830dc608df25425c0ca4a3d105f67bd3228fc8e2f493bf66bbb72`), `exact_hits=18/18`, `related_hits=0`.
- **Pass rates:** Raw `unassisted` `8/18` (`0.4444`) vs. `memory_assisted` `9/18` (`0.5000`); excluding the 10 in-flight request timeouts (`calls_started > llm_calls`), `unassisted` `8/12` (`0.6667`) vs. `memory_assisted` `9/14` (`0.6429`) — no overall pass-rate effect (`Fisher p ≈ 1.0`).
- **Per-fixture completed runs:** `off_by_one` improved (`2/2` in `2` calls / `~42.5s` vs. `0/2` in `6–8` calls / `134–204s`); fixtures already solved unassisted (`attribute_typo` `2/2` vs `2/2`, `key_lookup_bug` `3/3` vs `2/2`, `wrong_operator` `2/2` vs `3/3`) were at ceiling; exact hits on `missing_return` (`0/3`) and `wrong_import` (`0/2`) still failed (`0/5` combined).
- **Confounders & scope:** Best-case exact-bug reuse only (snapshot seeded from the same 6 fixtures; does not measure cross-repo generalization). 10/36 runs hung on an in-flight LLM request (`0/12` on `s1`, `6/12` on `s2`, `4/12` on `s3`) and were misclassified as valid fails (`infra_stalls=0`) because `calls_started > 0`.

### Batch 20261206T054621Z (2 fixtures `missing_return,wrong_import` × 3 seeds `3,2,1` × 2 arms — post-hint & path-filter fix)

- **Code changes under test:** Structured single-line diff hunk summary (`file=`, `del=`, `add=`) in `format_repair_memory_hint` (`service/db/repository.py`) and external/stdlib path filtering in `build_single_line_task_prompt` (`repair_skill/build_prompt.py`), plus `LLM_TIMEOUT=120` per-request deadline.
- **Results:** `unassisted` `2/6` (`0.3333`, `5.33` avg calls, `12,109.0` avg tokens, `111.2s` avg elapsed) vs. `memory_assisted` `6/6` (`1.0000`, `2.00` avg calls, `4,089.0` avg tokens, `34.8s` avg elapsed), `exact_hits=6/6`, `infra_stalls=0`, `snapshot_immutability_verified=True` (`Fisher p ≈ 0.06` two-sided).

### Batch 20261206T064020Z (6 fixtures × 3 seeds `3,2,1` × 2 arms — frozen `v5_reference_seeded.json`, exact-bug reuse)

- **Snapshot & validity:** `snapshot_immutability_verified=True` (`row_count=6`, `sha256=2f3c907619a830dc608df25425c0ca4a3d105f67bd3228fc8e2f493bf66bbb72`), `36/36` valid runs (`infra_stalls=0`, `invalid_runs=0`), `exact_hits=18/18`, `related_hits=0`.
- **Overall pass rate & efficiency:** `unassisted` `11/18` (`0.6111`, `4.33` avg calls, `9,277.4` avg tokens, `95.9s` avg elapsed) vs. `memory_assisted` `16/18` (`0.8889`, `2.67` avg calls, `5,594.2` avg tokens [`-40%`], `55.5s` avg elapsed [`-42%`]).
- **Per-fixture breakdown:** `missing_return` (`0/3` → `3/3`) and `wrong_import` (`1/3` → `3/3`) improved substantially over pre-fix batch `20261206T031955Z` (`0/5` combined); ceiling fixtures (`attribute_typo`, `key_lookup_bug`, `wrong_operator`) passed `3/3` in both arms; `off_by_one` was `1/3` vs. `1/3`.
- **Statistical & scope caveats:** At `n=18` per arm (`3` seeds across `6` fixtures), `16/18` vs. `11/18` gives `Fisher p ≈ 0.12` (suggestive rather than statistically significant). Results measure best-case exact-signature reuse (`memory_hit_rate=1.0`, `related_hits=0`) from a snapshot seeded on the same `6` fixtures and do not establish cross-repository or novel-bug generalization.

### Diagnostic & Partial Batches `20261206T074248Z`–`20261206T100651Z` (Isolation & Sampling Parameter Checks)

- **`20261206T074248Z` (`off_by_one` isolation check, `s1`, `repeat_penalty=1.08`):** Confirmed `off_by_one` memory-assisted pass in `2` LLM calls (`3,623` tokens, `21.2s`) vs. unassisted fail (`6` calls, `13,261` tokens, `70.1s`).
- **`20261206T075613Z` & `20261206T090443Z` (aborted partial forward-seed runs):** Terminated early after `s2 attribute_typo` (`memory_assisted`) hit a `300s` subprocess timeout (`6` calls) and `LLM_TIMEOUT=150` cascading retries (`attempts_total=8`) when `repeat_penalty=1.08` altered verbatim identifier/string literals during patching.
- **`20261206T100035Z` & `20261206T100651Z` (`s2 attribute_typo` isolation checks):** Confirmed `repeat_penalty=1.08` caused a `6`-call patch-matching regression (`20261206T100035Z`), whereas setting `REPAIR_MAX_TOKENS=512`, `OLLAMA_REPEAT_PENALTY=1.0`, and `LLM_MAX_RETRIES=0` (`20261206T100651Z`) restored clean `2`-call passes in both arms (`3,569` vs. `3,615` tokens, `23.5s` vs. `21.8s`).

### Batch `20261207T040116Z` (6 fixtures × forward seeds `1,2,3` × 2 arms — incomplete, infrastructure-confounded; commit `4804c941`)

- **Configuration & snapshot:** `git_sha=4804c941`, `config_sha256=72c724c43ec51af92ea00f4093141e0f179cfd72853b02af31574f3e6d8151c0`, `REPAIR_MAX_TOKENS=512`, `OLLAMA_REPEAT_PENALTY=1.0`, `LLM_MAX_RETRIES=0`, `LLM_TIMEOUT=150`, `--timeout-s 420`, `snapshot_immutability_verified=True` (`row_count=6`, `sha256=2f3c907619a830dc608df25425c0ca4a3d105f67bd3228fc8e2f493bf66bbb72`).
- **Completion & pass rates (`31/36` executed, `5` skipped in `s3`):**
  - **`unassisted` (`15/15` valid):** `7/15` (`0.4667` raw and valid, `4.20` avg calls, `9,055.1` avg tokens, `215.1s` avg elapsed).
  - **`memory_assisted` (`14/16` valid, `2` `infra_stalls`):** `14/16` (`0.8750` raw) / `14/14` (`1.0000` valid, `2.00` avg calls, `3,598.9` avg tokens [`-60%`], `76.3s` avg elapsed [`-65%`]), `exact_hits=14/14` valid (`16/16` total), `related_hits=0`.
  - **Seeds 1–2 (`24/24` completed, `0` stalls):** Every `memory_assisted` run across all `6` fixtures (`12/12`, including `s2 attribute_typo`) passed in `2` LLM calls (`3,355–4,252` tokens, `62.4–101.2s`), compared to `6/12` in `unassisted`.
- **Root cause of `s3` early abort & mitigation:** Two consecutive `s3` `memory_assisted` runs (`missing_return`, `attribute_typo`) timed out (`calls=2/3`, `latency_ms_total≈300.6s`, `agent_exit_code=124`), triggering the circuit breaker (`two consecutive timeouts with no LLM calls`) and skipping the final `5` `s3` runs. `llama-server` logs (`~/ollama.log`) showed no OOM or crash, but revealed CPU decode throughput degraded from `~15.8 tok/s` to `~0.25–0.33 tok/s` during `s3` as `llama-server`'s host-RAM prompt cache accumulated serialized KV states (`~3.85 GiB` RSS on a `7.6 GiB` WSL2 VM; `LLAMA_ARG_CACHE_RAM` is not exposed in Ollama `0.40.16`, so long batches require restarting the `ollama` systemd service between seed sweeps or bounding run count per daemon lifetime).
- **Methodological note:** Kept separate from clean `36/36` baseline `20261206T064020Z` (`11/18` vs. `16/18`) due to asymmetric denominators (`15` vs. `14` valid runs) and the `s3` infrastructure abort; demonstrates exact-signature reuse gains on seeded fixtures only and does not establish cross-repository or novel-bug generalization.

### Harness & Hint Comparability Note (`unlocalized_stateful`, `2026-12-09`)

- **Subprocess `PYTHONPATH` resolution (`tools/git_agent_tools.py`):** `run_command` now prepends `str(Path(cwd).resolve())` to `PYTHONPATH` so bare `pytest` commands inside fixtures with a root `__init__.py` (specifically `unlocalized_stateful`) resolve workspace modules rather than failing collection with `ModuleNotFoundError`. Do not mix pre-fix and post-fix runs on fixtures containing a root `__init__.py` in the same A/B comparison.
- **Hint-On vs. Hint-Off Separation (`ENABLE_STATE_MODEL_TEMPLATE`):** On `unlocalized_stateful`, `ENABLE_STATE_MODEL_TEMPLATE=1` and `build_stateful_diagnosis` inject explicit state-machine rules (`last_ts` monotonic cursor, elapsed clamping, `updated_at` preservation on denied requests, and strict TTL boundary comparison). Report hint-on (`ENABLE_STATE_MODEL_TEMPLATE=1`) and hint-off (`ENABLE_STATE_MODEL_TEMPLATE=0`) results separately and do not treat hint-on passes as unassisted repair capability.

#### Post-`0c0d8648` 3-Arm Capability & Budget Check on `unlocalized_stateful` (`2026-12-09`)

- **Configuration:** `commit=0c0d8648`, `--repo-graph 1`, `ENABLE_CASE_FIX_TEMPLATE=1`, `ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, `REPAIR_MAX_TOKENS=512`, `OLLAMA_REPEAT_PENALTY=1.0`, `LLM_MAX_RETRIES=0`, seeds `[1, 2, 3]`.
- **Measured Outcomes (`0/9` PASS):**
  - **Arm 1 (`qwen2.5-coder:3b`, `ENABLE_STATE_MODEL_TEMPLATE=0`, `RUN_TIMEOUT=600`, `LLM_TIMEOUT=300`):** `seed=1` completed cleanly as `FAIL` (`0/4` tests passing, `6` calls, `16,422` tokens, `487.1s`, trajectory `aa2e875c`, editing only the denied branch in `limiter.py`); `seeds 2–3` hit `PROVIDER_ERROR` (`c85f1005`, `0` completed calls) due to local `llama-server` KV-cache saturation.
  - **Arm 2 (`qwen2.5-coder:7b`, `ENABLE_STATE_MODEL_TEMPLATE=1`, `RUN_TIMEOUT=600`, `LLM_TIMEOUT=600`):** `0/3` (`TIMEOUT` at 600s across seeds `1–3`, trajectory `c85f1005` — CPU/WSL2 inference exceeded single-call deadline).
  - **Arm 3 (`qwen2.5-coder:3b`, `ENABLE_STATE_MODEL_TEMPLATE=1`, `RUN_TIMEOUT=1800`, `LLM_TIMEOUT=300`):** `0/3` (`PROVIDER_ERROR` across seeds `1–3`, trajectory `c85f1005` following `7b` model load/eviction).
- **Disposition:** `unlocalized_stateful` is excluded from local `qwen2.5-coder:3b`/`7b` repair-memory A/B sweeps—`3b` cannot solve multi-file cross-module state invariants even when unthrottled (`aa2e875c`), `7b` exceeds local CPU/WSL2 latency budgets, and `ENABLE_STATE_MODEL_TEMPLATE=1` injects fixture-specific solution rules.

#### V6 Calibrated Forward-Seed A/B Sweep (`qwen2.5-coder:3b`, `2026-12-09`)

- **Batch:** `results/v6_forward_3b_20261209T114411Z` (`batch_id=20261209T114411Z`, `git_sha=56733a22`, `config_sha256=65496876d8371736eacc13d6dd2b138447b5ed58c8b597f4d93dd2e0fb1eb399`).
- **Integrity:** `36/36` valid runs (`0` stalls, `0` invalid runs), `snapshot_immutability_verified=True` against `benchmarks/snapshots/v5_reference_seeded.json` (`6` seeded priors, `18/18` memory hits in the assisted arm).
- **Headline Comparison (`seeds=[1, 2, 3]`, 6 fixtures × 3 seeds = 18 runs/arm):**
  - **Unassisted:** `16/18` (`88.89%`) valid pass rate, `2.44` avg LLM calls, `4,466.2` avg tokens, `70.63s` avg wall-clock (`off_by_one` failed on seeds `2` and `3` at `5` calls / `~10,000` tokens).
  - **Memory-Assisted:** `18/18` (`100.00%`) valid pass rate, `2.00` avg LLM calls, `3,588.9` avg tokens, `53.51s` avg wall-clock (`-24.2%` latency, `-19.6%` tokens, `3/3` passes on `off_by_one` at `2` calls / `~3,510` tokens).

#### V6 Replication & Combined 72-Run Summary (`qwen2.5-coder:3b`, `2026-12-10`)

- **Replication Batch:** `results/v6_forward_3b_rep_20261210T051411Z` (`batch_id=20261210T051411Z`, `git_sha=12ac7528`, `seeds=[4, 5, 6]`, `36/36` valid runs, `0` stalls, `snapshot_immutability_verified=True`).
  - **Unassisted (`seeds 4–6`):** `16/18` (`88.89%`) valid pass rate, `2.67` avg LLM calls, `5,066.9` avg tokens, `98.33s` avg wall-clock (`off_by_one` failed on seeds `4` and `5` at `9` and `5` calls / `20,514` and `10,305` tokens).
  - **Memory-Assisted (`seeds 4–6`):** `18/18` (`100.00%`) valid pass rate, `2.00` avg LLM calls, `3,592.3` avg tokens, `58.14s` avg wall-clock (`3/3` passes on `off_by_one` at `2` calls / `~3,511` tokens).
- **Combined 72-Run Pooled Comparison (`seeds 1–6`, 6 fixtures × 6 seeds = 36 runs/arm):**
  - **Unassisted:** `32/36` (`88.89%`) valid pass rate (`30/30` on non-boundary fixtures; `2/6` on `off_by_one`), `2.56` avg LLM calls, `4,766.6` avg tokens, `84.48s` avg wall-clock.
  - **Memory-Assisted:** `36/36` (`100.00%`) valid pass rate (`6/6` across every fixture), `2.00` avg LLM calls (`-21.9%`), `3,590.6` avg tokens (`-24.7%`), `55.83s` avg wall-clock (`-33.9%`).

