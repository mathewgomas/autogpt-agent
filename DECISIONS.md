
## 2026-11-20 — Repo Graph Context Guards, 147/147 Test Milestone & Benchmark TOC Automation

**Status:** Accepted (`milestone-v4`, commit `30de606`)

### Context
- Multi-module 2-hop repair tasks (`benchmark-2hop`) required controlled context injection without introducing undefined symbol regressions during AST rewrites.
- `BENCHMARKS.md` grew across multiple evaluation and milestone sections, making manual Table of Contents maintenance and test-count updates error-prone.

### Decisions
1. **Repo Graph Context & AST Guardrails (`tools/repo_graph.py`, `agent.py`):**
   - Added the `ENABLE_REPO_GRAPH` toggle to gate multi-module dependency context injection and primary-module constant surfacing.
   - Enforced undefined-name AST rewrite guards to block patches introducing unresolved identifiers prior to test execution.
2. **Oracle Acceptance Validation (`tests/test_oracle_acceptance.py`):**
   - Added end-to-end oracle acceptance tests verifying 2-hop repairs and undefined-name guard rejections, bringing the verified suite to **147/147 passing tests**.
3. **Automated Benchmark TOC Maintenance (`scripts/update-toc.sh`, `.git/hooks/pre-commit`):**
   - Added an idempotent Bash/AWK script (`scripts/update-toc.sh`) wired into `.git/hooks/pre-commit` to regenerate the `BENCHMARKS.md` Table of Contents automatically whenever `BENCHMARKS.md` is staged.

### Consequences
- Multi-file repair context is configurable and protected against undefined-reference regressions at the AST layer.
- `BENCHMARKS.md` stays synchronized with both heading structure and the canonical `147/147` test count without manual edits.

## 2026-11-22 — Manifest-Driven Benchmark Infrastructure & Calibration (M5.1)

**Context:** Benchmark execution was fragmented across inline `Makefile` `printf` blocks, ad-hoc shell sweeps, and raw log scraping—making timeouts look like model failures and obscuring repeated trajectories across seeds.

**Decisions:**
- **Single-source manifest fixtures (`benchmarks/fixtures/*/manifest.json`):** Migrated `single_file`, `multifile_2`, `multifile_3`, `twohop`, and `stateful` out of `Makefile` into self-contained fixture directories with `files/`, `oracle/fix.patch`, and schema-validated manifests (`benchmarks/manifest.py`), delegating `Makefile` targets to `benchmarks/runner.py`.
- **Preflight & canonical outcome classification (`benchmarks/preflight.py`, `benchmarks/runner.py`):** Separated environment/harness/fixture faults (`INVALID_ENV`, `INVALID_FIXTURE`, `INVALID_HARNESS`, `TIMEOUT`) from genuine model behavior (`PASS`, `FAIL`) and suspended `qwen2.5-coder:7b` after confirming 900s CPU first-response timeouts.
- **Deterministic trajectory hashing & calibration reporting (`benchmarks/archive.py`, `benchmarks/report.py`):** Recorded 8-char SHA-256 `trajectory_hash` digests (ordered tool/rewrite actions + final `git diff`) to `results/<benchmark>.jsonl` and classified benchmarks into `ceiling` (`100%`), `floor` (`0%`), and `discriminating` (`10% < pass_rate < 90%`).
- **M6 evaluation baseline:** Locked `multifile_2` (20% pass rate, 2/10 valid runs, 6 distinct trajectories on `qwen2.5-coder:3b`) as the primary M6 evaluation target (`benchlogs/m6_baseline_report.txt`), backed by 181/181 passing unit tests (`m5.1-complete`).

**Consequences:**
- Benchmark definitions exist in one manifest-driven registry with automated oracle patch verification in CI (`tests/test_fixture_oracles.py`).
- Every benchmark run produces structured JSONL telemetry (`outcome`, `duration_s`, `trajectory_hash`), preventing timeout or environment noise from polluting pass-rate comparisons.
- Future M6 repair-planning changes can be evaluated directly against `multifile_2` (`20%` baseline) with clear statistical signal.

## 2026-11-23 — Repair Planning, Safe Diagnostics & Prompt Attribution (M6.1–M6.2)

**Status:** Accepted (commit `f8a18c9`, default `ENABLE_REPAIR_PLAN=0`)

**Context:** On `multifile_2` (13.3% baseline) and `multifile_3` (53.8% baseline), `qwen2.5-coder:3b` localized the right modules but applied decimal arithmetic (`1 - discount_pct`) instead of percentage math (`1 - discount_pct / 100`) and lacked per-run diagnostic artifacts to inspect failed diffs.

**Decisions:**
- **Typed repair planning & isolated diagnostics (`tools/repair_plan.py`, `benchmarks/runner.py`):** Added pure, exception-safe `RepairPlan` generation for bootstrap logging and persisted per-run diagnostic bundles (`agent.stdout.txt`, `agent.stderr.txt`, `post_test.*.txt`, `final_diff.patch`, `run.json`) under `results/diagnostics/` isolated from JSONL benchmark accounting.
- **Controlled A/B prompt attribution (`ENABLE_REPAIR_PLAN=0` vs. `1`):** Evaluated `build_percentage_diagnosis()` alone against `build_percentage_diagnosis()` + narrow `Repair Plan` prompt injection across 4 seeds each on `multifile_2` and `multifile_3`.
- **Keep `ENABLE_REPAIR_PLAN=0` by default:** Diagnosis-only achieved **4/4 (100%)** on both `multifile_2` and `multifile_3` with tightly converged trajectories, whereas `ENABLE_REPAIR_PLAN=1` dropped both benchmarks to **3/4 (75%)** due to prompt-induced trajectory dispersion on 3B models.

**Consequences:**
- Targeted semantic/arithmetic diagnosis is preserved across edit-guard fallbacks without bloating the 3B repair prompt.
- `tools/repair_plan.py` and `ENABLE_REPAIR_PLAN=1` remain available for telemetry, bootstrap logging, and future evaluation on larger models.
- Both `multifile_2` and `multifile_3` now pass at 100% (4/4), shifting the next frontier toward `stateful` calibration and harder multi-hop reasoning benchmarks.

## 2026-11-24 — Modular Numeric Diagnosis & Multi-Target Bootstrap Promotion (M6.3)

**Status:** Accepted (default repair workflow, `ENABLE_REPAIR_PLAN=0`)

**Context:** Diagnostic inspection of failed `multifile_3` runs (`results/diagnostics/multifile_3-*`) showed that `billing.py` was repaired cleanly while `tax.py::calculate_tax` (`amount * tax_rate * 100`) failed because only the single primary `pick_target` function received bootstrap arithmetic diagnosis and decimal-rate `× 100` / additive sign-inversion checks were not modularized.

**Decisions:**
- **Pluggable numeric detectors (`build_numeric_diagnosis` in `agent.py`):** Decomposed arithmetic diagnosis into independent AST + bound-assertion checks (`_detect_decimal_div_100`, `_detect_decimal_mul_100`, `_detect_undivided_pct`, `_detect_sign_inversion`, `_detect_div_100_note`) while preserving `build_percentage_diagnosis` as a backwards-compatible alias.
- **Multi-target bootstrap diagnosis:** Evaluated all ranked failing implementation targets (`rank_repair_targets`) during repair bootstrap so every broken module in a multi-file dependency chain receives targeted numeric guidance.
- **Promoted on empirical benchmark evidence:** Post-M6.3 evaluation improved `multifile_2` to **47.1%** (`+2.2 pp`, `2/2` marginal) and `multifile_3` to **71.4%** (`+1.1 pp`, `4/5` marginal), held `single_file` at **100.0%** (`18/18`), and kept `twohop` within the `±5 pp` stability threshold (`60.0%`, `-2.5 pp`).

**Consequences:**
- Modular numeric diagnosis and multi-target bootstrap diagnosis remain enabled by default alongside `ENABLE_REPAIR_PLAN=0`.
- Remaining `multifile_3` variance (`1/5` marginal failure) and the uncalibrated `stateful` fixture (`0/3` valid runs) provide clear, isolated targets for M6.4 / M7.

## 2026-11-24 — Stateful Diagnosis Evaluation & Floor Benchmark Calibration (M6.3)

**Status:** Experimental / Non-regressing (`ENABLE_REPAIR_PLAN=0`)

**Context:** Evaluated `build_stateful_diagnosis(...)` (detecting stale timestamp cursors and missing resource deductions across sequential failing assertions) across 5 additional `stateful` seeds (`18` cumulative valid runs) plus regression runs on `multifile_2`, `multifile_3`, `twohop`, and `single_file`.

**Decisions:**
- **Keep `build_stateful_diagnosis` non-regressing in codebase, treat as experimental:** Existing calibrated benchmarks remained healthy (`multifile_2` 49.1%, `multifile_3` 70.5%, `twohop` 63.0%, `single_file` 100.0%), while `stateful` remained at `0/18` (`0.0%`, `4` distinct trajectories).
- **Classify `stateful` as a confirmed floor benchmark:** Halt heuristic expansion until recent `stateful` diagnostic bundles (`final_diff.patch`, `post_test.stdout.txt`, and `agent.stdout.txt`) are inspected to see why all 4 trajectories still drop or invert the consume/timestamp invariants.

**Consequences:**
- Benchmark portfolio now cleanly separates four capability axes: `single_file` (100%, ceiling), `multifile_2` (49.1%, percentage reasoning), `multifile_3` (70.5%, numeric/dependency reasoning), `twohop` (63.0%, cross-file target selection), and `stateful` (0.0%, floor state-transition reasoning).

## 2026-11-24 — Stateful Diagnosis Evaluation & M6.4 Trace Analysis Handoff (M6.3)

**Status:** Accepted

**Outcome:**
- Numeric and arithmetic diagnosis improvements (`build_numeric_diagnosis` + multi-target bootstrap) were retained (`multifile_2` 49.1%, `multifile_3` 70.5%, `twohop` 63.0%, `single_file` 100.0%).
- Stateful diagnosis (`build_stateful_diagnosis` + `diagnostic_fn_src` fallback propagation) was prototyped and evaluated across 23 valid runs (`6` distinct trajectories, `0/5` on post-`25fd0c3` with `929e2b8a` ×4 and `04ce543a` ×1).
- The `stateful` benchmark remained at `0%` pass rate with zero regression on previously calibrated benchmarks.
- **M6.4 Direction:** Halt additional generic heuristics and inspect the `929e2b8a` and `04ce543a` diagnostic archives against the oracle patch to characterize why every trajectory drops or inverts the consume/timestamp invariants.

## 2026-11-24 — M6.4 Checkpoint & M6.5 State-Transition Execution Trace Direction

**Status:** Accepted (`ENABLE_REPAIR_PLAN=0`, `209/209` unit tests passing)

**Context:** Across 28 valid runs on `stateful`, trajectory `929e2b8a` (13 runs) demonstrated that `qwen2.5-coder:3b` follows `build_stateful_diagnosis` for token deduction and timestamp updates (`self.tokens -= amount`, `self.last_ts = now`) while dropping the pre-existing replenishment and capacity-clamping lines (`elapsed` and `self.tokens = min(...)`). Meanwhile, `single_file` (100.0%), `multifile_2` (50.0%), `multifile_3` (71.1%), and `twohop` (60.7%) remain healthy.

**Decisions:**
- **Freeze heuristic rules at M6.4:** Do not add further regex/AST heuristic patches for `stateful`.
- **Target concrete state-transition execution tracing in M6.5:** Instrument the failing stateful test sequence by executing the sequential calls on the live object and printing exact per-step attribute state (`before` → `after` vs. expected outcome) so the model sees why replenishment, capping, deduction, and clock advancement must all execute together.

## 2026-11-24 — Live Object-State Execution Trace & Invariant Preservation (M6.5)

**Status:** Accepted (`ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`)

**Context:** After M6.4 showed `qwen2.5-coder:3b` adding `self.last_ts = now` and `self.tokens -= amount` while deleting existing replenishment and capacity clamping lines, M6.5 instrumented `PYTEST_RUNNER` in `tools/trace_eval.py` to record post-call instance attribute states across sequential calls and surfaced both the live state-transition trace and existing replenishment lines inside `build_stateful_diagnosis(...)`.

**Decisions:**
- **Promote live object-state tracing + replenishment-line preservation into `build_stateful_diagnosis`:** Achieved the first passing run on `stateful` (`1/5` PASS, `20.0%` marginal; `1/38` cumulative, moving `stateful` from `floor` to `active`) and collapsed remaining failures onto a single trajectory (`86ed5aa8` ×4) without regressing `single_file` (100.0%), `multifile_2` (50.0%), `multifile_3` (71.1%), or `twohop` (60.7%).
- **Next step (M6.5.1):** Compare passing trajectory `b002e99a` against failing trajectory `86ed5aa8` to eliminate the remaining difference between the 20% passing path and the 80% failing path.

## 2026-11-24 — Attribution Caveat on `ENABLE_REPAIR_PLAN=0` & Roadmap Prioritization

**Status:** Accepted

**Context:** Commit history audit between `f8a18c9` and `8457812` confirmed that M6.3 numeric-diagnosis enhancements (`491221c`) and assertion-binding fixes (`d5cbff9`) landed concurrently with the `ENABLE_REPAIR_PLAN=0` evaluation.

**Decisions:**
- **Record `ENABLE_REPAIR_PLAN` attribution as confounded:** Claim only that numeric diagnosis improvements materially raised `multifile_2` (50.0%) and `multifile_3` (71.1%) and that `ENABLE_REPAIR_PLAN=0` remained competitive on that codebase; defer the controlled 2×2 factorial matrix (`Repair Plan × Numeric Diagnosis` on a fixed commit) to a dedicated attribution pass.
- **Prioritize state-transition reasoning (M6.5.1):** Keep active engineering focus on lifting `stateful` (`2.6%` cumulative, `20.0%` marginal) into a discriminating pass rate.

## 2026-11-24 — M6.5.1 Stateful Token-Cap Refinement (Neutral) & Positive-Trajectory Mining

**Status:** Accepted (`ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`)

**Context:** Following M6.5's breakthrough lifting `stateful` off the 0% floor (`4/45` cumulative), M6.5.1 capped default `REPAIR_MAX_TOKENS=1024` and expanded conditional-deduction preservation, scoring `0/5` (`c85f1005` ×2, `6a8c9722` ×3; `4/50` = `8.0%` cumulative).

**Decisions:**
- **Record M6.5.1 as Neutral:** Attribute the non-zero `stateful` pass rate (`8.0%`, `4/50`) to M6.5's live state-transition trace rather than the M6.5.1 token-cap change.
- **Stop adding speculative diagnosis rules; mine the 4 passing `stateful` bundles (`M6.6`):** Compare `run.json`, `final_diff.patch`, and turn-by-turn actions across all 4 `PASS` bundles against the dominant failing trajectories (`86ed5aa8`, `929e2b8a`, `6a8c9722`, `c85f1005`) to isolate what code and execution path distinguished every passing repair.

## 2026-11-24 — Indentation-Aware `patch_file` & Separated `deterministic_fix` Attribution (M6.6)

**Status:** Accepted (`ENABLE_REPAIR_PLAN=0`, `ENABLE_TRACE_PROMPT=0`, `ENABLE_STATEFUL_AUTOFIX=0` default)

**Context:** Mining all 4 initial passing `stateful` bundles (`b002e99a`, `bb3823eb` ×3) against dominant failures (`86ed5aa8`, `929e2b8a`, `6a8c9722`) showed every passing run succeeded via a single-line `patch_file` insertion on Turn 1, whereas failures stemmed from column-0 continuation lines inside methods (`86ed5aa8`), test-file `target_block` confusion (`6a8c9722`), or destructive full-function rewrites (`929e2b8a`).

**Decisions:**
- **Re-indent mid-method `patch_file` continuation lines (`tools/file_tools.py`):** Eliminated `86ed5aa8` indentation rejections and raised pure-model `stateful` passes to `6/60` (`10.0%`).
- **Keep deterministic AST recovery (`ENABLE_STATEFUL_AUTOFIX`) gated and attributed:** Tag `"deterministic_fix": true` in `run.json` and report `pure-model` vs. `deterministic_fix` pass rates separately in `benchmarks/report.py` (`11.7%` total, `10.0%` pure-model, promoting `stateful` to `discriminating`).

## 2026-11-24 — Post-Edit `pytest` Recovery Against Baseline Source (`ENABLE_STATEFUL_AUTOFIX=1`, M6.6.1)

**Status:** Accepted (`ENABLE_STATEFUL_AUTOFIX=0` default; `ENABLE_STATEFUL_AUTOFIX=1` opt-in recovery)

**Context:** In M6.6, `reindent_replacement` allowed Turn 1 `patch_file` edits to succeed syntactically even when the model dropped `self.tokens -= amount` (`f01f38b2`), bypassing `edit_rejected` so `try_deterministic_stale_cursor` did not fire.

**Decisions:**
- **Snapshot `baseline_sources` during repair bootstrap and check `try_deterministic_stale_cursor` on post-edit `pytest` failure when `ENABLE_STATEFUL_AUTOFIX=1`:** Achieved `5/5` (`100.0%`) marginal passes across seeds `1..5` (lifting cumulative `stateful` to `18.5%`, `12/65`), while keeping `ENABLE_STATEFUL_AUTOFIX=0` as default and tagging every recovery run with `"deterministic_fix": true` in `run.json` and `benchmarks/report.py`.

## 2026-11-25 — Multi-Provider Telemetry & `PROVIDER_ERROR` Isolation (`glm-4.7-flash` on Z.AI, M6.7)

**Status:** Accepted (`providers/zai.py`, `OUTCOME_PROVIDER_ERROR`)

**Context:** Evaluated cloud `glm-4.7-flash` (`https://api.z.ai/api/paas/v4/`) against the calibrated local `qwen2.5-coder:3b` baseline across `multifile_2`, `multifile_3`, `twohop`, and `stateful` with `ENABLE_STATEFUL_AUTOFIX=0`.

**Decisions:**
- **Quarantine `PROVIDER_ERROR` from task `FAIL`:** Transient API rate limits/auth failures are classified as `PROVIDER_ERROR` and excluded from `valid_runs` in `benchmarks/report.py`, keeping pass-rate metrics pure.
- **Maintain `qwen2.5-coder:3b` as the local regression/discrimination model and `glm-4.7-flash` as the frontier ceiling check:** `glm-4.7-flash` saturated all four benchmarks at `100.0%` (including `stateful` in ~13s/episode), proving the agent scaffold imposes zero ceiling on capable models while `3b` retains discriminating headroom (`9.2%–71.1%`) for local prompt/tool ablations.

## 2026-12-02 — Pause M8.2 Cohort 3 Expansion (Defer Seeds 10–12) Due to Provider-Window Instability

**Status:** Accepted (`runs/`, `runs_rerun_provider_cells/`, and `runs_cohort3/` isolated; `retry_invalid_once=False`)

**Context:** Following runner provenance hardening (`da8c384c`, `51a3f0eb`, `8e96d8a0`), an isolated no-retry rerun of Seed 6 (`results/m8_2_ablation/runs_rerun_provider_cells/`, `config_no_retry.json` `sha256=a82eef74dbb3822d179637a59634ea1db5fed1c87ff80d5f9333b851b15c9e8e`) returned `4/4` `PROVIDER_ERROR` (`HTTP 429 RateLimitError`), and Batch 1 of Cohort 3 on fresh interleaved Seed 9 (`results/m8_2_ablation/runs_cohort3/`) returned `3/4` `PROVIDER_ERROR` (`HTTP 429 RateLimitError`).

**Decisions:**
- **Halt Cohort 3 after Seed 9 and intentionally defer Seeds 10–12:** Enforces the pre-registered stop rule (`>= 3/4` arms returning `PROVIDER_ERROR`). Deferral is attributed strictly to upstream Z.AI `glm-4.7-flash` `HTTP 429` overload instability, not poor treatment performance.
- **Preserve strict directory isolation and dual reporting views:** Keep `runs/`, `runs_rerun_provider_cells/`, and `runs_cohort3/` segregated without pooling or silent substitution, and report Primary-Only (`*-primary.json`) separately from Effective-Seed (`select_effective_seed_runs()`) outcomes.
- **Re-entry gate:** Resume Seeds 10–12 only after verifying a healthy provider window, using `config_no_retry.json` (`sha256=a82eef74dbb3822d179637a59634ea1db5fed1c87ff80d5f9333b851b15c9e8e`) in `--interleave` mode.

## 2026-12-02 — Separate Provider Failures from Repair Outcomes & Gate Expansion on Z.AI Quota Investigation

**Status:** Accepted (`da8c384c`, `23be0645`, `5f934d4b`; `23/23` unit tests passing)

**Context:** Across `36` controlled primaries (`Cohort 2 [2,4,6,7,8]` and `Cohort 3 [9–12]`) plus the isolated Seed 6 rerun, Z.AI `glm-4.7-flash` exhibited frequent `HTTP 429 RateLimitError` and `APITimeoutError` failures—including `4/4` arm failures on Seeds 6 and 11, an oracle-passing edit on `guidance_only-s9-primary` aborted by `HTTP 429` (`430.4s`), and a flat `15s` inter-run sleep when `retry_invalid_once=False`.

**Decisions:**
- **Analyze provider-side failures separately from repair outcomes:** As of commits `da8c384c` and `5f934d4b`, `PASS`, `FAIL`, `PROVIDER_ERROR`, and `TIMEOUT` are treated as distinct outcome classes. Provider failures are preserved rather than normalized away into `FAIL`, and execution-invalid runs (`invalid=True`) are excluded from `oracle_passes` in `tools/analyze_m8_ablation.py`.
- **Keep raw counts primary and treat exclusions strictly as sensitivity analyses:** Primary reports always include raw `N=9` counts (`combined 4/9`, `guidance_only 2/9`, `validator_only 0/9`, `control 0/9`) alongside execution-invalid counts, because provider failure rates vary across arms. Sensitivity analyses may report provider-excluded denominators and symmetric all-arm exclusions (`Seeds 6 and 11`), while reporting `guidance_only-s9-primary` (`oracle_passed=True`, `outcome=PROVIDER_ERROR`) strictly as a non-`PASS` sensitivity note.
- **Enforce runner backoff and consecutive provider-error circuit breaker (`5f934d4b`):** Apply exponential cooldown backoff on `PROVIDER_ERROR` even when `retry_invalid_once=False` and abort the batch with `exit_code=3` after `N` consecutive `PROVIDER_ERROR` runs (default `3`).
- **Gate further benchmark collection on provider diagnostics:** Halt additional seed spending until Z.AI rate-limit behavior, concurrent request limits, RPM ceilings, timeout policies, and time-of-day availability for `glm-4.7-flash` are verified.

## 2026-12-04 — Autonomous GitHub Repair Service (`service/`, PostgreSQL 18, Celery, GitHub App, Repair Memory, Milestone V4)

**Status:** Accepted (`4952a0a2`, `1f690055`, `11614864`, `b6f89bc7`, `b1506666`)

**Context:** Extended the M8.2 autonomous repair agent from local benchmark execution into an event-driven GitHub repair control plane (`service/`) backed by FastAPI, Celery + Redis, PostgreSQL 18, GitHub App authentication, automated branch/PR creation, and repair memory reuse.

**Decisions:**
- **Enforce independent baseline reproduction + post-patch verification before any PR action (`tools/run_github_repair.py`):** Every job clones the exact failing `head_sha` into an isolated workspace, reproduces the baseline test failure (`pytest` or `vitest`) to extract a canonical `failure_signature_hash`, runs `agent.py`, and requires the candidate diff to pass the test command (`exit_code == 0`) before persisting to `repair_memory` or opening a pull request.
- **Persist full forensic provenance across normalized PostgreSQL 18 tables (`service/db/schema.sql`, `service/db/repository.py`):** Store job lifecycle state in `repair_jobs` (idempotent on `(repo_full_name, head_sha, workflow_run_id)`), per-attempt provenance in `repair_attempts`, full patch/failure/telemetry JSONB blobs in `repair_artifacts`, flattened metrics in `repair_telemetry`, and verified diffs in `repair_memory`.
- **Support GitHub App RS256 JWT + cached installation tokens with PAT fallback (`service/github_client/app_auth.py`):** Sign RS256 App JWTs (`60s` clock-skew leeway), exchange and cache installation access tokens until `60s` before expiry, resolve live PR `head_sha` + `base_branch` on `/repair` PR comments, and push verified patches onto `fix/repair-<job_id>` branches with structured provenance PR summaries (`AUTO_OPEN_PR=1`).
- **Inject bounded single-line prior-fix hints from `repair_memory` (`lookup_similar_repairs`, `format_repair_memory_hint`):** Rank prior verified repairs by exact `failure_signature_hash` (Tier 1), same repository + runner (Tier 2), and cross-repository runner + `error_types` overlap (Tier 3), deduplicating by `diff_sha256` and sanitizing to a single line compatible with `agent.py`'s `Prompt.ask` stdin protocol.
