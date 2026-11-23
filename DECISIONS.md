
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
