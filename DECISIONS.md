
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
