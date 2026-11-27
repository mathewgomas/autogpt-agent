---
name: targeted-test-debugging
description: 'Debug a specific failing test or pytest case in a Python repository. Use when tracing an assertion or runtime failure to its owning code path, applying a narrow fix, and validating the result.'
argument-hint: Describe the failing test or paste the failure summary
---

# Targeted Test Debugging

## Goal

Diagnose and fix one concrete failing test with minimal unrelated changes. End with the focused test passing and a clear account of the root cause.

## Procedure

1. Identify the exact failing test and reproduce it in isolation.
   - Prefer `pytest -q path/to/test.py::test_name -vv`.
   - Capture the assertion, exception, failing file, and failing line.

2. Use the failure as the anchor for a local hypothesis.
   - State what code should control the behavior.
   - Identify one nearby check that can disconfirm the hypothesis.
   - Use `rg` or repository search to find the controlling function, call, or symbol rather than broadly scanning the project.

3. Trace only the owning path.
   - Read the failing test and its direct fixture or helper dependencies.
   - Trace outward to the first implementation that computes or mutates the failing value.
   - If the failure is in one of several plausible paths, inspect the smallest neighboring test or call site that distinguishes them.

4. Make the smallest grounded edit that tests the hypothesis.
   - Fix the root behavior, not a test-specific symptom.
   - Preserve existing repository patterns and avoid unrelated refactors.
   - If the failure exposes missing types or an unclear contract, make a reversible probe before a larger change.

5. Run focused validation immediately after the edit.
   - Re-run the exact failing test first.
   - If it passes, run the nearest test module or a narrowly related test set when the change may affect shared behavior.

6. Diagnose failed validation before expanding scope.
   - If the new failure supports the current hypothesis, repair the same local slice and re-run the same check.
   - If it falsifies the hypothesis, step one neighboring abstraction upward or downward and revise the local hypothesis.
   - Do not continue broad searching or patching without a discriminating result.

## Branches

- **Fixture or setup failure:** Fix materialization, isolation, or test setup first; do not alter production code to satisfy malformed test state.
- **Assertion mismatch:** Compare the test contract against the actual implementation and nearby accepted cases before changing either side.
- **Multiple tests fail:** Start with the smallest failing case, then expand only after it passes.
- **No local reproduction:** Check environment, service, required fixtures, and exact test invocation before concluding the code is wrong.

## Completion Check

- The exact failing test passes.
- Any focused neighboring test set passes, if one exists.
- The final diff contains only changes needed for the fix.
- The root cause can be stated in one or two sentences.
- Remaining unrelated failures or risks are called out separately.
