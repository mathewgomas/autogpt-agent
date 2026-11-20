# Benchmarks

## Overview

This document tracks verified benchmark and validation results for the AutoGPT Agent project.

---

## Test Suite Status

### Latest Verified Result

36/36 tests passing

Status: PASS

Notes:

- Resolver tests passing
- Tool-call handling validated
- AST rewrite fallback integrated
- Regression coverage maintained

---

## Milestone Achievements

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

## Seeded Benchmark Runs

### Multifile Benchmark

Models Evaluated:

- qwen2.5-coder:3b

Method:

- Multiple seeded runs
- Repeated execution for consistency validation

Goals:

- Measure repair success rate
- Detect nondeterministic failures
- Validate fallback behavior

Status:

Benchmark framework operational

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

