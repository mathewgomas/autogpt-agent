# Agent Instructions

## Project

This repository is an autonomous Python coding-agent harness. Its main execution loop is [agent.py](agent.py), while [planner.py](planner.py), [tools](tools), [benchmarks](benchmarks), and [memory](memory) implement planning, tooling, fixtures, and persistence.

Use [ARCHITECTURE.md](ARCHITECTURE.md) for component boundaries and [README.md](README.md) for local CI and benchmark tiers.

## Working Rules

- Work in the repository root unless the task explicitly targets a benchmark worktree.
- Inspect the controlling implementation and the nearest failing test before editing.
- Keep changes minimal. Prefer existing helpers and patterns over new abstractions.
- Preserve unrelated user changes and untracked files. Never run `git clean` or `git reset`.
- For benchmark or sample repositories, do not edit the fixture source directly unless the task explicitly requires it; use the manifest and runner paths under [benchmarks](benchmarks).
- Treat benchmark workdirs as disposable copies, normally under `/tmp/benchmark_*`.

## Python and Editing

- Python is the implementation and test language. Match existing type hints and concise docstring style.
- Run Python through `.venv/bin/python` when available.
- Use the repository's guarded edit tools for agent behavior changes. Rewrites must preserve top-level names and imports and must pass syntax/import validation.
- Follow the cross-file dependency rule: trace every function involved in a pytest traceback, including imports and callers, before stopping.

## Validation

- First run the narrowest relevant test: `.venv/bin/python -m pytest tests/test_<area>.py -x --tb=short`.
- For the common repository gate, run `make test`.
- Use `make ci-local` only when a change affects the core agent loop or repair benchmark workflow.
- For benchmark changes, run the narrow manifest or fixture test first, then the relevant `make benchmark-*` target only with the required local model available.
- Report test commands and failures precisely; do not claim completion without a successful focused check.

## Tests and Benchmarks

- `pytest.ini` sets `tests` as the test path and the repository root as `pythonpath`.
- Unit tests live in [tests](tests). Benchmark fixtures and manifests live in [benchmarks/fixtures](benchmarks/fixtures).
- Benchmark results and diagnostics belong under [results](results); do not hand-maintain generated run output.
- When changing a guard or rewrite behavior, add or update the nearest runtime and rejection test alongside the implementation.

## Environment

- The default local model configuration uses Ollama. `make check-local`, `make pull-model`, and model overrides in [Makefile](Makefile) require the relevant model to be installed.
- Secrets and provider configuration belong in environment variables; do not add credentials or generated logs to source changes.
