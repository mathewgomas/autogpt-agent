# AutoGPT Agent Architecture

## Overview

AutoGPT-style autonomous software engineering agent built on Ollama-hosted models.

Current capabilities:

- Repository inspection
- Test discovery
- Tool calling
- Automated repair attempts
- Benchmark execution
- Failure analysis
- AST rewrite fallback

## Core Components

### agent.py

Main execution loop responsible for:

- Task execution
- Tool dispatch
- Model interactions
- Repair workflow
- Result evaluation

### planner.py

Responsible for:

- Planning
- Task decomposition
- Repair strategy generation

### tools/

Provides:

- Repository search
- File inspection
- Code modification
- Test execution

## Model Routing

### qwen2.5:0.5b

Purpose:

- Smoke tests
- Fast decisions
- Lightweight routing

### qwen2.5-coder:1.5b

Purpose:

- Repository inspection
- Root-cause analysis
- File editing

### qwen2.5-coder:3b / 7b

Purpose:

- Complex repairs
- Multi-file reasoning
- Benchmark execution

## Repair Pipeline

1. Run tests
2. Analyze failures
3. Generate repair plan
4. Create patch
5. Apply changes
6. Re-run tests
7. Evaluate outcome
8. Retry if necessary

## Safety Rules

- Never run git clean
- Never run git reset
- Never discard user changes
- Preserve untracked files
- Require successful tests before completion

## Future Enhancements

- GitHub Issue ingestion
- Automatic branch creation
- Automatic pull-request creation
- Multi-repository execution
- Long-running autonomous jobs
