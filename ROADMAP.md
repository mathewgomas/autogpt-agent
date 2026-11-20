# Roadmap

## Stage A: Tooling and Repository Inspection ✅

Completed

### Goals

- Repository scanning
- File discovery
- Test discovery
- Search capabilities
- Tool dispatch framework

### Results

- Repository inspection implemented
- Tool registry operational
- Automated test execution working
- Model routing established

---

## Stage B: Autonomous Repair ✅

Completed

### Goals

- Failure analysis
- Patch generation
- Automated repair cycles
- AST rewrite fallback
- Benchmark validation

### Results

- Repair loop operational
- Multi-file repair support added
- Resolver improvements merged
- AST rewrite fallback implemented
- Benchmark suite passing

---

## Stage C: GitHub Issue → Fix → PR Workflow

In Progress

### Goals

- Read GitHub issues automatically
- Reproduce failures
- Create repair branches
- Generate patches
- Run validation tests
- Open pull requests automatically

### Deliverables

- GitHub API integration
- Issue ingestion pipeline
- Branch management
- Pull request generation
- PR summary generation

### Success Criteria

- Agent can move from issue to validated PR with minimal human input

---

## Stage D: Multi-Repository Autonomous Operation

Planned

### Goals

- Manage multiple repositories
- Prioritize work automatically
- Schedule repair jobs
- Track long-running tasks
- Maintain repository-specific memory

### Deliverables

- Repository queue
- Persistent task tracking
- Cross-repository benchmarking
- Dashboard and reporting

### Success Criteria

- Agent can operate continuously across multiple projects

---

## Long-Term Vision

Build an autonomous software engineering agent that:

1. Reads issues
2. Investigates failures
3. Modifies code
4. Runs validation suites
5. Creates pull requests
6. Reports results
7. Repeats continuously

while preserving user changes and maintaining repository safety.
