MODEL ?= qwen2.5-coder:1.5b
export LLM_MODEL := $(MODEL)

.PHONY: help check-net check-local pull-model test benchmark benchmark-auto benchmark-multifile benchmark-multifile-3 ci-local run clean

PYTHON    := .venv/bin/python
PYTEST    := $(PYTHON) -m pytest
MODEL     ?= $(MODEL)
BENCH_DIR := /tmp/benchmark_project

help:
	@echo "AutoGPT Autonomous Coding Agent — Available Targets:"
	@echo "  make check-local     Verify local Ollama daemon and confirm $(MODEL) is available"
	@echo "  make check-net       Verify IPv4 DNS & TLS handshake to registry.ollama.ai"
	@echo "  make pull-model      Check external network and pull $(MODEL)"
	@echo "  make test            Compile source files and run unit/sanity checks"
	@echo "  make benchmark       Create failing pytest fixture in $(BENCH_DIR) and verify harness"
	@echo "  make benchmark-auto  Run full non-interactive agent repair loop and assert green pytest"
	@echo "  make run             Verify local Ollama and launch agent.py"
	@echo "  make clean           Remove temporary benchmark files and Python caches"

check-local:
	@echo "[1/2] Ensuring local Ollama daemon is running..."
	@if [ -x scripts/ensure_env.sh ]; then ./scripts/ensure_env.sh; fi
	@curl -sf --max-time 3 http://127.0.0.1:11434/ >/dev/null && echo "  ✓ Ollama API online (127.0.0.1:11434)" || (echo "  ✗ Ollama API offline"; exit 1)
	@echo "[2/2] Checking local model registry..."
	@ollama list | grep -q "$(MODEL)" && echo "  ✓ Model $(MODEL) is ready" || (echo "  ⚠ Model $(MODEL) not found locally (run 'make pull-model')"; exit 1)

check-net:
	@echo "[1/2] Verifying IPv4 DNS & TLS handshake to registry.ollama.ai..."
	@curl -4 -sI --connect-timeout 8 --max-time 15 https://registry.ollama.ai/v2/ >/dev/null && echo "  ✓ Registry reachable over IPv4" || (echo "  ✗ Registry unreachable (check VPN/firewall or IPv4 DNS)"; exit 1)
	@echo "[2/2] Verifying local Ollama API..."
	@curl -sf --max-time 3 http://127.0.0.1:11434/ >/dev/null && echo "  ✓ Ollama API online" || (echo "  ✗ Ollama API offline"; exit 1)

pull-model: check-net
	@echo "Pulling $(MODEL)..."
	@ollama pull $(MODEL)
	@ollama list

test:
	@echo "[1/2] Byte-compiling Python modules..."
	@$(PYTHON) -m py_compile agent.py config.py memory/memory.py tools/*.py
	@echo "  ✓ Syntax check passed"
	@echo "[2/2] Running tool & memory sanity checks..."
	@$(PYTHON) -c "from tools.registry import dispatch_tool; from tools.project_tools import tree_view; assert len(tree_view('.')) > 0; print('  ✓ Tool registry & tree_view passed')"
	@if [ -d tests ]; then $(PYTEST) tests; fi

benchmark:
	@echo "[1/3] Initializing clean benchmark fixture at $(BENCH_DIR)..."
	@rm -rf $(BENCH_DIR)
	@mkdir -p $(BENCH_DIR)
	@git init -q $(BENCH_DIR)
	@git -C $(BENCH_DIR) config user.email "agent@local.dev"
	@git -C $(BENCH_DIR) config user.name "AutoGPT Agent"
	@printf 'def add(a: int, b: int) -> int:\n    return a + b\n\ndef multiply(a: int, b: int) -> int:\n    # Intentional bug: addition instead of multiplication\n    return a + b\n' > $(BENCH_DIR)/calculator.py
	@printf 'from calculator import add, multiply\n\ndef test_add():\n    assert add(2, 3) == 5\n\ndef test_multiply():\n    assert multiply(3, 4) == 12\n' > $(BENCH_DIR)/test_calculator.py
	@git -C $(BENCH_DIR) add -A && git -C $(BENCH_DIR) commit -qm "chore: initial buggy fixture"
	@echo "  ✓ Git-initialized fixture created at $(BENCH_DIR)"
	@echo "[2/3] Verifying baseline pytest failure capture via run_command..."
	@$(PYTHON) -c "from tools.git_agent_tools import run_command; res = run_command('pytest', cwd='$(BENCH_DIR)'); assert res['exit_code'] == 1, f'Expected exit code 1, got {res[\"exit_code\"]}'; assert 'AssertionError' in res['stdout']; print('  ✓ Baseline failure captured (exit_code=1, AssertionError detected)')"
	@echo "[3/3] Ready. Run 'make run' and enter:"
	@echo "  Task: Run pytest in $(BENCH_DIR), fix the bug in calculator.py using patch_file, and verify tests pass."
	@echo "  Working Dir: $(BENCH_DIR)"

benchmark-auto: check-local
	@$(PYTHON) benchmarks/runner.py single_file --workdir $(BENCH_DIR)

run: check-local
	@$(PYTHON) agent.py

clean:
	@rm -rf $(BENCH_DIR) __pycache__ */__pycache__ .pytest_cache
	@echo "✓ Cleaned benchmark directory and caches"


MULTIFILE_DIR := /tmp/benchmark_multifile

benchmark-multifile: check-local
	@$(PYTHON) benchmarks/runner.py multifile_2 --workdir $(MULTIFILE_DIR)

MULTIFILE3_DIR := /tmp/benchmark_multifile3

benchmark-multifile-3: check-local
	@$(PYTHON) benchmarks/runner.py multifile_3 --workdir $(MULTIFILE3_DIR)

STATEFUL_DIR := /tmp/benchmark_stateful

benchmark-stateful: check-local
	@$(PYTHON) benchmarks/runner.py stateful --workdir $(STATEFUL_DIR)

TWO_HOP_DIR := /tmp/benchmark_2hop

benchmark-2hop: check-local
	@$(PYTHON) benchmarks/runner.py twohop --workdir $(TWO_HOP_DIR)

ci-local: test benchmark-auto
	@echo "  ✓ CI-LOCAL PASSED: Unit tests and single-file TDD benchmark green!"
