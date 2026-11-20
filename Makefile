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

benchmark-auto: check-local benchmark
	@echo "[1/2] Executing autonomous agent against $(BENCH_DIR)..."
	@printf 'Run pytest in $(BENCH_DIR), fix the bug in calculator.py using patch_file, and verify tests pass.\n$(BENCH_DIR)\nn\n' | $(PYTHON) agent.py
	@echo "[2/2] Asserting green pytest suite post-execution..."
	@$(PYTEST) -q $(BENCH_DIR) && echo "  ✓ BENCHMARK PASSED: Autonomous agent fixed calculator.py and verified tests!" || (echo "  ✗ BENCHMARK FAILED: pytest did not pass"; exit 1)

run: check-local
	@$(PYTHON) agent.py

clean:
	@rm -rf $(BENCH_DIR) __pycache__ */__pycache__ .pytest_cache
	@echo "✓ Cleaned benchmark directory and caches"


MULTIFILE_DIR := /tmp/benchmark_multifile

benchmark-multifile: check-local
	@echo "[1/3] Initializing 2-module benchmark fixture at $(MULTIFILE_DIR)..."
	@rm -rf $(MULTIFILE_DIR) && mkdir -p $(MULTIFILE_DIR)
	@printf 'def apply_discount(price: float, discount_pct: float) -> float:\n    # Bug: subtracts raw percentage instead of proportional discount\n    return round(price - discount_pct, 2)\n' > $(MULTIFILE_DIR)/pricing.py
	@printf 'from pricing import apply_discount\n\ndef calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n    discounted = apply_discount(price, discount_pct)\n    # Bug: ignores tax_rate completely\n    return round(discounted, 2)\n' > $(MULTIFILE_DIR)/invoice.py
	@printf 'from pricing import apply_discount\nfrom invoice import calculate_invoice_total\n\ndef test_apply_discount():\n    assert apply_discount(200.0, 10.0) == 180.0\n\ndef test_calculate_invoice_total():\n    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n' > $(MULTIFILE_DIR)/test_billing.py
	@printf '__pycache__/\n*.pyc\n' > $(MULTIFILE_DIR)/.gitignore && git -C $(MULTIFILE_DIR) init -q && git -C $(MULTIFILE_DIR) config user.email "agent@local" && git -C $(MULTIFILE_DIR) config user.name "AutoGPT"
	@git -C $(MULTIFILE_DIR) add . && git -C $(MULTIFILE_DIR) commit -q -m "Initial buggy billing modules"
	@echo "[2/3] Verifying baseline multi-file pytest failure capture..."
	@$(PYTHON) -c 'import json; from tools.registry import dispatch_tool; res = dispatch_tool("run_command", {"command": "pytest", "cwd": "$(MULTIFILE_DIR)"}); assert res["exit_code"] == 1; print("  ✓ Baseline multi-file failures captured (2 failing tests)")'
	@curl -sf http://127.0.0.1:11434/api/generate -d '{"model":"$(MODEL)","keep_alive":"30m"}' >/dev/null || true
	@echo "[3/3] Executing autonomous agent across pricing.py and invoice.py..."
	@printf "Run pytest in $(MULTIFILE_DIR), fix the bugs in pricing.py and invoice.py, and verify tests pass.\n$(MULTIFILE_DIR)\nn\n" | $(PYTHON) agent.py
	@echo "[4/4] Asserting green pytest suite across both modules..."
	@$(PYTEST) $(MULTIFILE_DIR) && echo "  ✓ BENCHMARK-MULTIFILE PASSED: Autonomous agent fixed pricing.py and invoice.py!" || (echo "  ✗ BENCHMARK-MULTIFILE FAILED: pytest did not pass" && exit 1)

MULTIFILE3_DIR := /tmp/benchmark_multifile3

benchmark-multifile-3: check-local
	@echo "[1/4] Initializing 3-module dependency benchmark fixture at $(MULTIFILE3_DIR)..."
	@rm -rf $(MULTIFILE3_DIR) && mkdir -p $(MULTIFILE3_DIR)
	@printf 'def calculate_tax(amount: float, tax_rate: float) -> float:\n    # Bug: multiplies by 100 instead of using decimal tax_rate directly\n    return round(amount * tax_rate * 100, 2)\n' > $(MULTIFILE3_DIR)/tax.py
	@printf 'def apply_discount(price: float, discount_pct: float) -> float:\n    return round(price * (1 - discount_pct / 100), 2)\n' > $(MULTIFILE3_DIR)/pricing.py
	@printf 'from pricing import apply_discount\nfrom tax import calculate_tax\n\ndef calculate_final_bill(price: float, discount_pct: float, tax_rate: float) -> float:\n    discounted = apply_discount(price, discount_pct)\n    # Bug: subtracts tax instead of adding tax\n    return round(discounted - calculate_tax(discounted, tax_rate), 2)\n' > $(MULTIFILE3_DIR)/billing.py
	@printf 'from pricing import apply_discount\nfrom tax import calculate_tax\nfrom billing import calculate_final_bill\n\ndef test_apply_discount():\n    assert apply_discount(200.0, 10.0) == 180.0\n\ndef test_calculate_tax():\n    assert calculate_tax(180.0, 0.05) == 9.0\n\ndef test_calculate_final_bill():\n    assert calculate_final_bill(200.0, 10.0, 0.05) == 189.0\n' > $(MULTIFILE3_DIR)/test_billing_chain.py
	@printf '__pycache__/\n*.pyc\n' > $(MULTIFILE3_DIR)/.gitignore && git -C $(MULTIFILE3_DIR) init -q && git -C $(MULTIFILE3_DIR) config user.email "agent@local" && git -C $(MULTIFILE3_DIR) config user.name "AutoGPT"
	@git -C $(MULTIFILE3_DIR) add . && git -C $(MULTIFILE3_DIR) commit -q -m "Initial 3-module buggy billing chain"
	@echo "[2/4] Verifying baseline 3-module pytest failure capture..."
	@$(PYTHON) -c 'from tools.registry import dispatch_tool; res = dispatch_tool("run_command", {"command": "pytest", "cwd": "$(MULTIFILE3_DIR)"}); assert res["exit_code"] == 1; print("  ✓ Baseline 3-module failures captured")'
	@curl -sf http://127.0.0.1:11434/api/generate -d '{"model":"$(MODEL)","keep_alive":"30m"}' >/dev/null || true
	@echo "[3/4] Executing autonomous agent across tax.py, pricing.py, and billing.py..."
	@printf "Run pytest in $(MULTIFILE3_DIR), fix the bugs in tax.py and billing.py, and verify tests pass.\n$(MULTIFILE3_DIR)\nn\n" | $(PYTHON) agent.py
	@echo "[4/4] Asserting green pytest suite across all 3 modules..."
	@$(PYTEST) $(MULTIFILE3_DIR) && echo "  ✓ BENCHMARK-MULTIFILE-3 PASSED: Autonomous agent fixed the 3-module dependency chain!" || (echo "  ✗ BENCHMARK-MULTIFILE-3 FAILED: pytest did not pass" && exit 1)

STATEFUL_DIR := /tmp/benchmark_stateful

benchmark-stateful: check-local
	@echo "[1/4] Initializing stateful TokenBucket benchmark fixture at $(STATEFUL_DIR)..."
	@rm -rf $(STATEFUL_DIR) && mkdir -p $(STATEFUL_DIR)
	@printf 'class TokenBucket:\n    def __init__(self, capacity: int, refill_per_sec: float) -> None:\n        self.capacity = capacity\n        self.refill_per_sec = refill_per_sec\n        self.tokens = float(capacity)\n        self.last_ts = 0.0\n\n    def consume(self, amount: int, now: float) -> bool:\n        elapsed = max(0.0, now - self.last_ts)\n        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n        if self.tokens >= amount:\n            self.tokens -= amount\n            return True\n        return False\n' > $(STATEFUL_DIR)/rate_limiter.py
	@printf 'from rate_limiter import TokenBucket\n\ndef test_token_bucket_multi_call_refill():\n    bucket = TokenBucket(10, 1.0)\n    assert bucket.consume(8, now=0.0) is True\n    assert bucket.consume(4, now=2.0) is True\n    assert bucket.consume(2, now=2.0) is False\n' > $(STATEFUL_DIR)/test_rate_limiter.py
	@printf '__pycache__/\n*.pyc\n' > $(STATEFUL_DIR)/.gitignore && git -C $(STATEFUL_DIR) init -q && git -C $(STATEFUL_DIR) config user.email "agent@local" && git -C $(STATEFUL_DIR) config user.name "AutoGPT"
	@git -C $(STATEFUL_DIR) add . && git -C $(STATEFUL_DIR) commit -q -m "Initial buggy stateful TokenBucket"
	@echo "[2/4] Verifying baseline stateful pytest failure capture..."
	@$(PYTHON) -c 'from tools.registry import dispatch_tool; res = dispatch_tool("run_command", {"command": "pytest", "cwd": "$(STATEFUL_DIR)"}); assert res["exit_code"] == 1; print("  ✓ Baseline stateful failure captured")'
	@curl -sf http://127.0.0.1:11434/api/generate -d '{"model":"$(MODEL)","keep_alive":"30m"}' >/dev/null || true
	@echo "[3/4] Executing autonomous agent on rate_limiter.py..."
	@printf "Run pytest in $(STATEFUL_DIR), fix the bugs in rate_limiter.py, and verify tests pass.\n$(STATEFUL_DIR)\nn\n" | $(PYTHON) agent.py
	@echo "[4/4] Asserting green pytest suite on stateful TokenBucket..."
	@$(PYTEST) $(STATEFUL_DIR) && echo "  ✓ BENCHMARK-STATEFUL PASSED: Autonomous agent fixed TokenBucket!" || (echo "  ✗ BENCHMARK-STATEFUL FAILED: pytest did not pass" && exit 1)

TWO_HOP_DIR := /tmp/benchmark_2hop

benchmark-2hop: check-local
	@echo "[1/4] Initializing 2-hop hidden-dependency benchmark fixture (v4) at $(TWO_HOP_DIR)..."
	@rm -rf $(TWO_HOP_DIR) && mkdir -p $(TWO_HOP_DIR)
	@printf 'TIER_RATES = {"GOLD": 0.075, "SILVER": 0.125, "BASIC": 0.18}\n\ndef lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n    if tier_code not in TIER_RATES:\n        raise KeyError(f"Unknown tier code: {tier_code}")\n    return round(net_amount * TIER_RATES[tier_code], 2)\n' > $(TWO_HOP_DIR)/rate_table.py
	@printf 'from rate_table import lookup_tier_surcharge\n\ndef compute_tier_total(tier_code: str, base_price: float) -> float:\n    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)\n' > $(TWO_HOP_DIR)/subtotal.py
	@printf 'from subtotal import compute_tier_total\n\ndef finalize_order(tier: str, base_price: float) -> float:\n    normalized = tier.strip().lower()\n    return compute_tier_total(normalized, base_price)\n' > $(TWO_HOP_DIR)/checkout.py
	@printf 'from checkout import finalize_order\n\ndef test_finalize_order_gold():\n    assert finalize_order("gold", 200.0) == 215.0\n\ndef test_finalize_order_silver():\n    assert finalize_order("silver", 100.0) == 112.5\n' > $(TWO_HOP_DIR)/test_checkout_2hop.py
	@printf '__pycache__/\n*.pyc\n' > $(TWO_HOP_DIR)/.gitignore && git -C $(TWO_HOP_DIR) init -q && git -C $(TWO_HOP_DIR) config user.email "agent@local" && git -C $(TWO_HOP_DIR) config user.name "AutoGPT"
	@git -C $(TWO_HOP_DIR) add . && git -C $(TWO_HOP_DIR) commit -q -m "Initial 2-hop checkout chain (v4)"
	@echo "[2/4] Verifying baseline 2-hop pytest failure capture..."
	@$(PYTHON) -c 'from tools.registry import dispatch_tool; res = dispatch_tool("run_command", {"command": "pytest", "cwd": "$(TWO_HOP_DIR)"}); assert res["exit_code"] == 1; print("  ✓ Baseline 2-hop failure captured")'
	@curl -sf http://127.0.0.1:11434/api/generate -d '{"model":"$(MODEL)","keep_alive":"30m"}' >/dev/null || true
	@echo "[3/4] Executing autonomous agent on checkout.py..."
	@printf "Run pytest in $(TWO_HOP_DIR), fix the bug in checkout.py, and verify tests pass.\n$(TWO_HOP_DIR)\nn\n" | $(PYTHON) agent.py
	@echo "[4/4] Asserting green pytest suite across 2-hop chain..."
	@$(PYTEST) $(TWO_HOP_DIR) && echo "  ✓ BENCHMARK-2HOP PASSED: Autonomous agent fixed checkout.py!" || (echo "  ✗ BENCHMARK-2HOP FAILED: pytest did not pass" && exit 1)

ci-local: test benchmark-auto
	@echo "  ✓ CI-LOCAL PASSED: Unit tests and single-file TDD benchmark green!"
