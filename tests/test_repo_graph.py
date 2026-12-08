from pathlib import Path

from tools.repo_graph import (
    CallEdge,
    RankedModule,
    RepairPlan,
    RepoGraph,
    build_module_dependency_graph,
    build_repair_plan,
    format_repo_context,
    rank_relevant_modules,
    summarize_call_relationships,
    transitive_dependents,
    transitive_dependencies,
)


def _write(base: Path, rel: str, content: str) -> Path:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


# 1. Module discovery: workspace boundaries, excluded dirs, explicit file lists, syntax errors
def test_module_discovery_excludes_ignored_dirs_and_handles_syntax_errors(tmp_path):
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/core.py", "def compute(x):\n    return x + 1\n")
    _write(tmp_path, "pkg/broken.py", "def oops(:\n    pass\n")
    _write(tmp_path, ".venv/lib/site.py", "def ignored():\n    pass\n")
    _write(tmp_path, "__pycache__/cached.py", "def ignored():\n    pass\n")
    _write(tmp_path, ".git/hooks/pre.py", "def ignored():\n    pass\n")

    graph = build_module_dependency_graph(str(tmp_path))
    assert isinstance(graph, RepoGraph)
    assert graph.modules == ["pkg/__init__.py", "pkg/core.py"]
    assert "pkg/broken.py" in graph.syntax_errors
    assert not any(m.startswith((".venv", "__pycache__", ".git")) for m in graph.modules)

    explicit = build_module_dependency_graph(
        str(tmp_path), files=["pkg/core.py", "../outside.py"]
    )
    assert explicit.modules == ["pkg/core.py"]


# 2. Import graph: absolute imports, aliases, package imports, relative imports, ambiguous resolutions
def test_import_graph_resolves_absolute_aliased_package_and_relative_imports(tmp_path):
    _write(tmp_path, "billing/__init__.py", "from .tax import calc_tax\n")
    _write(tmp_path, "billing/tax.py", "def calc_tax(amount, rate):\n    return amount * rate\n")
    _write(
        tmp_path,
        "billing/pricing.py",
        "from . import tax as tax_mod\n"
        "from billing.tax import calc_tax as compute_tax\n"
        "def apply_discount(price, pct):\n"
        "    return price * (1 - pct / 100)\n",
    )
    _write(
        tmp_path,
        "billing/invoice.py",
        "import billing.pricing as pr\n"
        "from billing import calc_tax\n"
        "def total(price, pct, rate):\n"
        "    sub = pr.apply_discount(price, pct)\n"
        "    return sub + calc_tax(sub, rate)\n",
    )

    graph = build_module_dependency_graph(str(tmp_path))
    assert graph.imports_of["billing/__init__.py"] == ["billing/tax.py"]
    assert graph.imports_of["billing/pricing.py"] == ["billing/tax.py"]
    assert sorted(graph.imports_of["billing/invoice.py"]) == [
        "billing/__init__.py",
        "billing/pricing.py",
    ]
    assert sorted(graph.imported_by["billing/tax.py"]) == [
        "billing/__init__.py",
        "billing/pricing.py",
    ]
    # Internal import-binding index retains symbol/module bindings and aliases
    assert "pr" in graph.import_bindings["billing/invoice.py"]
    assert "calc_tax" in graph.import_bindings["billing/invoice.py"]


def test_import_graph_skips_ambiguous_bare_module_matches(tmp_path):
    _write(tmp_path, "svc_a/util.py", "def helper():\n    return 1\n")
    _write(tmp_path, "svc_b/util.py", "def helper():\n    return 2\n")
    _write(
        tmp_path,
        "consumer.py",
        "from util import helper\n\ndef run():\n    return helper()\n",
    )

    graph = build_module_dependency_graph(str(tmp_path))
    assert graph.imports_of["consumer.py"] == []


# 3. Dependency traversal: deterministic ordering, cycles, direct vs transitive results
def test_dependency_traversal_handles_cycles_and_separates_direct_from_transitive(tmp_path):
    _write(tmp_path, "a.py", "import b\n")
    _write(tmp_path, "b.py", "import c\n")
    _write(tmp_path, "c.py", "import a\n")  # cycle a -> b -> c -> a

    graph = build_module_dependency_graph(str(tmp_path))

    deps = transitive_dependencies(graph, "a.py")
    assert deps == {"direct": ["b.py"], "transitive": ["b.py", "c.py"]}

    rev = transitive_dependents(graph, "c.py")
    assert rev == {"direct": ["b.py"], "transitive": ["b.py", "a.py"]}


# 4. Call relationships: imported aliases, qualified methods, class-aware resolution, unresolved/ambiguous
def test_summarize_call_relationships_resolves_cross_module_functions_and_methods(tmp_path):
    _write(
        tmp_path,
        "pricing.py",
        "def apply_discount(price, pct):\n"
        "    return price * (1 - pct / 100)\n\n"
        "class TaxEngine:\n"
        "    def compute(self, amount):\n"
        "        return amount * 0.05\n",
    )
    _write(
        tmp_path,
        "invoice.py",
        "from pricing import apply_discount as disc, TaxEngine\n\n"
        "class InvoiceBuilder:\n"
        "    def build(self, price, pct):\n"
        "        sub = disc(price, pct)\n"
        "        eng = TaxEngine()\n"
        "        return sub + eng.compute(sub) + unknown_helper(sub)\n",
    )

    graph = build_module_dependency_graph(str(tmp_path))
    edges = summarize_call_relationships(str(tmp_path), graph=graph)
    assert all(isinstance(e, CallEdge) for e in edges)

    pairs = {(e.caller_module, e.caller_symbol, e.callee_module, e.callee_symbol) for e in edges}
    assert ("invoice.py", "InvoiceBuilder.build", "pricing.py", "apply_discount") in pairs
    assert ("invoice.py", "InvoiceBuilder.build", "pricing.py", "TaxEngine") in pairs
    assert ("invoice.py", "InvoiceBuilder.build", "pricing.py", "TaxEngine.compute") in pairs
    assert not any(e.callee_symbol == "unknown_helper" for e in edges)


# 5. Failure ranking: traceback matches, failing symbols, dependency distance, call edges, stability
def test_rank_relevant_modules_prioritizes_failing_callee_and_explains_reasons(tmp_path):
    _write(
        tmp_path,
        "pricing.py",
        "def apply_discount(price, discount_pct):\n"
        "    return round(price - discount_pct, 2)\n",
    )
    _write(
        tmp_path,
        "invoice.py",
        "from pricing import apply_discount\n\n"
        "def calculate_invoice_total(price, discount_pct, tax_rate):\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted * (1 + tax_rate), 2)\n",
    )
    _write(
        tmp_path,
        "unrelated.py",
        "def format_currency(val):\n"
        "    return f'${val:.2f}'\n",
    )
    _write(
        tmp_path,
        "test_billing.py",
        "from pricing import apply_discount\n"
        "from invoice import calculate_invoice_total\n\n"
        "def test_apply_discount():\n"
        "    assert apply_discount(200.0, 10.0) == 180.0\n\n"
        "def test_calculate_invoice_total():\n"
        "    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n",
    )

    failure = (
        "=================================== FAILURES ===================================\n"
        "_____________________________ test_apply_discount ______________________________\n"
        "test_billing.py:5: in test_apply_discount\n"
        "    assert apply_discount(200.0, 10.0) == 180.0\n"
        "E   assert 190.0 == 180.0\n"
        "_________________________ test_calculate_invoice_total _________________________\n"
        "test_billing.py:8: in test_calculate_invoice_total\n"
        "    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "E   assert 199.5 == 189.0\n"
        "FAILED test_billing.py::test_apply_discount - assert 190.0 == 180.0\n"
        "FAILED test_billing.py::test_calculate_invoice_total - assert 199.5 == 189.0\n"
    )

    graph = build_module_dependency_graph(str(tmp_path))
    edges = summarize_call_relationships(str(tmp_path), graph=graph)
    ranked_1 = rank_relevant_modules(graph, edges, failure)
    ranked_2 = rank_relevant_modules(graph, edges, failure)

    assert ranked_1 == ranked_2
    assert all(isinstance(r, RankedModule) for r in ranked_1)
    assert [r.module for r in ranked_1[:2]] == ["pricing.py", "invoice.py"]
    assert "unrelated.py" not in [r.module for r in ranked_1[:2]]
    assert ranked_1[0].score > ranked_1[1].score
    assert len(ranked_1[0].reasons) >= 1


# 6. Layer 3: Repair planning, callee-first repair ordering, and bounded impacted-module context
def test_build_repair_plan_orders_three_module_chain_callee_first_and_formats_context(tmp_path):
    _write(
        tmp_path,
        "tax.py",
        "def calc_tax(amount, rate):\n"
        "    return amount * rate * 100\n",
    )
    _write(
        tmp_path,
        "pricing.py",
        "def apply_discount(price, pct):\n"
        "    return price * (1 - pct / 100)\n",
    )
    _write(
        tmp_path,
        "billing.py",
        "from pricing import apply_discount\n"
        "from tax import calc_tax\n\n"
        "def build_total(price, pct, rate):\n"
        "    sub = apply_discount(price, pct)\n"
        "    return sub + calc_tax(sub, rate)\n",
    )
    _write(
        tmp_path,
        "unrelated.py",
        "def noop():\n"
        "    return None\n",
    )

    failure = (
        "=================================== FAILURES ===================================\n"
        "_______________________________ test_calc_tax __________________________________\n"
        "test_billing.py:5: in test_calc_tax\n"
        "    assert calc_tax(180.0, 0.05) == 9.0\n"
        "E   assert 900.0 == 9.0\n"
        "_____________________________ test_build_total _________________________________\n"
        "test_billing.py:9: in test_build_total\n"
        "    assert build_total(200.0, 10.0, 0.05) == 189.0\n"
        "E   assert 1080.0 == 189.0\n"
        "FAILED test_billing.py::test_calc_tax - assert 900.0 == 9.0\n"
        "FAILED test_billing.py::test_build_total - assert 1080.0 == 189.0\n"
    )

    plan = build_repair_plan(str(tmp_path), failure, max_modules=4, budget=1600)
    assert isinstance(plan, RepairPlan)
    assert plan.primary_target == "tax.py"
    # Both upstream callees (tax.py highest-scored, pricing.py transitive callee) precede caller billing.py
    assert [t.module for t in plan.ordered_targets] == ["tax.py", "pricing.py", "billing.py"]
    assert "unrelated.py" not in [t.module for t in plan.ordered_targets]

    # Impacted-module context surfaces primary target + caller reference cleanly
    assert "Primary target: tax.py" in plan.impacted_context
    assert "billing.py:" in plan.impacted_context
    assert "build_total -> tax.py::calc_tax" in plan.impacted_context
    assert "unrelated.py" not in plan.impacted_context

    # Deterministic & character-budget bounded
    assert plan == build_repair_plan(str(tmp_path), failure, max_modules=4, budget=1600)
    tight = format_repo_context(str(tmp_path), failure, budget=140)
    assert len(tight) <= 140
    assert tight != ""


# 7. Prompt integration: _build_repo_context() and build_function_prompt(..., repo_context=...)
def test_build_repo_context_skips_single_module_and_includes_multimodule_architecture(tmp_path):
    from agent import _build_repo_context, build_function_prompt

    # Single-module workspace returns empty context (no noise for single-file tasks)
    _write(tmp_path, "solo.py", "def add(a, b):\n    return a - b\n")
    _write(tmp_path, "test_solo.py", "from solo import add\ndef test_add():\n    assert add(1, 2) == 3\n")
    assert _build_repo_context(str(tmp_path), "FAILED test_solo.py::test_add\nsolo.py:2: in add\n") == ""

    # Multi-module workspace returns bounded architectural summary & renders inside build_function_prompt
    _write(tmp_path, "tax.py", "def calc_tax(amount, rate):\n    return amount * rate * 100\n")
    _write(
        tmp_path,
        "billing.py",
        "from tax import calc_tax\n\n"
        "def total(amount, rate):\n"
        "    return amount + calc_tax(amount, rate)\n",
    )
    failure = (
        "FAILED test_billing.py::test_calc_tax - assert 500.0 == 5.0\n"
        "tax.py:2: in calc_tax\n"
        "    return amount * rate * 100\n"
    )
    ctx = _build_repo_context(str(tmp_path), failure)
    assert "Primary target: tax.py" in ctx
    assert "total -> tax.py::calc_tax" in ctx

    prompt = build_function_prompt(
        "tax.py",
        "calc_tax",
        "def calc_tax(amount, rate):\n    return amount * rate * 100\n",
        "def test_calc_tax():\n    assert calc_tax(100.0, 0.05) == 5.0\n",
        failure,
        repo_context=ctx,
    )
    assert "Repository dependency & call context (read-only architectural overview):" in prompt
    assert "Primary target: tax.py" in prompt


def test_format_repo_context_flags_unused_callee_parameter(tmp_path):
    from tools.repo_graph import format_repo_context

    (tmp_path / "storage.py").write_text(
        "class BucketStore:\n"
        "    def __init__(self):\n"
        "        self._records = {}\n"
        "    def save(self, tenant_id, record, now=None):\n"
        "        self._records[tenant_id] = record\n",
        encoding="utf-8",
    )
    (tmp_path / "limiter.py").write_text(
        "from storage import BucketStore\n"
        "class TenantLimiter:\n"
        "    def __init__(self):\n"
        "        self.store = BucketStore()\n"
        "    def allow(self, tenant_id, now=0.0):\n"
        "        self.store.save(tenant_id, None, now=now)\n",
        encoding="utf-8",
    )
    failure = "= FAILURES =\nFAILED test_limiter.py::test_allow\nlimiter.py:6: AssertionError\n"
    ctx = format_repo_context(str(tmp_path), failure)
    assert "Unused callee parameters: storage.py::BucketStore.save ignores parameter 'now'" in ctx


def test_repair_bootstrap_includes_repo_graph_unused_callee_hint_when_enabled(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import agent

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "storage.py").write_text(
        "class BucketStore:\n"
        "    def __init__(self):\n"
        "        self._records = {}\n"
        "    def save(self, tenant_id, record, now=None):\n"
        "        self._records[tenant_id] = record\n",
        encoding="utf-8",
    )
    (workspace / "limiter.py").write_text(
        "from storage import BucketStore\n"
        "class TenantLimiter:\n"
        "    def __init__(self):\n"
        "        self.store = BucketStore()\n"
        "    def allow(self, tenant_id, now=0.0):\n"
        "        self.store.save(tenant_id, None, now=now)\n"
        "        return False\n",
        encoding="utf-8",
    )
    (workspace / "test_limiter.py").write_text(
        "from limiter import TenantLimiter\n"
        "def test_allow():\n"
        "    assert TenantLimiter().allow('t1', now=1.0) is True\n",
        encoding="utf-8",
    )

    class StopAfterFirstCall(Exception):
        pass

    captured = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        raise StopAfterFirstCall

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    answers = iter(["Fix TenantLimiter.allow so test_limiter.py passes.", str(workspace)])
    monkeypatch.setenv("ENABLE_REPO_GRAPH", "1")
    monkeypatch.setenv("ENABLE_REPAIR_PLAN", "0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    try:
        agent.run_coding_agent()
    except StopAfterFirstCall:
        pass

    assert len(captured) == 1
    first_prompt = "\n".join(str(m.get("content", "")) for m in captured[0]["messages"])
    assert "CROSS-MODULE CALL & DEPENDENCY CONTEXT:" in first_prompt
    assert "Unused callee parameters: storage.py::BucketStore.save ignores parameter 'now'" in first_prompt


def test_format_repo_context_preserves_unused_callee_warning_under_tight_budget(tmp_path):
    from tools.repo_graph import format_repo_context

    (tmp_path / "storage.py").write_text(
        "DEFAULT_CAPACITY = 5\n"
        "class BucketStore:\n"
        "    def __init__(self):\n"
        "        self._records = {}\n"
        "    def get_or_create(self, tenant_id, now, initial_tokens=DEFAULT_CAPACITY):\n"
        "        return self._records.get(tenant_id)\n"
        "    def save(self, tenant_id, record, now=None):\n"
        "        self._records[tenant_id] = record\n",
        encoding="utf-8",
    )
    (tmp_path / "limiter.py").write_text(
        "from storage import BucketStore\n"
        "class TenantLimiter:\n"
        "    def __init__(self):\n"
        "        self.store = BucketStore()\n"
        "    def allow(self, tenant_id, now=0.0):\n"
        "        self.store.save(tenant_id, None, now=now)\n",
        encoding="utf-8",
    )
    failure = "= FAILURES =\nFAILED test_limiter.py::test_allow\nlimiter.py:6: AssertionError\n"
    ctx = format_repo_context(str(tmp_path), failure, budget=650)
    assert "Unused callee parameters: storage.py::BucketStore.save ignores parameter 'now'" in ctx


def test_format_repo_context_honors_explicit_target_and_normalizes_paths(tmp_path):
    from tools.repo_graph import format_repo_context

    (tmp_path / "rate_table.py").write_text(
        "TIER_RATES = {'GOLD': 15.0, 'SILVER': 12.5}\n"
        "def lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n"
        "    if tier_code not in TIER_RATES:\n"
        "        raise KeyError(f'Unknown tier code: {tier_code}')\n"
        "    return TIER_RATES[tier_code]\n",
        encoding="utf-8",
    )
    (tmp_path / "subtotal.py").write_text(
        "from rate_table import lookup_tier_surcharge\n"
        "def compute_tier_total(tier_code: str, base_price: float) -> float:\n"
        "    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)\n",
        encoding="utf-8",
    )
    (tmp_path / "checkout.py").write_text(
        "from subtotal import compute_tier_total\n"
        "def finalize_order(tier: str, base_price: float) -> float:\n"
        "    normalized = tier.strip().lower()\n"
        "    return compute_tier_total(normalized, base_price)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_checkout_2hop.py").write_text(
        "from checkout import finalize_order\n"
        "def test_finalize_order_gold():\n"
        "    assert finalize_order('gold', 200.0) == 215.0\n",
        encoding="utf-8",
    )

    failure = (
        "= FAILURES =\n"
        "test_checkout_2hop.py:3: in test_finalize_order_gold\n"
        "checkout.py:4: in finalize_order\n"
        "subtotal.py:3: in compute_tier_total\n"
        "rate_table.py:4: in lookup_tier_surcharge\n"
        "E   KeyError: 'Unknown tier code: gold'\n"
    )

    default_ctx = format_repo_context(str(tmp_path), failure)
    assert "Primary target: rate_table.py" in default_ctx

    rel_ctx = format_repo_context(str(tmp_path), failure, target="checkout.py")
    assert "Primary target: checkout.py" in rel_ctx
    assert "finalize_order" in rel_ctx
    assert "subtotal.py" in rel_ctx and "rate_table.py" in rel_ctx

    abs_ctx = format_repo_context(str(tmp_path), failure, target=str(tmp_path / "checkout.py"))
    assert abs_ctx == rel_ctx


def test_name_error_ranks_module_defining_constant_assignment(tmp_path):
    from tools.repo_graph import (
        _extract_failure_signals,
        build_module_dependency_graph,
        rank_relevant_modules,
    )

    (tmp_path / "rate_table.py").write_text(
        "TIER_RATES = {'GOLD': 15.0, 'SILVER': 12.5}\n"
        "def lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n"
        "    return TIER_RATES[tier_code]\n",
        encoding="utf-8",
    )
    (tmp_path / "checkout.py").write_text(
        "def finalize_order(tier: str, base_price: float) -> float:\n"
        "    return base_price + TIER_RATES[tier.upper()]\n",
        encoding="utf-8",
    )
    (tmp_path / "test_checkout.py").write_text(
        "from checkout import finalize_order\n"
        "def test_finalize_order():\n"
        "    assert finalize_order('gold', 200.0) == 215.0\n",
        encoding="utf-8",
    )

    graph = build_module_dependency_graph(str(tmp_path))
    assert "TIER_RATES" in graph.defined_assignments.get("rate_table.py", [])

    failure = (
        "= FAILURES =\n"
        "test_checkout.py:3: in test_finalize_order\n"
        "checkout.py:2: in finalize_order\n"
        "E   NameError: name 'TIER_RATES' is not defined\n"
    )
    _, symbols = _extract_failure_signals(failure)
    assert "TIER_RATES" in symbols

    ranked = {r.module: r for r in rank_relevant_modules(graph, [], failure)}
    assert "rate_table.py" in ranked
    assert ranked["rate_table.py"].score > 0
    assert any("TIER_RATES" in reason for reason in ranked["rate_table.py"].reasons)
