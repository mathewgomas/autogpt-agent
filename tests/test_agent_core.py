import os
from pathlib import Path

from agent import extract_mentioned_files
from memory.memory import MEMORY_FILE, load_recent_memories, save_memory
from tools.file_tools import patch_file, read_file, write_file
from tools.project_tools import tree_view
from tools.registry import dispatch_tool


def test_write_file_ast_guard_rejects_broken_python(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    res = write_file(str(target), "def broken_func(:\n    pass\n")
    assert "Rejected write" in res
    assert not target.exists()


def test_write_and_read_file_valid_python(tmp_path: Path) -> None:
    target = tmp_path / "valid.py"
    code = "def greet(name: str) -> str:\n    return f'Hello, {name}'\n"
    write_res = write_file(str(target), code)
    assert "Successfully wrote" in write_res
    assert read_file(str(target)) == code


def test_patch_file_applies_surgical_fix_and_validates_syntax(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    write_file(str(target), "def multiply(a: int, b: int) -> int:\n    return a + b\n")

    # 1. Reject patch with invalid syntax
    bad_patch = patch_file(str(target), "return a + b", "return a *")
    assert "Rejected patch" in bad_patch
    assert "return a + b" in read_file(str(target))

    # 2. Reject patch when target_block does not match
    missing_block = patch_file(str(target), "return a - b", "return a * b")
    assert "Error: target_block not found" in missing_block

    # 3. Apply valid surgical replacement
    good_patch = patch_file(str(target), "return a + b", "return a * b")
    assert "Successfully patched" in good_patch
    assert "return a * b" in read_file(str(target))



def test_patch_file_rejects_empty_replacement_without_changing_file(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    original = "def value():\n    return 1\n"
    target.write_text(original, encoding="utf-8")

    for replacement in ("", "   \n\t"):
        result = patch_file(str(target), "    return 1", replacement)
        assert "Rejected patch" in result
        assert target.read_text(encoding="utf-8") == original


def test_registry_dispatch_and_tree_view(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("# skip\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)

    tree = tree_view(".")
    assert "src/main.py" in tree
    assert not any(".venv" in entry for entry in tree)

    content = dispatch_tool("read_file", {"path": "src/main.py"})
    assert content == "print('ok')\n"


def test_extract_mentioned_files() -> None:
    prompt = "Inspect agent.py, ./config.py, and tools/registry.py before editing."
    extracted = extract_mentioned_files(prompt)
    assert extracted == {"agent.py", "config.py", "tools/registry.py"}


def test_memory_anchoring_after_chdir(tmp_path: Path, monkeypatch) -> None:
    marker = f"pytest-anchor-check-{os.getpid()}"
    monkeypatch.chdir(tmp_path)

    save_memory(marker, metadata={"suite": "unit"})

    # Ensure logs did not leak into the temporary working directory
    assert not (tmp_path / "logs" / "memory.jsonl").exists()
    assert MEMORY_FILE.exists()

    recent = load_recent_memories(limit=5)
    assert any(item.get("entry") == marker for item in recent)


def test_extract_code_block_and_build_rewrite_prompt() -> None:
    from agent import build_rewrite_prompt, extract_code_block

    reply = "Here is the fix:\n```python\ndef multiply(a: int, b: int) -> int:\n    return a * b\n```\n"
    extracted = extract_code_block(reply)
    assert extracted == "def multiply(a: int, b: int) -> int:\n    return a * b\n"
    assert extract_code_block("No code fence here") is None

    prompt = build_rewrite_prompt("calculator.py", "return a + b", "AssertionError: assert 7 == 12")
    assert "Current contents of calculator.py:" in prompt
    assert "AssertionError: assert 7 == 12" in prompt
    assert "No tests, no explanation." in prompt


def test_extract_inline_tool_calls_variants() -> None:
    from agent import extract_inline_tool_calls

    # 1. Python-style fn_name({...}) syntax
    py_style = 'patch_file({"path": "calculator.py", "target_block": "a + b", "replacement_block": "a * b"})'
    assert extract_inline_tool_calls(py_style) == [
        {"name": "patch_file", "arguments": {"path": "calculator.py", "target_block": "a + b", "replacement_block": "a * b"}}
    ]

    # 2. JSON with `parameters` key and stringified arguments
    param_style = '{"name": "read_file", "parameters": "{\\"path\\": \\"calculator.py\\"}"}'
    assert extract_inline_tool_calls(param_style) == [
        {"name": "read_file", "arguments": {"path": "calculator.py"}}
    ]


def test_validate_rewrite_and_pick_target(tmp_path: Path) -> None:
    from agent import pick_target, validate_rewrite

    old_src = "from pricing import apply_discount\n\ndef calc(x: float) -> float:\n    return x\n"

    # Rejects identical code
    assert "identical" in (validate_rewrite(old_src, old_src) or "")
    # Rejects added/shadowed functions or tests
    assert "add or redefine" in (validate_rewrite(old_src, old_src + "\ndef apply_discount(a): pass\n") or "")
    # Rejects removed imports/functions
    assert "removed" in (validate_rewrite(old_src, "def calc(x: float) -> float:\n    return x * 2\n") or "")
    # Rejects syntax errors
    assert "syntax error" in (validate_rewrite(old_src, "def calc(:\n") or "")
    # Accepts valid body-only modification
    assert validate_rewrite(old_src, "from pricing import apply_discount\n\ndef calc(x: float) -> float:\n    return x * 1.05\n") is None

    # pick_target selects module defining function on failing '>' assert line
    (tmp_path / "pricing.py").write_text("def apply_discount(p, d):\n    return p - d\n", encoding="utf-8")
    (tmp_path / "invoice.py").write_text("def calc_total(p):\n    return p\n", encoding="utf-8")
    failure = "test_billing.py:5: in test_discount\n>       assert apply_discount(200.0, 10.0) == 180.0\nE       assert 190.0 == 180.0"
    assert pick_target(failure, ["invoice.py", "pricing.py"], str(tmp_path)) == ("pricing.py", "apply_discount")


def test_apply_function_rewrite_and_failing_test_source(tmp_path: Path) -> None:
    from agent import apply_function_rewrite, failing_test_source

    src = (
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    # Rejects signature mismatch
    _, sig_err = apply_function_rewrite(src, "multiply", "def multiply(a: int) -> int:\n    return a\n")
    assert "signature" in (sig_err or "")

    # Rejects identical function body
    _, same_err = apply_function_rewrite(src, "multiply", "def multiply(a: int, b: int) -> int:\n    return a + b\n")
    assert "logic is unchanged" in (same_err or "")

    # Splices valid function while preserving add() untouched
    patched, err = apply_function_rewrite(src, "multiply", "def multiply(a: int, b: int) -> int:\n    return a * b\n")
    assert err is None
    assert "def add(a: int, b: int) -> int:\n    return a + b" in (patched or "")
    assert "return a * b" in (patched or "")

    # Extracts single failing test function body
    (tmp_path / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 == 1\n\ndef test_fail():\n    assert 2 == 3\n",
        encoding="utf-8",
    )
    failure = "_____ test_fail _____\n> assert 2 == 3"
    assert failing_test_source(str(tmp_path), failure) == "def test_fail():\n    assert 2 == 3"


def test_stub_function() -> None:
    from agent import stub_function

    src = (
        "def multiply(a: int, b: int) -> int:\n"
        "    \"\"\"Multiply two integers.\"\"\"\n"
        "    # Intentional bug\n"
        "    return a + b\n"
    )
    stub = stub_function(src, "multiply")
    assert "def multiply(a: int, b: int) -> int:" in stub
    assert "Multiply two integers." in stub
    assert "# TODO: write the correct body" in stub
    assert "return a + b" not in stub


def test_first_function_and_pick_target_where_fallback(tmp_path: Path) -> None:
    from agent import first_function, pick_target

    mod_src = "from pricing import apply_discount\n\ndef calculate_invoice_total(p, d, t):\n    return p\n"
    assert first_function(mod_src) == "calculate_invoice_total"
    assert first_function("X = 1\n") == ""

    (tmp_path / "invoice.py").write_text(mod_src, encoding="utf-8")
    # Even if '>' line has no direct call or is truncated, `where ... = fn(...)` still resolves the target
    where_failure = "E       assert 180.0 == 189.0\nE        +  where 180.0 = calculate_invoice_total(200.0, 10.0, 0.05)"
    assert pick_target(where_failure, ["invoice.py"], str(tmp_path)) == ("invoice.py", "calculate_invoice_total")



def test_expand_local_imports_discovers_direct_and_package_imports(tmp_path):
    from agent import expand_local_imports

    (tmp_path / "invoice.py").write_text(
        "from pricing import apply_discount\n"
        "import tax\n"
        "from ledger import rates\n"
        "import json\n",
        encoding="utf-8",
    )
    (tmp_path / "pricing.py").write_text(
        "def apply_discount(total, rate):\n    return total * (1-rate)\n",
        encoding="utf-8",
    )
    (tmp_path / "tax.py").write_text(
        "def calculate_tax(total):\n    return total * 0.1\n",
        encoding="utf-8",
    )
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "ledger" / "rates.py").write_text(
        "def get_rate():\n    return 0.1\n", encoding="utf-8"
    )
    (tmp_path / "pricing.py").write_text(
        "from helpers import normalize\n"
        "def apply_discount(total, rate):\n    return total * (1-rate)\n",
        encoding="utf-8",
    )
    (tmp_path / "helpers.py").write_text(
        "def normalize(value):\n    return value\n", encoding="utf-8"
    )
    (tmp_path / "unrelated.py").write_text(
        "def unrelated():\n    pass\n",
        encoding="utf-8",
    )

    result = expand_local_imports(["invoice.py"], str(tmp_path))

    assert result == [
        "invoice.py", "ledger/__init__.py", "ledger/rates.py",
        "pricing.py", "tax.py",
    ]


def test_expand_local_imports_does_not_duplicate_seeds_or_follow_missing_modules(tmp_path):
    from agent import expand_local_imports

    (tmp_path / "invoice.py").write_text(
        "from missing_package import calculate\n"
        "from pricing import apply_discount\n",
        encoding="utf-8",
    )
    (tmp_path / "pricing.py").write_text(
        "def apply_discount(total, rate):\n    return total\n",
        encoding="utf-8",
    )

    result = expand_local_imports(
        ["invoice.py", "pricing.py"], str(tmp_path)
    )

    assert result == ["invoice.py", "pricing.py"]






def test_local_callee_context_includes_unambiguous_called_functions(tmp_path):
    from agent import local_callee_context

    (tmp_path / "pricing.py").write_text(
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price * (1 - discount_pct / 100), 2)\n\n"
        "def unused_helper() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tax.py").write_text(
        "def add_tax(amount: float, rate: float) -> float:\n"
        "    return round(amount * (1 + rate), 2)\n",
        encoding="utf-8",
    )
    invoice_src = (
        "from pricing import apply_discount, unused_helper\n"
        "import tax\n\n"
        "def calculate_invoice_total(price: float, discount_pct: float, rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return tax.add_tax(discounted, rate)\n"
    )

    ctx = local_callee_context(invoice_src, "calculate_invoice_total", str(tmp_path))

    assert "def apply_discount(" in ctx
    assert "def add_tax(" in ctx
    assert "unused_helper" not in ctx


def test_local_callee_context_fails_closed_on_relative_or_missing_imports(tmp_path):
    from agent import local_callee_context

    (tmp_path / "pricing.py").write_text(
        "def apply_discount(price: float) -> float:\n"
        "    return price\n",
        encoding="utf-8",
    )
    rel_src = (
        "from .pricing import apply_discount\n"
        "from missing_mod import ghost\n\n"
        "def run(x: float) -> float:\n"
        "    return ghost(apply_discount(x))\n"
    )

    assert local_callee_context(rel_src, "run", str(tmp_path)) == ""


def test_pick_target_switches_after_partial_multifile_fix(tmp_path):
    from agent import pick_target

    (tmp_path / "pricing.py").write_text(
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price * (1 - discount_pct / 100), 2)\n",
        encoding="utf-8",
    )
    (tmp_path / "invoice.py").write_text(
        "from pricing import apply_discount\n\n"
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted * (1 - tax_rate), 2)\n",
        encoding="utf-8",
    )

    partial_failure = (
        "============================= test session starts ==============================\n"
        "test_billing.py .F                                                       [100%]\n"
        "=================================== FAILURES ===================================\n"
        "_________________________ test_calculate_invoice_total _________________________\n"
        "    def test_calculate_invoice_total():\n"
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "E       assert 171.0 == 189.0\n"
        "E        +  where 171.0 = calculate_invoice_total(200.0, 10.0, 0.05)\n"
        "FAILED test_billing.py::test_calculate_invoice_total\n"
    )

    assert pick_target(partial_failure, ["pricing.py", "invoice.py"], str(tmp_path)) == (
        "invoice.py",
        "calculate_invoice_total",
    )


def test_rank_repair_targets_orders_upstream_callees_before_callers(tmp_path):
    from agent import rank_repair_targets

    (tmp_path / "pricing.py").write_text(
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price - discount_pct, 2)\n",
        encoding="utf-8",
    )
    (tmp_path / "invoice.py").write_text(
        "from pricing import apply_discount\n\n"
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted, 2)\n",
        encoding="utf-8",
    )

    both_failing = (
        "=================================== FAILURES ===================================\n"
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        ">       assert apply_discount(200.0, 10.0) == 180.0\n"
    )

    ranked = rank_repair_targets(both_failing, ["invoice.py", "pricing.py"], str(tmp_path))
    assert ranked == [
        ("pricing.py", "apply_discount"),
        ("invoice.py", "calculate_invoice_total"),
    ]


def test_describe_rewrite_rejection_surfaces_unchanged_body() -> None:
    from agent import describe_rewrite_rejection

    src = "def f(x: int) -> int:\n    return x + 1\n"
    msg = describe_rewrite_rejection(
        "Your function logic is unchanged.",
        src,
        "f",
        trace="f(x=2)\n-> 3",
    )
    assert "do NOT repeat this unchanged" in msg
    assert "return x + 1" in msg
    assert "-> 3" in msg
    assert "compare each value above with what the test expects" in msg

def test_function_source_for_prompt_shows_body_on_retry() -> None:
    from agent import build_function_prompt, function_source_for_prompt

    src = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    return round(price * (1 + tax_rate / 100), 2)\n"
    )
    stubbed = function_source_for_prompt(src, "calculate_invoice_total", show_existing_body=False)
    full = function_source_for_prompt(src, "calculate_invoice_total", show_existing_body=True)

    assert "TODO" in stubbed and "tax_rate / 100" not in stubbed
    assert "tax_rate / 100" in full

    prompt = build_function_prompt(
        "invoice.py",
        "calculate_invoice_total",
        full,
        "def test_calculate_invoice_total():\n    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n",
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\nE       assert 180.09 == 189.0\n",
    )
    assert "previous attempt failed" in prompt
    assert "180.09 == 189.0" in prompt


def test_build_function_prompt_flags_div_by_100_on_numeric_mismatch() -> None:
    from agent import build_function_prompt

    failed_fn = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    return round(price * (1 + tax_rate / 100), 2)\n"
    )
    prompt = build_function_prompt(
        "invoice.py",
        "calculate_invoice_total",
        failed_fn,
        "def test_calculate_invoice_total():\n    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n",
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\nE       assert 180.09 == 189.0\n",
    )
    assert "`tax_rate=0.05`" in prompt
    assert "Replace `tax_rate / 100` with `tax_rate` directly." in prompt
    assert "`discount_pct=10.0`" in prompt


def test_bind_assertion_call_args_detects_decimal_divided_by_100() -> None:
    from agent import bind_assertion_call_args, build_function_prompt

    failed_fn = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    subtotal = price * (1 - discount_pct / 100)\n"
        "    return round(subtotal * (1 + tax_rate / 100), 2)\n"
    )
    failure = (
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "E       assert 180.09 == 189.0\n"
    )
    bound = bind_assertion_call_args(failed_fn, "calculate_invoice_total", failure)
    assert bound == {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}

    prompt = build_function_prompt(
        "invoice.py",
        "calculate_invoice_total",
        failed_fn,
        "def test_calculate_invoice_total():\n    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n",
        failure,
    )
    assert "Bound call inputs: (price=200.0, discount_pct=10.0, tax_rate=0.05)" in prompt
    assert "`tax_rate=0.05`" in prompt
    assert "Replace `tax_rate / 100` with `tax_rate` directly." in prompt


def test_undivided_percentage_vars_positive_and_negative_cases() -> None:
    from agent import undivided_percentage_vars

    # Positive: >1 percentage used directly in arithmetic without / 100
    pos_src = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    subtotal = price * (1 - discount_pct)\n"
        "    return round(subtotal * (1 + tax_rate), 2)\n"
    )
    assert undivided_percentage_vars(
        pos_src, {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}
    ) == ["price", "discount_pct"] or "discount_pct" in undivided_percentage_vars(
        pos_src, {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}
    )
    assert "tax_rate" not in undivided_percentage_vars(
        pos_src, {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}
    )

    # Negative 1: already divided by 100
    neg_div_src = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    subtotal = price * (1 - discount_pct / 100)\n"
        "    return round(subtotal * (1 + tax_rate), 2)\n"
    )
    assert "discount_pct" not in undivided_percentage_vars(
        neg_div_src, {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}
    )

    # Negative 2: decimal rate (< 1) even if named *_pct / *_percent
    neg_dec_src = (
        "def apply_tax(subtotal: float, tax_percent: float) -> float:\n"
        "    return subtotal * (1 + tax_percent)\n"
    )
    assert "tax_percent" not in undivided_percentage_vars(
        neg_dec_src, {"subtotal": 100.0, "tax_percent": 0.07}
    )

    # Negative 3: delegated to helper function call
    neg_call_src = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted * (1 + tax_rate), 2)\n"
    )
    assert "discount_pct" not in undivided_percentage_vars(
        neg_call_src, {"price": 200.0, "discount_pct": 10.0, "tax_rate": 0.05}
    )

    # Negative 4: empty or non-numeric bound_args
    assert undivided_percentage_vars(pos_src, {}) == []


def test_build_function_prompt_flags_undivided_percentage_parameter() -> None:
    from agent import build_function_prompt

    failed_fn = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    subtotal = price * (1 - discount_pct)\n"
        "    return round(subtotal * (1 + tax_rate), 2)\n"
    )
    failure = (
        ">       assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "E       assert -1890.0 == 189.0\n"
    )
    prompt = build_function_prompt(
        "invoice.py",
        "calculate_invoice_total",
        failed_fn,
        "def test_calculate_invoice_total():\n    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n",
        failure,
        callee_context="# From pricing.py:\ndef apply_discount(price: float, discount_pct: float) -> float:\n    return price * (1 - discount_pct / 100)\n",
    )
    assert "`discount_pct=10.0`" in prompt
    assert "`discount_pct / 100`" in prompt
    assert "`apply_discount(...)`" in prompt

    # Non-percentage quantity > 1 must NOT trigger percentage guidance
    qty_fn = (
        "def line_total(unit_price: float, quantity: int) -> float:\n"
        "    return unit_price * quantity\n"
    )
    qty_prompt = build_function_prompt(
        "cart.py",
        "line_total",
        qty_fn,
        "def test_line_total():\n    assert line_total(20.0, 10) == 200.0\n",
        ">       assert line_total(20.0, 10) == 200.0\nE       assert 0.0 == 200.0\n",
    )
    assert "CRITICAL ARITHMETIC FIX:" not in qty_prompt


def test_initial_percentage_diagnosis_uses_original_function_source() -> None:
    from agent import build_percentage_diagnosis

    original = (
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price * (1 - discount_pct), 2)\n"
    )
    failure = (
        ">       assert apply_discount(200.0, 10.0) == 180.0\n"
        "E       assert -1800.0 == 180.0\n"
    )

    diagnosis = build_percentage_diagnosis(
        original, "apply_discount", failure
    )

    assert "CRITICAL ARITHMETIC FIX:" in diagnosis
    assert "`discount_pct=10.0`" in diagnosis
    assert "Divide `discount_pct` by 100" in diagnosis


def test_stubbed_rewrite_prompt_uses_original_source_for_percentage_diagnosis() -> None:
    from agent import build_function_prompt, stub_function

    original = (
        "def apply_discount(price: float, discount_pct: float) -> float:\n"
        "    return round(price * (1 - discount_pct), 2)\n"
    )
    stubbed = stub_function(original, "apply_discount")
    failure = (
        ">       assert apply_discount(200.0, 10.0) == 180.0\n"
        "E       assert -1800.0 == 180.0\n"
    )

    prompt = build_function_prompt(
        "pricing.py",
        "apply_discount",
        stubbed,
        "def test_apply_discount():\n    assert apply_discount(200.0, 10.0) == 180.0\n",
        failure,
        diagnostic_fn_src=original,
    )

    assert "CRITICAL ARITHMETIC FIX:" in prompt
    assert "Divide `discount_pct` by 100 (`discount_pct / 100`)" in prompt
    assert "# TODO: write the correct body" in prompt
    assert "return round(price * (1 - discount_pct), 2)" not in prompt


def test_module_imports_and_function_prompt() -> None:
    from agent import build_function_prompt, module_imports

    src = "import math\nfrom pricing import apply_discount\n\ndef calc(x):\n    return x\n"
    imps = module_imports(src)
    assert imps == "import math\nfrom pricing import apply_discount"

    prompt = build_function_prompt(
        "invoice.py",
        "calc",
        "def calc(x):\n    # TODO: write the correct body",
        "def test_calc():\n    assert calc(10) == 20",
        "E       assert 10 == 20",
        imports=imps,
    )
    assert "Available imports in invoice.py:" in prompt
    assert "from pricing import apply_discount" in prompt


def test_module_level_code_error_and_revert_file(tmp_path: Path) -> None:
    import subprocess
    from agent import module_level_code_error, revert_file

    # Allows docstrings and function definitions
    clean = '"""Module docstring."""\n\ndef f(x: int) -> int:\n    return x + 1\n'
    assert module_level_code_error(clean) is None

    # Rejects module-level assert and bare call statements
    assert module_level_code_error(clean + "\nassert f(1) == 2\n") is not None
    assert module_level_code_error(clean + "\nf(1)\n") is not None

    # revert_file restores tracked file in a git repo
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    target.write_text("x = 999\n", encoding="utf-8")
    revert_file(str(tmp_path), "mod.py")
    assert target.read_text(encoding="utf-8") == "x = 1\n"


def test_search_text_and_model_routing_config(tmp_path: Path) -> None:
    import config
    import llm
    from tools.registry import dispatch_tool

    (tmp_path / "app.py").write_text("def compute_tax(amount: float) -> float:\n    return amount * 0.05\n", encoding="utf-8")
    (tmp_path / "ignored.pyc").write_bytes(b"\x00\x01")

    res = dispatch_tool("search_text", {"pattern": "compute_tax", "root": str(tmp_path)})
    assert any("app.py" in p for p in res)

    miss = dispatch_tool("search_text", {"pattern": "nonexistent_symbol", "root": str(tmp_path)})
    assert miss == []

    assert hasattr(config, "FAST_MODEL")
    assert hasattr(config, "CODER_MODEL")
    assert hasattr(config, "REVIEW_MODEL")
    assert callable(llm.planner_llm)
    assert callable(llm.coder_llm)
    assert callable(llm.review_llm)


def test_detect_test_command_and_repository_summary(tmp_path: Path) -> None:
    from tools.registry import dispatch_tool

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "skip.py").write_text("y = 2\n", encoding="utf-8")

    det = dispatch_tool("detect_test_command", {"root": str(tmp_path)})
    assert det["test_command"]["framework"] == "pytest"
    assert det["test_command"]["command"].endswith("pytest")

    summary = dispatch_tool("repository_summary", {"root": str(tmp_path)})
    assert any("src/app.py" in f for f in summary["files"])
    assert not any(".venv" in f for f in summary["files"])


def test_planner_fallback_and_tier_constants(monkeypatch) -> None:
    import importlib
    import config
    import planner

    for var in ("FAST_MODEL", "CODER_MODEL", "REVIEW_MODEL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    importlib.reload(config)

    assert config.FAST_MODEL == "qwen2.5:0.5b"
    assert config.CODER_MODEL == "qwen2.5-coder:1.5b"
    assert config.REVIEW_MODEL == "qwen2.5-coder:7b"

    # Verify graceful fallback when Ollama is offline in unit tests
    def _offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(planner, "planner_llm", _offline)
    steps = planner.plan_tasks("Fix failing pytest in billing")
    assert len(steps) >= 4
    assert any("detect_test_command" in s for s in steps)


def test_index_python_file_and_digest() -> None:
    from tools.code_index import format_repo_digest, index_python_file

    info = index_python_file("config.py")
    assert "FAST_MODEL" in info["constants"]
    assert "CODER_MODEL" in info["constants"]

    digest = format_repo_digest(["config.py", "planner.py"])
    assert "plan_tasks" in digest
    assert "FAST_MODEL" in digest


def test_reject_cross_domain_patch() -> None:
    from agent import validate_patch_relevance

    rate_limiter_src = (
        "class SlidingWindowLimiter:\n"
        "    def allow(self, now: float) -> bool:\n"
        "        return True\n"
    )
    hallucinated_invoice_patch = (
        "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    return price * (1 - discount_pct / 100) * (1 + tax_rate)\n"
    )
    err = validate_patch_relevance(rate_limiter_src, hallucinated_invoice_patch, "Fix SlidingWindowLimiter.allow")
    assert err is not None
    assert "SlidingWindowLimiter" in err or "unknown symbol" in err


def test_reject_unknown_top_level_symbol_in_patch() -> None:
    from agent import validate_patch_relevance

    rate_limiter_src = (
        "class SlidingWindowLimiter:\n"
        "    def allow(self, now: float) -> bool:\n"
        "        return True\n"
    )
    mixed_patch = rate_limiter_src + "\ndef calculate_invoice_total(x: float) -> float:\n    return x\n"
    err = validate_patch_relevance(rate_limiter_src, mixed_patch, "Fix SlidingWindowLimiter.allow")
    assert err == "Patch introduces unknown symbol calculate_invoice_total"


def test_patch_must_run_pytest_before_success_and_requires_tests_verified() -> None:
    from pathlib import Path

    source = Path("agent.py").read_text(encoding="utf-8")
    assert "Post-Patch Verification Guard:" in source
    assert "requires_test_pass = True" in source
    assert "tests_verified = False" in source
    assert "validate_patch_relevance" in source


def test_agent_cannot_claim_success_without_green_pytest() -> None:
    from agent import is_valid_pytest_pass

    usage_error_result = {
        "exit_code": 4,
        "stdout": "",
        "stderr": "ERROR: usage: pytest [options] [file_or_dir]\npytest: error: unrecognized arguments: --allow-in-app",
    }
    tests_verified = is_valid_pytest_pass(usage_error_result)
    last_pytest_exit_code = usage_error_result["exit_code"]
    requires_test_pass = True
    agent_completed = bool(tests_verified and last_pytest_exit_code == 0) if requires_test_pass else True

    assert tests_verified is False
    assert agent_completed is False


def test_detect_test_command_returns_plain_pytest(tmp_path: Path) -> None:
    from tools.test_discovery import detect_test_command

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    res = detect_test_command(str(tmp_path))
    assert res["framework"] == "pytest"
    assert res["command"].endswith("pytest")
    assert "pytest -m" not in res["command"] and "--allow-in-app" not in res["command"]


def test_classify_goal_prioritizes_repair_over_inspection() -> None:
    from agent import classify_goal

    mixed_goal = (
        "Inspect repository, detect tests, run pytest, explain failures, "
        "apply the minimal patch to fix SlidingWindowLimiter.allow, and verify pytest passes."
    )
    assert classify_goal(mixed_goal) == "repair"
    assert classify_goal("Summarize architecture of agent.py and planner.py") == "architecture"
    assert classify_goal("Review repository style without changes") == "review"


def test_repair_requires_patch_and_verified_green_before_completion() -> None:
    source = Path("agent.py").read_text(encoding="utf-8")
    assert "You described a fix but did not execute it. Use write_file or patch_file." in source
    assert "You have not yet produced a verified fix. Continue using tools. Do not summarize." in source
    assert "tests_verified and last_pytest_exit_code == 0" in source


def test_apply_function_rewrite_preserves_class_methods() -> None:
    from agent import apply_function_rewrite, stub_function

    src = (
        "class Counter:\n"
        "    def __init__(self, value: int) -> None:\n"
        "        self.value = value\n"
        "\n"
        "    def increment(self, amount: int) -> int:\n"
        "        return self.value - amount\n"
        "\n"
        "    def reset(self) -> None:\n"
        "        self.value = 0\n"
    )

    # Finds and stubs a method without losing its class indentation.
    stub = stub_function(src, "increment")
    assert "    def increment(self, amount: int) -> int:" in stub
    assert "TODO: write the correct body" in stub

    # Rewrites only increment(), preserving the constructor and reset().
    patched, err = apply_function_rewrite(
        src,
        "increment",
        "def increment(self, amount: int) -> int:\n"
        "    return self.value + amount\n",
    )

    assert err is None
    assert patched is not None
    assert "class Counter:" in patched
    assert "self.value = value" in patched
    assert "return self.value + amount" in patched
    assert "def reset(self) -> None:" in patched
    assert "self.value = 0" in patched
    assert "return self.value - amount" not in patched


def test_recursive_discovery_finds_nested_methods_and_tests(tmp_path: Path) -> None:
    from agent import failing_test_source, pick_target, project_python_files

    app_dir = tmp_path / "app"
    tests_dir = tmp_path / "tests"
    ignored_dir = tmp_path / ".venv" / "lib"
    app_dir.mkdir()
    tests_dir.mkdir()
    ignored_dir.mkdir(parents=True)

    (app_dir / "limiter.py").write_text(
        "class SlidingWindowLimiter:\n"
        "    def allow(self, now: float) -> bool:\n"
        "        return False\n",
        encoding="utf-8",
    )
    (tests_dir / "test_limiter.py").write_text(
        "def test_boundary():\n"
        "    assert limiter.allow(10.0) is True\n",
        encoding="utf-8",
    )
    (ignored_dir / "ignored.py").write_text("def ignored(): pass\n", encoding="utf-8")

    candidates = [
        str(p.relative_to(tmp_path))
        for p in project_python_files(str(tmp_path))
        if not p.name.startswith("test_")
    ]

    failure = (
        "_____ test_boundary _____\n"
        ">       assert limiter.allow(10.0) is True\n"
        "E       assert False is True"
    )

    assert candidates == ["app/limiter.py"]
    assert pick_target(failure, candidates, str(tmp_path)) == (
        "app/limiter.py",
        "allow",
    )
    assert failing_test_source(str(tmp_path), failure) == (
        "def test_boundary():\n"
        "    assert limiter.allow(10.0) is True"
    )


def test_is_test_file_filters_test_modules_and_directories() -> None:
    from agent import is_test_file

    assert is_test_file(Path("tests/test_limiter.py"))
    assert is_test_file(Path("tests/conftest.py"))
    assert is_test_file(Path("app/limiter_test.py"))
    assert is_test_file(Path("test/test_helpers.py"))

    assert not is_test_file(Path("app/limiter.py"))
    assert not is_test_file(Path("src/conftest_utils.py"))


def test_method_rewrite_rejects_unknown_import(tmp_path: Path) -> None:
    from agent import apply_function_rewrite, validate_new_imports

    original = (
        "class Limiter:\n"
        "    def allow(self, now: float) -> bool:\n"
        "        return False\n"
    )
    rewritten = (
        "def allow(self, now: float) -> bool:\n"
        "    import definitely_missing_package_xyz\n"
        "    return True\n"
    )

    candidate, error = apply_function_rewrite(original, "allow", rewritten)
    assert error is None
    assert candidate is not None

    error = validate_new_imports(original, candidate, str(tmp_path))
    assert error is not None
    assert "Hallucinated import 'definitely_missing_package_xyz'" in error


def test_extract_inline_tool_calls_fenced_python_triple_quoted_content() -> None:
    from agent import extract_inline_tool_calls

    response = '''```json
{
  "name": "patch_file",
  "arguments": {
    "path": "app/rate_limiter.py",
    "content": """
from collections import deque

class SlidingWindowLimiter:
    def allow(self, now):
        return True
"""
  }
}
```'''

    calls = extract_inline_tool_calls(response)

    assert len(calls) == 1
    assert calls[0]["name"] == "patch_file"
    assert calls[0]["arguments"]["path"] == "app/rate_limiter.py"
    assert "class SlidingWindowLimiter:" in calls[0]["arguments"]["content"]


def test_extract_inline_tool_calls_python_style_call_with_multiline_content() -> None:
    from agent import extract_inline_tool_calls

    response = '''```python
patch_file({
    "path": "app/rate_limiter.py",
    "content": """def allow(self, now):
    return True
"""
})
```'''

    calls = extract_inline_tool_calls(response)

    assert len(calls) == 1
    assert calls[0]["name"] == "patch_file"
    assert "def allow(self, now):" in calls[0]["arguments"]["content"]


def test_extract_inline_tool_calls_rejects_unknown_tool() -> None:
    from agent import extract_inline_tool_calls

    response = '''```json
{"name": "delete_everything", "arguments": {"path": "app.py"}}
```'''

    assert extract_inline_tool_calls(response) == []


def test_build_numeric_diagnosis_detects_decimal_rate_multiplied_by_100():
    from agent import build_numeric_diagnosis

    fn_src = (
        "def calculate_tax(amount: float, tax_rate: float) -> float:\n"
        "    return round(amount * tax_rate * 100, 2)\n"
    )
    failure = (
        "FAILED test_billing_chain.py::test_calculate_tax\n"
        "    assert calculate_tax(180.0, 0.05) == 9.0\n"
        "E   assert 900.0 == 9.0\n"
    )
    diag = build_numeric_diagnosis(fn_src, "calculate_tax", failure)
    assert "CRITICAL ARITHMETIC FIX:" in diag
    assert "`tax_rate=0.05` by 100" in diag
    assert "Remove `* 100`" in diag


def test_build_numeric_diagnosis_detects_subtracted_tax_sign_inversion():
    from agent import build_numeric_diagnosis

    fn_src = (
        "def calculate_final_bill(price: float, discount_pct: float, tax_rate: float) -> float:\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "    return round(discounted - calculate_tax(discounted, tax_rate), 2)\n"
    )
    failure = (
        "FAILED test_billing_chain.py::test_calculate_final_bill\n"
        "    assert calculate_final_bill(200.0, 10.0, 0.05) == 189.0\n"
        "E   assert 171.0 == 189.0\n"
    )
    diag = build_numeric_diagnosis(fn_src, "calculate_final_bill", failure)
    assert "CRITICAL ARITHMETIC FIX:" in diag
    assert "subtracts `calculate_tax(discounted, tax_rate)`" in diag
    assert "Replace `- calculate_tax(discounted, tax_rate)` with `+ calculate_tax(discounted, tax_rate)`" in diag


def test_build_numeric_diagnosis_detects_added_discount_sign_inversion():
    from agent import build_numeric_diagnosis

    fn_src = (
        "def apply_credit(price: float, discount: float) -> float:\n"
        "    return round(price + discount, 2)\n"
    )
    failure = (
        "FAILED test_credit.py::test_apply_credit\n"
        "    assert apply_credit(100.0, 15.0) == 85.0\n"
        "E   assert 115.0 == 85.0\n"
    )
    diag = build_numeric_diagnosis(fn_src, "apply_credit", failure)
    assert "CRITICAL ARITHMETIC FIX:" in diag
    assert "adds `discount` instead of subtracting it" in diag
    assert "Replace `+ discount` with `- discount`" in diag


def test_build_stateful_diagnosis_detects_missing_timestamp_cursor_update():
    from agent import build_stateful_diagnosis

    fn_src = (
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    failure = (
        "    def test_token_bucket_multi_call_refill():\n"
        "        bucket = TokenBucket(10, 1.0)\n"
        "        assert bucket.consume(8, now=0.0) is True\n"
        "        assert bucket.consume(4, now=2.0) is True\n"
        ">       assert bucket.consume(2, now=2.0) is False\n"
    )
    diag = build_stateful_diagnosis(fn_src, "TokenBucket.consume", failure)
    assert "CRITICAL STATEFUL INVARIANT" in diag and "Existing replenishment AND conditional deduction logic" in diag
    assert "self.last_ts" in diag
    assert "self.last_ts = max(self.last_ts, now)" in diag
    assert "self.tokens -= amount" in diag


def test_build_stateful_diagnosis_detects_missing_resource_deduction():
    from agent import build_stateful_diagnosis

    fn_src = (
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        self.last_ts = now\n"
        "        if self.tokens >= amount:\n"
        "            return True\n"
        "        return False\n"
    )
    failure = (
        "    def test_token_bucket_multi_call_refill():\n"
        "        assert bucket.consume(8, now=0.0) is True\n"
        "        assert bucket.consume(4, now=2.0) is True\n"
        ">       assert bucket.consume(2, now=2.0) is False\n"
    )
    diag = build_stateful_diagnosis(fn_src, "consume", failure)
    assert "CRITICAL STATEFUL INVARIANT" in diag and "Existing replenishment AND conditional deduction logic" in diag
    assert "self.tokens -= amount" in diag


def test_build_function_prompt_preserves_stateful_diagnosis_with_stubbed_fn_src():
    from agent import build_function_prompt

    stub_src = "def consume(self, amount: int, now: float) -> bool:\n    ...\n"
    orig_src = (
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    failure = (
        "    def test_token_bucket_multi_call_refill():\n"
        "        assert bucket.consume(8, now=0.0) is True\n"
        "        assert bucket.consume(4, now=2.0) is True\n"
        ">       assert bucket.consume(2, now=2.0) is False\n"
    )
    prompt = build_function_prompt(
        "rate_limiter.py",
        "consume",
        stub_src,
        "",
        failure,
        diagnostic_fn_src=orig_src,
    )
    assert "CRITICAL STATEFUL INVARIANT" in prompt and "Required ordered state transitions" in prompt
    assert "self.last_ts = max(self.last_ts, now)" in prompt


def test_try_deterministic_stale_cursor_applies_and_rolls_back(tmp_path):
    from agent import find_stale_cursor, try_deterministic_stale_cursor

    buggy = (
        "class TokenBucket:\n"
        "    def __init__(self, cap: int, rate: float):\n"
        "        self.capacity = cap\n"
        "        self.refill_per_sec = rate\n"
        "        self.tokens = float(cap)\n"
        "        self.last_ts = 0.0\n"
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    assert find_stale_cursor(buggy) == ("last_ts", "now")
    impl = tmp_path / "rate_limiter.py"
    impl.write_text(buggy, encoding="utf-8")
    (tmp_path / "test_rate_limiter.py").write_text(
        "from rate_limiter import TokenBucket\n"
        "def test_multi():\n"
        "    b = TokenBucket(10, 1.0)\n"
        "    assert b.consume(8, now=0.0) is True\n"
        "    assert b.consume(4, now=2.0) is True\n"
        "    assert b.consume(2, now=2.0) is False\n",
        encoding="utf-8",
    )
    ok, _ = try_deterministic_stale_cursor(str(tmp_path), "rate_limiter.py", "TokenBucket.consume", buggy)
    assert ok is True
    assert "self.last_ts = max(self.last_ts, now)" in impl.read_text(encoding="utf-8")


def test_try_deterministic_stale_cursor_recovers_from_baseline_after_broken_edit(tmp_path):
    from agent import try_deterministic_stale_cursor

    baseline = (
        "class TokenBucket:\n"
        "    def __init__(self, cap: int, rate: float):\n"
        "        self.capacity = cap\n"
        "        self.refill_per_sec = rate\n"
        "        self.tokens = float(cap)\n"
        "        self.last_ts = 0.0\n"
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    # Simulate f01f38b2: model edited consume() to update last_ts, but dropped self.tokens -= amount
    broken_edit = (
        "class TokenBucket:\n"
        "    def __init__(self, cap: int, rate: float):\n"
        "        self.capacity = cap\n"
        "        self.refill_per_sec = rate\n"
        "        self.tokens = float(cap)\n"
        "        self.last_ts = 0.0\n"
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        self.last_ts = now\n"
        "        return self.tokens >= amount\n"
    )
    impl = tmp_path / "rate_limiter.py"
    impl.write_text(broken_edit, encoding="utf-8")
    (tmp_path / "test_rate_limiter.py").write_text(
        "from rate_limiter import TokenBucket\n"
        "def test_multi():\n"
        "    b = TokenBucket(10, 1.0)\n"
        "    assert b.consume(8, now=0.0) is True\n"
        "    assert b.consume(4, now=2.0) is True\n"
        "    assert b.consume(2, now=2.0) is False\n",
        encoding="utf-8",
    )
    ok, _ = try_deterministic_stale_cursor(
        str(tmp_path), "rate_limiter.py", "TokenBucket.consume", baseline
    )
    assert ok is True
    final_src = impl.read_text(encoding="utf-8")
    assert "self.last_ts = max(self.last_ts, now)" in final_src
    assert "self.tokens -= amount" in final_src


def test_state_model_template_is_disabled_by_default(monkeypatch):
    import agent

    monkeypatch.delenv("ENABLE_STATE_MODEL_TEMPLATE", raising=False)
    prompt_args = (
        "limiter.py",
        "allow",
        "def allow(self, cost, now):\n    return True\n",
        "",
        "FAILED test_limiter.py::test_allow\n",
    )
    disabled_prompt = agent.build_function_prompt(*prompt_args)
    assert agent.build_state_model_template() == ""
    assert "M8_STATE_MODEL_HINT_V1" not in disabled_prompt
    assert "STATE MODEL REVIEW" not in disabled_prompt


def test_state_model_template_is_included_when_enabled(monkeypatch):
    import agent

    monkeypatch.setenv("ENABLE_STATE_MODEL_TEMPLATE", "1")
    prompt = agent.build_function_prompt(
        "limiter.py",
        "allow",
        "def allow(self, cost, now):\n    return True\n",
        "",
        "FAILED test_limiter.py::test_allow\n",
    )
    assert prompt.count("M8_STATE_MODEL_HINT_V1") == 1
    assert "MUST NEVER decrease" in prompt
    assert "BEFORE checking insufficient balance" in prompt
    assert "storage activity/persistence timestamp" in prompt
    assert "idle-TTL boundary operator" in prompt
    assert "MUST NOT refresh `updated_at`" in prompt


def test_compacted_away_state_model_hint_is_not_logged(capsys):
    import agent

    marker = agent.STATE_MODEL_HINT_MARKER
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "initial task"},
        {"role": "assistant", "content": "a" * 300 + marker + "b" * 300},
        *[
            {"role": "user", "content": f"recent message {index}"}
            for index in range(4)
        ],
    ]
    compacted = agent.compact_message_history(messages)
    assert marker not in "".join(str(m.get("content", "")) for m in compacted)
    assert agent._log_state_model_hint_presence(compacted) is False
    assert marker not in capsys.readouterr().out

    # The bootstrap hint is in the first user message, which compaction preserves.
    bootstrap_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": f"initial task\n{marker}"},
        {"role": "assistant", "content": "a" * 600},
        *[
            {"role": "user", "content": f"recent message {index}"}
            for index in range(4)
        ],
    ]
    compacted_bootstrap = agent.compact_message_history(bootstrap_messages)
    assert marker in compacted_bootstrap[1]["content"]
    assert agent._log_state_model_hint_presence(compacted_bootstrap) is True
    assert marker in capsys.readouterr().out


def test_state_model_hint_is_logged_when_present_in_outgoing_messages(capsys):
    import agent

    marker = agent.STATE_MODEL_HINT_MARKER
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": f"task\n{marker}"},
    ]
    assert agent._log_state_model_hint_presence(messages) is True
    assert marker in capsys.readouterr().out


def test_validate_rewrite_rejects_dropped_collaborator_arguments():
    import agent

    old = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=5.0)\n"
        "        self.store.save(tenant_id, rec, now=now)\n"
        "        return True\n"
    )
    bad = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id)\n"
        "        self.store.save(rec)\n"
        "        return True\n"
    )
    good = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=5.0)\n"
        "        self.store.save(tenant_id, rec)\n"
        "        return True\n"
    )
    bad_save = bad.replace("get_or_create(tenant_id)", "get_or_create(tenant_id, now=now, initial_tokens=5.0)")
    err_goc = agent.validate_rewrite(old, bad)
    err_save = agent.validate_rewrite(old, bad_save)
    assert err_goc is not None and "self.store.get_or_create" in err_goc
    assert err_save is not None and "self.store.save" in err_save
    assert agent.validate_rewrite(old, good) is None


def test_function_rewrite_branch_runs_validate_rewrite():
    import agent

    agent_src = Path("agent.py").read_text(encoding="utf-8")
    fn_branch = agent_src.split("elif code is not None and rewrite_fn:", 1)[1].split(
        "elif code is not None:", 1
    )[0]
    assert "validate_rewrite(rewrite_src, candidate)" in fn_branch

    old = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=float(self.capacity))\n"
        "        return True\n"
    )
    fn_code = (
        "def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "    rec = self.store.get_or_create(tenant_id)\n"
        "    return True\n"
    )
    candidate, err = agent.apply_function_rewrite(old, "allow", fn_code)
    assert err is None and candidate is not None
    sig_err = agent.validate_rewrite(old, candidate)
    assert sig_err is not None and "self.store.get_or_create" in sig_err


def test_reasoning_loop_guard_skips_when_rewrite_requested():
    agent_src = Path("agent.py").read_text(encoding="utf-8")
    assert "if not rewrite_requested and raw_thought and detect_reasoning_loop(" in agent_src
def test_describe_rewrite_rejection_includes_original_collaborator_call():
    import agent

    rewrite_src = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=float(self.capacity))\n"
        "        return True\n"
    )
    msg = agent.describe_rewrite_rejection(
        "Do not drop required keyword arguments from self.store.get_or_create(...).",
        rewrite_src,
        "allow",
    )
    assert "self.store.get_or_create(tenant_id, now=now, initial_tokens=float(self.capacity))" in msg
def test_validate_rewrite_rejects_dropped_collaborator_call():
    import agent

    old = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=5.0)\n"
        "        self.store.save(tenant_id, rec, now=now)\n"
        "        return True\n"
    )
    dropped_save = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=5.0)\n"
        "        return True\n"
    )
    err = agent.validate_rewrite(old, dropped_save)
    assert err is not None and "self.store.save" in err


def test_next_unvisited_target_rotates_across_ranked_candidates(tmp_path: Path):
    import agent

    (tmp_path / "storage.py").write_text(
        "class BucketStore:\n"
        "    def get_or_create(self, tenant_id: str, now: float):\n"
        "        return None\n",
        encoding="utf-8",
    )
    (tmp_path / "limiter.py").write_text(
        "from storage import BucketStore\n"
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, now: float = 0.0) -> bool:\n"
        "        return True\n"
        "    def remaining(self, tenant_id: str, now: float) -> float:\n"
        "        return 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "test_limiter.py").write_text(
        "from limiter import TenantLimiter\n"
        "def test_both():\n"
        "    lim = TenantLimiter()\n"
        "    assert lim.allow('a', now=1.0) is False\n"
        "    assert lim.remaining('a', now=1.0) == 3.0\n",
        encoding="utf-8",
    )
    failure = (
        "=== FAILURES ===\n"
        "test_limiter.py:4: in test_both\n"
        "    assert lim.allow('a', now=1.0) is False\n"
        "AssertionError: assert True is False\n"
    )
    first = agent._next_unvisited_target(failure, ["limiter.py", "storage.py"], str(tmp_path), set())
    assert first != ("", "")
    second = agent._next_unvisited_target(failure, ["limiter.py", "storage.py"], str(tmp_path), {first})
    assert second != ("", "") and second != first
def test_describe_rewrite_rejection_quotes_removed_collaborator_call():
    import agent

    rewrite_src = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=5.0)\n"
        "        self.store.save(tenant_id, rec, now=now)\n"
        "        return True\n"
    )
    msg = agent.describe_rewrite_rejection(
        "Do not remove collaborator call self.store.save(...); preserve existing persistence and state calls.",
        rewrite_src,
        "allow",
    )
    assert "self.store.save(tenant_id, rec, now=now)" in msg


def test_rewrite_rejection_rotates_on_repeated_rejection_streak():
    import agent

    assert agent.should_rotate(["a"]) is False
    assert agent.should_rotate(["a", "b"]) is False
    assert agent.should_rotate(["b", "a", "a"]) is True
    agent_src = Path("agent.py").read_text(encoding="utf-8")
    assert "rewrite_rejection_streak >= 2" in agent_src
def test_repeated_failure_rewrite_due_triggers_at_two():
    import agent

    assert agent.repeated_failure_rewrite_due(1, "repair", False) is False
    assert agent.repeated_failure_rewrite_due(2, "repair", False) is True
    assert agent.repeated_failure_rewrite_due(2, "repair", True) is False


def test_applied_rewrite_clears_rejection_reasons():
    import agent

    reasons = ["a", "a"]
    assert agent.reset_rejections(reasons) == 0
    assert reasons == []
def test_validate_rewrite_rejects_dropped_raise():
    import agent

    old = (
        "def f(cost):\n"
        "    if cost <= 0:\n"
        "        raise ValueError('bad')\n"
        "    return cost\n"
    )
    new = "def f(cost):\n    return cost + 0\n"
    err = agent.validate_rewrite(old, new)
    assert err is not None and "ValueError" in err


def test_unchanged_logic_rotation_waits_for_one_feedback_retry():
    import agent

    reason = "Your function logic is unchanged."
    assert agent.should_rotate([reason]) is False
    assert agent.should_rotate([reason, reason]) is True
def test_run_command_prepends_cwd_to_pythonpath(tmp_path: Path):
    from tools.git_agent_tools import run_command

    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg_mod.py").write_text("VAL = 42\n", encoding="utf-8")
    (tmp_path / "test_pkg_mod.py").write_text(
        "from pkg_mod import VAL\ndef test_val():\n    assert VAL == 42\n",
        encoding="utf-8",
    )
    res = run_command("pytest -q", str(tmp_path))
    assert res["exit_code"] == 0, res
