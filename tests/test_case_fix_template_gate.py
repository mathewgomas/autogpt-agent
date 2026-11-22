import pytest

import agent

FN_SRC = 'def finalize_order(tier: str, base_price: float) -> float:\n    normalized = tier.strip().lower()\n    return compute_tier_total(normalized, base_price)\n'
CTX = "# Upstream constraint in rate_table.py (do NOT call lookup_tier_surcharge here): expected lookup keys = ['GOLD', 'SILVER']"
FAIL = "= FAILURES =\nKeyError: 'Unknown tier code: gold'\n"


def _prompt():
    return agent.build_function_prompt("checkout.py", "finalize_order", FN_SRC, "", FAIL, callee_context=CTX)


def test_template_is_on_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_CASE_FIX_TEMPLATE", raising=False)
    assert "CASE-NORMALIZATION FIX" in _prompt()


def test_template_can_be_ablated(monkeypatch):
    monkeypatch.setenv("ENABLE_CASE_FIX_TEMPLATE", "0")
    p = _prompt()
    assert "CASE-NORMALIZATION FIX" not in p and "Replace `.lower()`" not in p


def test_swapping_to_another_imported_helper_is_accepted():
    old = "from mathlib import add, sub\n\ndef net(a, b):\n    return add(a, b)\n"
    new = "from mathlib import add, sub\n\ndef net(a, b):\n    return sub(a, b)\n"
    assert agent.dropped_imported_helper_error(old, new, "net") is None


def test_dropping_every_imported_helper_call_is_still_rejected():
    old = "from mathlib import add, sub\n\ndef net(a, b):\n    return add(a, b)\n"
    new = "from mathlib import add, sub\n\ndef net(a, b):\n    return a - b\n"
    assert agent.dropped_imported_helper_error(old, new, "net")


def test_keeping_one_of_two_imported_helpers_is_accepted():
    old = "from mathlib import add, sub\n\ndef net(a, b):\n    return add(a, 1) + sub(b, 1)\n"
    new = "from mathlib import add, sub\n\ndef net(a, b):\n    return add(a, b)\n"
    assert agent.dropped_imported_helper_error(old, new, "net") is None
