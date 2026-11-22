import subprocess
import sys

import pytest

import agent
from tools.repo_graph import format_repo_context

FILES = {
    "rate_table.py": 'TIER_RATES = {"GOLD": 0.075, "SILVER": 0.125, "BASIC": 0.18}\n\ndef lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n    if tier_code not in TIER_RATES:\n        raise KeyError(f"Unknown tier code: {tier_code}")\n    return round(net_amount * TIER_RATES[tier_code], 2)\n',
    "subtotal.py": 'from rate_table import lookup_tier_surcharge\n\ndef compute_tier_total(tier_code: str, base_price: float) -> float:\n    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)\n',
    "checkout.py": 'from subtotal import compute_tier_total\n\ndef finalize_order(tier: str, base_price: float) -> float:\n    normalized = tier.strip().lower()\n    return compute_tier_total(normalized, base_price)\n',
    "test_checkout_2hop.py": 'from checkout import finalize_order\n\ndef test_finalize_order_gold():\n    assert finalize_order("gold", 200.0) == 215.0\n\ndef test_finalize_order_silver():\n    assert finalize_order("silver", 100.0) == 112.5\n',
}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("ENABLE_REPO_GRAPH", raising=False)
    for name, body in FILES.items():
        (tmp_path / name).write_text(body)
    out = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"],
                         cwd=tmp_path, capture_output=True, text=True).stdout
    return str(tmp_path), out


def test_definitions_and_scope_survive_the_agents_real_budget(repo):
    cwd, out = repo
    ctx = agent._build_repo_context(cwd, out, target="checkout.py")
    assert "Key definitions in rate_table.py:" in ctx
    assert 'TIER_RATES = {"GOLD"' in ctx
    assert "Names defined or imported in checkout.py" in ctx
    assert len(ctx) <= 1200


def test_edges_still_present_when_budget_allows(repo):
    cwd, out = repo
    ctx = format_repo_context(cwd, out, target="checkout.py", budget=1200)
    assert "Key definitions in rate_table.py:" in ctx
    assert "Cross-module call relationships:" in ctx
