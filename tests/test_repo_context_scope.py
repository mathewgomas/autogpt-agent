import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tools.repo_graph import format_repo_context

FILES = {
    "rate_table.py": 'TIER_RATES = {"GOLD": 0.075}\n\ndef lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n    if tier_code not in TIER_RATES:\n        raise KeyError(f"Unknown tier code: {tier_code}")\n    return round(net_amount * TIER_RATES[tier_code], 2)\n',
    "subtotal.py": 'from rate_table import lookup_tier_surcharge\n\ndef compute_tier_total(tier_code: str, base_price: float) -> float:\n    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)\n',
    "checkout.py": 'from subtotal import compute_tier_total\n\ndef finalize_order(tier: str, base_price: float) -> float:\n    normalized = tier.strip().lower()\n    return compute_tier_total(normalized, base_price)\n',
    "test_checkout_2hop.py": 'from checkout import finalize_order\n\ndef test_finalize_order_gold():\n    assert finalize_order("gold", 200.0) == 215.0\n',
}


@pytest.fixture
def repo(tmp_path):
    for name, body in FILES.items():
        (tmp_path / name).write_text(body)
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path, capture_output=True, text=True,
    ).stdout
    return str(tmp_path), out


def _scope(ctx: str) -> str:
    return next((l for l in ctx.splitlines() if l.startswith("Names defined or imported in")), "")


def test_scope_lists_only_names_local_to_target(repo):
    cwd, out = repo
    ctx = format_repo_context(cwd, out, target="checkout.py", budget=900)
    line = _scope(ctx)
    assert "finalize_order" in line and "compute_tier_total" in line
    assert "lookup_tier_surcharge" not in line
    assert "only after you import it" in line
    assert len(ctx) <= 900


def test_imported_helper_is_listed_for_its_importer(repo):
    cwd, out = repo
    assert "lookup_tier_surcharge" in _scope(format_repo_context(cwd, out, target="subtotal.py", budget=900))


def test_absolute_target_path_is_accepted(repo):
    cwd, out = repo
    line = _scope(format_repo_context(cwd, out, target=str(Path(cwd) / "checkout.py"), budget=900))
    assert "Names defined or imported in checkout.py" in line


def test_no_target_leaves_output_without_scope_line(repo):
    cwd, out = repo
    assert _scope(format_repo_context(cwd, out, budget=900)) == ""


def test_missing_target_is_ignored(repo):
    cwd, out = repo
    assert _scope(format_repo_context(cwd, out, target="nope.py", budget=900)) == ""


def test_every_agent_call_site_passes_target():
    src = (Path(__file__).resolve().parents[1] / "agent.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_build_repo_context"]
    assert len(calls) >= 4
    assert all(any(k.arg == "target" for k in c.keywords) for c in calls)
