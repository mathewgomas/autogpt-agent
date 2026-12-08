import agent
import subprocess
import sys

from agent import (
    _find_undefined_symbol_target,
    apply_function_rewrite,
    module_level_code_error,
    validate_new_imports,
)
from tools.name_check import undefined_name_error

FILES = {
    "rate_table.py": (
        'TIER_RATES = {"GOLD": 0.075, "SILVER": 0.125, "BASIC": 0.18}\n\n'
        "def lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n"
        "    if tier_code not in TIER_RATES:\n"
        '        raise KeyError(f"Unknown tier code: {tier_code}")\n'
        "    return round(net_amount * TIER_RATES[tier_code], 2)\n"
    ),
    "subtotal.py": (
        "from rate_table import lookup_tier_surcharge\n\n"
        "def compute_tier_total(tier_code: str, base_price: float) -> float:\n"
        "    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)\n"
    ),
    "checkout.py": (
        "from subtotal import compute_tier_total\n\n"
        "def finalize_order(tier: str, base_price: float) -> float:\n"
        "    normalized = tier.strip().lower()\n"
        "    return compute_tier_total(normalized, base_price)\n"
    ),
    "test_checkout_2hop.py": (
        "from checkout import finalize_order\n\n"
        "def test_finalize_order_gold():\n"
        '    assert finalize_order("gold", 200.0) == 215.0\n\n'
        "def test_finalize_order_silver():\n"
        '    assert finalize_order("silver", 100.0) == 112.5\n'
    ),
}

FIX_CHECKOUT = (
    "def finalize_order(tier: str, base_price: float) -> float:\n"
    "    normalized = tier.strip().upper()\n"
    "    return compute_tier_total(normalized, base_price)\n"
)
FIX_RATE_TABLE = (
    "def lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:\n"
    "    key = tier_code.strip().upper()\n"
    "    if key not in TIER_RATES:\n"
    '        raise KeyError(f"Unknown tier code: {tier_code}")\n'
    "    return round(net_amount * TIER_RATES[key], 2)\n"
)
OBSERVED_BAD = (
    "def finalize_order(tier: str, base_price: float) -> float:\n"
    "    tier_surcharge = lookup_tier_surcharge(tier, base_price)\n"
    "    return round(base_price + tier_surcharge, 2)\n"
)


def _workspace(tmp_path):
    for name, body in FILES.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    return tmp_path


def _validate(tmp_path, filename, fn, code):
    src = (tmp_path / filename).read_text(encoding="utf-8")
    candidate, err = apply_function_rewrite(src, fn, code)
    if candidate is not None and err is None:
        err = validate_new_imports(src, candidate, str(tmp_path))
    if candidate is not None and err is None:
        err = module_level_code_error(candidate)
    if candidate is not None and err is None:
        err = undefined_name_error(src, candidate)
    return candidate, err


def _pytest_passes(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=tmp_path,
                          capture_output=True, text=True)
    return proc.returncode == 0


def test_baseline_fixture_fails(tmp_path):
    assert not _pytest_passes(_workspace(tmp_path))


def test_correct_fix_in_checkout_is_accepted_and_passes(tmp_path):
    ws = _workspace(tmp_path)
    candidate, err = _validate(ws, "checkout.py", "finalize_order", FIX_CHECKOUT)
    assert err is None and candidate
    (ws / "checkout.py").write_text(candidate, encoding="utf-8")
    assert _pytest_passes(ws)


def test_correct_fix_in_rate_table_is_accepted_and_passes(tmp_path):
    ws = _workspace(tmp_path)
    candidate, err = _validate(ws, "rate_table.py", "lookup_tier_surcharge", FIX_RATE_TABLE)
    assert err is None and candidate
    (ws / "rate_table.py").write_text(candidate, encoding="utf-8")
    assert _pytest_passes(ws)


def test_the_observed_bad_rewrite_is_rejected(tmp_path):
    ws = _workspace(tmp_path)
    _, err = _validate(ws, "checkout.py", "finalize_order", OBSERVED_BAD)
    assert err and "lookup_tier_surcharge" in err


def test_pick_target_routes_sink_exceptions_caller_first(tmp_path):
    ws = _workspace(tmp_path)
    cands = ["checkout.py", "subtotal.py", "rate_table.py"]
    key_err = (
        "================ FAILURES ================\n"
        "FAILED test_checkout_2hop.py::test_finalize_order_gold\n"
        "checkout.py:5: in finalize_order\n"
        "subtotal.py:4: in compute_tier_total\n"
        "rate_table.py:5: in lookup_tier_surcharge\n"
        "KeyError: 'Unknown tier code: gold'\n"
    )
    assert agent.pick_target(key_err, cands, str(ws)) == ("checkout.py", "finalize_order")


def test_local_callee_context_surfaces_two_hop_dict_keys(tmp_path):
    ws = _workspace(tmp_path)
    src = (ws / "checkout.py").read_text(encoding="utf-8")
    ctx = agent.local_callee_context(src, "finalize_order", str(ws))
    assert "compute_tier_total" in ctx
    assert "'GOLD'" in ctx and "'SILVER'" in ctx and "'BASIC'" in ctx
    assert "def lookup_tier_surcharge" not in ctx


def test_dropped_imported_helper_error_blocks_hardcoded_bypass(tmp_path):
    ws = _workspace(tmp_path)
    old_src = (ws / "checkout.py").read_text(encoding="utf-8")
    hardcoded = (
        "from subtotal import compute_tier_total\n\n"
        "def finalize_order(tier: str, base_price: float) -> float:\n"
        "    return base_price + 15.0\n"
    )
    err = agent.dropped_imported_helper_error(old_src, hardcoded, "finalize_order")
    assert err and "compute_tier_total" in err
    valid = old_src.replace(".lower()", ".upper()")
    assert agent.dropped_imported_helper_error(old_src, valid, "finalize_order") is None


def test_undefined_symbol_pivots_to_leaf_callee(tmp_path):
    ws = _workspace(tmp_path)
    _, err = _validate(ws, "checkout.py", "finalize_order", OBSERVED_BAD)
    assert err and "lookup_tier_surcharge" in err
    failure = (
        "= FAILURES =\n"
        "test_checkout_2hop.py:4: in test_finalize_order_gold\n"
        "checkout.py:5: in finalize_order\n"
        "subtotal.py:4: in compute_tier_total\n"
        "rate_table.py:5: in lookup_tier_surcharge\n"
        "E   KeyError: 'Unknown tier code: gold'\n"
    )
    pivot = _find_undefined_symbol_target(
        str(ws),
        "checkout.py",
        "finalize_order",
        err,
        failure,
        ["checkout.py", "subtotal.py", "rate_table.py"],
    )
    assert pivot == ("rate_table.py", "lookup_tier_surcharge")
