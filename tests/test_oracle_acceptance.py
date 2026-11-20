import subprocess
import sys

from agent import (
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
