from pathlib import Path

from tools.name_check import undefined_name_error


def test_new_undefined_helper_is_flagged():
    old = "def f(a):\n    return a\n"
    new = "def f(a):\n    return helper(a)\n"
    err = undefined_name_error(old, new)
    assert err and "helper" in err


def test_params_locals_comprehensions_builtins_and_imports_are_fine():
    new = (
        "import math\nfrom os import path\n\n"
        "def f(xs, k=3):\n"
        "    total = sum(x * k for x in xs)\n"
        "    try:\n"
        "        return math.sqrt(total) + len(path.sep)\n"
        "    except ValueError as exc:\n"
        "        return str(exc)\n"
    )
    assert undefined_name_error("def f(xs, k=3):\n    return 0\n", new) is None


def test_names_already_undefined_before_the_rewrite_are_not_blamed():
    old = "def f():\n    return missing()\n"
    new = "def f():\n    return missing() + 1\n"
    assert undefined_name_error(old, new) is None


def test_star_imports_disable_the_check():
    new = "from m import *\n\ndef f():\n    return g()\n"
    assert undefined_name_error("def f():\n    return 1\n", new) is None


def test_syntax_errors_are_left_to_other_validators():
    assert undefined_name_error("def f():\n    return 1\n", "def f(:\n") is None


def test_message_lists_what_is_actually_imported():
    new = (
        "from subtotal import compute_tier_total\n\n"
        "def finalize_order(tier, base_price):\n"
        "    return lookup_tier_surcharge(tier, base_price)\n"
    )
    err = undefined_name_error("def finalize_order(tier, base_price):\n    return 0\n", new)
    assert "lookup_tier_surcharge" in err and "compute_tier_total" in err


def test_agent_runs_the_check_before_accepting_a_rewrite():
    assert "undefined_name_error(" in Path("agent.py").read_text(encoding="utf-8")
