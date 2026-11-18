from agent import (
    build_function_prompt,
    failing_test_source,
    failure_evidence,
    rewrite_limit_reached,
)
from tools.file_tools import patch_file


def _long_failure():
    return (
        "____ test_total ____\n"
        ">       assert total(100, 20) == 120.0\n"
        "E       assert 100.2 == 120.0\n"
        "E        +  where 100.2 = total(100, 20)\n"
        + "\n".join(f"captured log line {i}" for i in range(200))
        + "\nFAILED tests/test_t.py::test_total - assert 100.2 == 120.0\n"
    )


def test_failure_evidence_keeps_assertion_and_values_from_a_long_report():
    failure = _long_failure()
    assert "assert total(100, 20) == 120.0" not in failure[-600:]
    out = failure_evidence(failure)
    assert "assert total(100, 20) == 120.0" in out
    assert "E       assert 100.2 == 120.0" in out
    assert "FAILED tests/test_t.py::test_total" in out
    assert "captured log line" not in out
    assert len(out) < len(failure)


def test_short_failure_is_unchanged():
    assert failure_evidence("short report") == "short report"


def test_function_prompt_carries_expected_and_actual_values():
    msg = build_function_prompt("m.py", "total", "def total(a, b):\n    # TODO", "", _long_failure())
    assert "assert 100.2 == 120.0" in msg and "total(100, 20) == 120.0" in msg


def test_rewrite_budget_is_per_target_and_global():
    assert rewrite_limit_reached(3, 3) is True
    assert rewrite_limit_reached(1, 5) is True
    assert rewrite_limit_reached(2, 4) is False


def test_failing_test_source_includes_decorators_and_used_fixtures(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_tax.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def rate():\n"
        "    return 20\n\n"
        "@pytest.mark.parametrize('qty', [1, 2])\n"
        "def test_tax(rate, qty):\n"
        "    assert rate * qty == 21\n\n"
        "def unrelated():\n"
        "    return 0\n",
        encoding="utf-8",
    )
    out = failing_test_source(str(tmp_path), "____ test_tax[1] ____\n")
    assert "def rate():" in out and "return 20" in out
    assert "@pytest.mark.parametrize('qty', [1, 2])" in out
    assert "assert rate * qty == 21" in out and "unrelated" not in out


def test_patch_file_rejects_a_function_header_only_target(tmp_path):
    p = tmp_path / "m.py"
    src = "def f(x):\n    return x\n"
    p.write_text(src, encoding="utf-8")
    out = patch_file(str(p), "def f(x):", "def f(x, y=0):")
    assert out.startswith("Rejected patch: target_block") and "only a function header" in out
    assert p.read_text(encoding="utf-8") == src


def test_patch_file_accepts_a_whole_function(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("def f(x):\n    return x\n", encoding="utf-8")
    out = patch_file(str(p), "def f(x):\n    return x", "def f(x):\n    return x + 1")
    assert out.startswith("Successfully patched")
    assert "return x + 1" in p.read_text(encoding="utf-8")
