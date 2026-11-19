from agent import (
    build_function_prompt,
    describe_rewrite_rejection,
    trace_failing_call,
)
from tools.trace_eval import trace_call

HELPER_SRC = "def half(x):\n    return x / 2\n"
CALC_SRC = (
    "from helper_mod import half\n\n"
    "def compute(a, b):\n"
    "    h = half(a)\n"
    "    total = a - h\n"
    "    return total + b\n"
)


def _workspace(tmp_path):
    (tmp_path / "helper_mod.py").write_text(HELPER_SRC, encoding="utf-8")
    (tmp_path / "calc.py").write_text(CALC_SRC, encoding="utf-8")
    return str(tmp_path)


def test_trace_shows_callee_values_and_assignments(tmp_path):
    out = trace_call(_workspace(tmp_path), "calc.py", "compute", {"a": 10, "b": 1})
    assert "compute(a=10, b=1)" in out
    assert "half(x=10)" in out and "-> 5.0" in out
    assert "h = 5.0" in out and "total = 5.0" in out
    assert out.splitlines()[-1] == "-> 6.0"


def test_trace_reports_exceptions(tmp_path):
    (tmp_path / "boom.py").write_text("def boom(a):\n    return 1 / 0\n", encoding="utf-8")
    out = trace_call(str(tmp_path), "boom.py", "boom", {"a": 1})
    assert "boom(a=1)" in out and "raised ZeroDivisionError" in out


def test_trace_times_out_quietly(tmp_path):
    (tmp_path / "spin.py").write_text("def spin():\n    while True:\n        pass\n", encoding="utf-8")
    assert trace_call(str(tmp_path), "spin.py", "spin", {}, timeout=1.0) == ""


def test_trace_failing_call_binds_from_the_assertion(tmp_path):
    cwd = _workspace(tmp_path)
    failure = ">       assert compute(10, 1) == 99\nE       assert 6.0 == 99\n"
    assert "-> 6.0" in trace_failing_call(cwd, "calc.py", "compute", CALC_SRC, failure)
    assert trace_failing_call(cwd, "calc.py", "compute", CALC_SRC, "no assertion here") == ""
    partial = ">       assert compute(10) == 99\n"
    assert trace_failing_call(cwd, "calc.py", "compute", CALC_SRC, partial) == ""


def test_rejection_guidance_includes_the_trace_and_drops_the_benchmark_hint():
    msg = describe_rewrite_rejection(
        "Your function logic is unchanged.", CALC_SRC, "compute", trace="compute(a=1)\n-> 2"
    )
    assert "-> 2" in msg and "do NOT repeat" in msg
    assert "0.05" not in msg and "decimal fractions" not in msg


def test_rejection_guidance_without_a_trace_still_works():
    msg = describe_rewrite_rejection("Your function logic is unchanged.", CALC_SRC, "compute")
    assert "Evaluating it" not in msg and "do NOT repeat" in msg


def test_function_prompt_includes_the_trace_when_given():
    msg = build_function_prompt(
        "calc.py", "compute", "def compute(a, b):\n    # TODO", "", "failure",
        trace="compute(a=10, b=1)\n-> 6.0",
    )
    assert "Evaluating the current implementation" in msg and "-> 6.0" in msg
