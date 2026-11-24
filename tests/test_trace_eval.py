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


def test_trace_failing_call_traces_stateful_method_sequence(tmp_path):
    bucket_src = (
        "class TokenBucket:\n"
        "    def __init__(self, capacity: int, refill_per_sec: float) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.refill_per_sec = refill_per_sec\n"
        "        self.tokens = float(capacity)\n"
        "        self.last_ts = 0.0\n\n"
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    test_src = (
        "from rate_limiter import TokenBucket\n\n"
        "def test_token_bucket_multi_call_refill():\n"
        "    bucket = TokenBucket(capacity=10, refill_per_sec=1.0)\n"
        "    assert bucket.consume(8, now=0.0) is True\n"
        "    assert bucket.consume(4, now=2.0) is True\n"
        "    assert bucket.consume(2, now=2.0) is False\n"
    )
    (tmp_path / "rate_limiter.py").write_text(bucket_src, encoding="utf-8")
    (tmp_path / "test_rate_limiter.py").write_text(test_src, encoding="utf-8")

    failure = (
        ">       assert bucket.consume(2, now=2.0) is False\n"
        "E       assert True is False\n"
        "FAILED test_rate_limiter.py::test_token_bucket_multi_call_refill - assert True is False\n"
    )
    traced = trace_failing_call(str(tmp_path), "rate_limiter.py", "TokenBucket.consume", bucket_src, failure)
    assert "TokenBucket.consume(amount=8, now=0.0) -> True" in traced
    assert "TokenBucket.consume(amount=2, now=2.0) -> True" in traced
    assert "unchanged across calls:" in traced and "last_ts" in traced
    assert "self=TokenBucket(" not in traced


def test_trace_prompt_injection_is_opt_in(monkeypatch):
    from agent import _trace_prompt_enabled

    monkeypatch.delenv("ENABLE_TRACE_PROMPT", raising=False)
    assert _trace_prompt_enabled() is False

    monkeypatch.setenv("ENABLE_TRACE_PROMPT", "0")
    assert _trace_prompt_enabled() is False

    monkeypatch.setenv("ENABLE_TRACE_PROMPT", "1")
    assert _trace_prompt_enabled() is True


def test_trace_pytest_node_captures_sequential_object_state(tmp_path):
    from tools.trace_eval import summarize_trace, trace_pytest_node

    (tmp_path / "counter.py").write_text(
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.count = 0\n"
        "        self.last_ts = 0.0\n"
        "    def step(self, now: float) -> int:\n"
        "        self.count += 1\n"
        "        return self.count\n",
        encoding="utf-8",
    )
    (tmp_path / "test_counter.py").write_text(
        "from counter import Counter\n"
        "def test_seq():\n"
        "    c = Counter()\n"
        "    assert c.step(1.0) == 1\n"
        "    assert c.step(2.0) == 99\n",
        encoding="utf-8",
    )
    failure = "FAILED test_counter.py::test_seq - assert 2 == 99\nE       assert 2 == 99\n"
    raw = trace_pytest_node(str(tmp_path), failure, target_module="counter.py")
    summary = summarize_trace(raw, failure=failure)
    assert "Counter.step" in summary
    assert "unchanged across calls: last_ts=0.0" in summary
