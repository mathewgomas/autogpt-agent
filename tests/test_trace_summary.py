from tools.trace_eval import summarize_trace

NESTED = "compute(a=10, b=1)\n  half(x=10)\n  -> 5.0\n  h = 5.0\n  total = 5.0\n-> 6.0"


def test_final_call_is_the_target_not_its_callee():
    out = summarize_trace(NESTED, failure="E       assert 6.0 == 99")
    assert "compute(a=10, b=1) -> 6.0" in out
    assert "Final call returned 6.0" in out
    assert "returned 5.0" not in out
    assert "assert 6.0 == 99" in out


def test_callees_and_assignments_are_kept():
    out = summarize_trace(NESTED, failure="")
    assert "half(x=10) -> 5.0" in out
    assert "h = 5.0" in out and "total = 5.0" in out


def test_state_is_summarised_across_calls():
    raw = (
        "TokenBucket.consume(self=TokenBucket(capacity=10, last_ts=0.0), amount=8, now=0.0)\n"
        "-> True [TokenBucket(capacity=10, last_ts=0.0, tokens=2.0)]\n"
        "TokenBucket.consume(self=TokenBucket(capacity=10, last_ts=0.0), amount=2, now=2.0)\n"
        "-> True [TokenBucket(capacity=10, last_ts=0.0, tokens=0.0)]\n"
    )
    out = summarize_trace(raw, failure="E       assert True is False")
    assert "TokenBucket.consume(amount=8, now=0.0) -> True" in out
    assert "unchanged across calls: capacity=10, last_ts=0.0" in out
    assert "updated: tokens=0.0" in out
    assert "assert True is False" in out


def test_exceptions_are_reported():
    out = summarize_trace("boom(a=1)\n  x = 1\nraised ZeroDivisionError: division by zero")
    assert "raised ZeroDivisionError" in out


def test_init_calls_are_hidden():
    raw = "Foo.__init__(self=Foo(), x=1)\n-> None\nFoo.get(self=Foo(x=1))\n-> 1 [Foo(x=1)]"
    out = summarize_trace(raw)
    assert "__init__" not in out and "Foo.get()" in out


def test_empty_trace_gives_empty_summary():
    assert summarize_trace("") == "" and summarize_trace("   \n") == ""


def test_call_labels_are_relative_to_the_end():
    raw = "\n".join(f"Counter.inc(self=Counter(n={i}))\n-> {i + 1}" for i in range(30))
    out = summarize_trace(raw, failure="E       assert 30 == 0")
    assert "last call: Counter.inc() -> 30" in out
    assert "1 before last" in out and "2 before last" in out
    assert "Call 28" not in out
