from agent import (
    build_function_prompt,
    failing_test_source,
    failure_evidence,
    rewrite_limit_reached,
    update_pytest_failure_state,
    repeated_failure_rewrite_due,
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



def test_pytest_failure_state_counts_repeats_and_resets_on_success():
    signature, count = update_pytest_failure_state(1, "same failure", None, 0)
    assert signature == (1, "same failure")
    assert count == 1

    signature, count = update_pytest_failure_state(1, "same failure", signature, count)
    assert count == 2

    signature, count = update_pytest_failure_state(1, "different failure", signature, count)
    assert signature == (1, "different failure")
    assert count == 1

    signature, count = update_pytest_failure_state(0, "", signature, count)
    assert signature is None
    assert count == 0


def test_repeated_failure_recovery_threshold_is_not_an_exact_match():
    assert repeated_failure_rewrite_due(1, "repair", False) is False
    assert repeated_failure_rewrite_due(2, "repair", False) is True
    assert repeated_failure_rewrite_due(3, "repair", False) is True
    assert repeated_failure_rewrite_due(4, "repair", False) is True
    assert repeated_failure_rewrite_due(4, "repair", True) is False
    assert repeated_failure_rewrite_due(4, "review", False) is False


def test_apply_deterministic_retry_result_preserves_failure_state_unless_passed(tmp_path):
    from agent import apply_deterministic_retry_result

    prev_sig = (1, "FAILED test_limiter.py::test_x")
    prev_failure = "FAILED test_limiter.py::test_x"
    target_fp = tmp_path / "limiter.py"
    target_fp.write_text("stale_snapshot\n", encoding="utf-8")

    # 1. None (pattern not applicable): leaves signature, count, and last_failure untouched; restores file
    ok, fail_out, sig, count = apply_deterministic_retry_result(
        None,
        prev_failure,
        prev_sig,
        2,
        target_fp=target_fp,
        restore_src="edited_by_model\n",
    )
    assert ok is False
    assert fail_out == prev_failure
    assert sig == prev_sig
    assert count == 2
    assert target_fp.read_text(encoding="utf-8") == "edited_by_model\n"

    # 2. Failed retry (False, det_err): leaves model failure state untouched; restores file
    target_fp.write_text("stale_snapshot\n", encoding="utf-8")
    ok, fail_out, sig, count = apply_deterministic_retry_result(
        (False, "DIFFERENT deterministic failure"),
        prev_failure,
        prev_sig,
        2,
        target_fp=target_fp,
        restore_src="edited_by_model\n",
    )
    assert ok is False
    assert fail_out == prev_failure
    assert sig == prev_sig
    assert count == 2
    assert target_fp.read_text(encoding="utf-8") == "edited_by_model\n"

    # 3. Successful retry (True, pass_out): marks succeeded and resets failure tracking
    ok, fail_out, sig, count = apply_deterministic_retry_result(
        (True, "5 passed in 0.02s"),
        prev_failure,
        prev_sig,
        2,
    )
    assert ok is True
    assert sig is None
    assert count == 0


def test_build_stateful_diagnosis_detects_cross_module_ignored_timestamp_param(tmp_path):
    from agent import build_stateful_diagnosis

    (tmp_path / "storage.py").write_text(
        "class BucketStore:\n"
        "    def __init__(self, idle_ttl: float = 10.0):\n"
        "        self.idle_ttl = idle_ttl\n"
        "        self._records = {}\n"
        "    def get_or_create(self, tenant_id: str, now: float):\n"
        "        rec = self._records.get(tenant_id)\n"
        "        if rec is not None and (now - rec.updated_at) >= self.idle_ttl:\n"
        "            del self._records[tenant_id]\n"
        "            rec = None\n"
        "        return rec\n"
        "    def save(self, tenant_id: str, record, now=None) -> None:\n"
        "        self._records[tenant_id] = record\n",
        encoding="utf-8",
    )
    limiter_src = (
        "class TenantLimiter:\n"
        "    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now)\n"
        "        self.store.save(tenant_id, rec, now=now)\n"
        "        return True\n"
    )
    (tmp_path / "limiter.py").write_text(limiter_src, encoding="utf-8")
    failure = "FAILED test_limiter.py::test_active_tenant_is_not_evicted_before_idle_ttl\nAssertionError\n"

    diag = build_stateful_diagnosis(
        limiter_src,
        "TenantLimiter.allow",
        failure,
        cwd=str(tmp_path),
        target_file="limiter.py",
    )
    assert "CRITICAL CROSS-MODULE STATE PERSISTENCE INVARIANT:" in diag
    assert "storage.py::BucketStore.save" in diag
    assert "record.updated_at" in diag
    assert "BucketStore.get_or_create" in diag
