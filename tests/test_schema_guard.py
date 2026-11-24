from benchmarks.runner import OUTCOME_FAIL, classify_outcome
from tools.schema_guard import validate_domain_attributes


def test_schema_guard_rejects_nonexistent_dataclass_attribute(tmp_path):
    (tmp_path / "storage.py").write_text(
        """
from dataclasses import dataclass

@dataclass
class BucketRecord:
    tokens: float
    last_ts: float
    updated_at: float

class BucketStore:
    def get_or_create(self, tenant_id: str, now: float) -> BucketRecord:
        return BucketRecord(tokens=10.0, last_ts=now, updated_at=now)
""",
        encoding="utf-8",
    )

    bad_candidate = """
from storage import BucketStore

class TenantLimiter:
    def allow(self, store: BucketStore, tenant_id: str, now: float) -> bool:
        rec = store.get_or_create(tenant_id, now=now)
        elapsed = now - rec.last_refill_time
        return elapsed >= 0
"""
    err = validate_domain_attributes(bad_candidate, tmp_path)
    assert err is not None
    assert "rec.last_refill_time" in err
    assert "BucketRecord" in err
    assert "last_ts" in err

    good_candidate = bad_candidate.replace("rec.last_refill_time", "rec.last_ts")
    assert validate_domain_attributes(good_candidate, tmp_path) is None


def test_oracle_passed_cannot_exceed_post_test_passed():
    post_test_passed = False
    oracle_passed = True
    coupled = bool(post_test_passed and oracle_passed)
    assert coupled is False
    assert (
        classify_outcome(
            preflight_ok=True,
            baseline_ok=True,
            timed_out=False,
            agent_returncode=0,
            post_test_passed=post_test_passed,
            oracle_passed=coupled,
        )
        == OUTCOME_FAIL
    )
