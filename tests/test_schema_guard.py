from benchmarks.runner import OUTCOME_FAIL, classify_outcome
from tools.file_tools import patch_file
from tools.schema_guard import validate_domain_attributes


def _seed_store_workspace(tmp_path):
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

    def save(self, tenant_id: str, record: BucketRecord, now: float | None = None) -> None:
        pass
""",
        encoding="utf-8",
    )


def test_schema_guard_rejects_nonexistent_dataclass_attribute_via_return_type(tmp_path):
    _seed_store_workspace(tmp_path)
    bad_candidate = """
from storage import BucketStore

class TenantLimiter:
    def __init__(self):
        self.store = BucketStore()

    def allow(self, tenant_id: str, now: float) -> bool:
        rec = self.store.get_or_create(tenant_id, now=now)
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


def test_schema_guard_rejects_unknown_method_on_self_attribute_receiver(tmp_path):
    _seed_store_workspace(tmp_path)
    bad_candidate = """
from storage import BucketStore

class TenantLimiter:
    def __init__(self):
        self.store = BucketStore()

    def allow(self, tenant_id: str, now: float) -> bool:
        rec = self.store.get_bucket(tenant_id)
        return rec is not None
"""
    err = validate_domain_attributes(bad_candidate, tmp_path)
    assert err is not None
    assert "self.store.get_bucket" in err
    assert "BucketStore" in err
    assert "get_or_create" in err


def test_schema_guard_allows_dynamic_and_ambiguous_receivers(tmp_path):
    _seed_store_workspace(tmp_path)
    dynamic_candidate = """
def helper(untyped_obj, payload: dict):
    val = getattr(untyped_obj, "custom_field", None)
    return untyped_obj.anything_goes + payload.get("k", 0) + (val or 0)
"""
    assert validate_domain_attributes(dynamic_candidate, tmp_path) is None


def test_schema_guard_allows_legitimate_new_field_defined_in_candidate(tmp_path):
    _seed_store_workspace(tmp_path)
    updated_storage = """
from dataclasses import dataclass

@dataclass
class BucketRecord:
    tokens: float
    last_ts: float
    updated_at: float
    burst_count: int = 0

def bump(rec: BucketRecord) -> int:
    rec.burst_count += 1
    return rec.burst_count
"""
    assert validate_domain_attributes(updated_storage, tmp_path) is None


def test_patch_file_rejects_unknown_domain_attribute_without_modifying_disk(tmp_path):
    _seed_store_workspace(tmp_path)
    limiter = tmp_path / "limiter.py"
    orig = (
        "from storage import BucketStore\n\n"
        "class TenantLimiter:\n"
        "    def __init__(self):\n"
        "        self.store = BucketStore()\n\n"
        "    def allow(self, tenant_id: str, now: float) -> bool:\n"
        "        rec = self.store.get_or_create(tenant_id, now=now)\n"
        "        return rec.tokens > 0\n"
    )
    limiter.write_text(orig, encoding="utf-8")
    out = patch_file(
        str(limiter),
        "return rec.tokens > 0",
        "return rec.nonexistent_counter > 0",
    )
    assert out.startswith("Rejected patch:")
    assert "BucketRecord" in out
    assert limiter.read_text(encoding="utf-8") == orig


def test_patch_file_rejects_newly_introduced_undefined_name_without_modifying_disk(tmp_path):
    checkout = tmp_path / "checkout.py"
    orig = (
        "from subtotal import compute_tier_total\n\n"
        "def finalize_order(tier: str, base_price: float) -> float:\n"
        "    return compute_tier_total(tier.strip().lower(), base_price)\n"
    )
    checkout.write_text(orig, encoding="utf-8")

    out = patch_file(
        str(checkout),
        "    return compute_tier_total(tier.strip().lower(), base_price)",
        "    if tier not in TIER_RATES:\n        raise KeyError(tier)\n    return compute_tier_total(tier.strip().lower(), base_price)",
    )
    assert out.startswith("Rejected patch:")
    assert "TIER_RATES" in out
    assert checkout.read_text(encoding="utf-8") == orig

    ok = patch_file(
        str(checkout),
        "from subtotal import compute_tier_total",
        "from rate_table import TIER_RATES\nfrom subtotal import compute_tier_total",
    )
    assert ok == f"Successfully patched '{checkout}'"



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


def test_schema_guard_resolves_ternary_self_store_initialization(tmp_path):
    _seed_store_workspace(tmp_path)
    bad_candidate = """
from typing import Optional
from storage import BucketStore

class TenantLimiter:
    def __init__(self, store: Optional[BucketStore] = None):
        self.store = store if store is not None else BucketStore()

    def allow(self, tenant_id: str, now: float) -> bool:
        rec = self.store.get(tenant_id)
        return rec is not None
"""
    err = validate_domain_attributes(bad_candidate, tmp_path)
    assert err is not None
    assert "self.store.get" in err
    assert "BucketStore" in err
