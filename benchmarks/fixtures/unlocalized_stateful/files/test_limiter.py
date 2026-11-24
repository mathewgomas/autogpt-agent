"""Behavioral tests for multi-tenant rate limiting and idle TTL storage."""
from limiter import TenantLimiter
from storage import BucketStore


def test_active_tenant_is_not_evicted_before_idle_ttl():
    store = BucketStore(idle_ttl=10.0)
    lim = TenantLimiter(store=store, capacity=5, refill_per_sec=0.0)

    # Tenant consumes 4 of 5 tokens at t=0
    assert lim.allow("acme", cost=4, now=0.0) is True
    # Active traffic at t=6 refreshes activity timestamp
    assert lim.allow("acme", cost=1, now=6.0) is True
    # At t=12 (12s since creation, but only 6s since last activity), bucket must NOT reset
    assert lim.allow("acme", cost=1, now=12.0) is False


def test_exact_ttl_boundary_preserves_bucket_and_beyond_ttl_resets():
    store = BucketStore(idle_ttl=10.0)
    lim = TenantLimiter(store=store, capacity=5, refill_per_sec=0.0)

    assert lim.allow("beta", cost=5, now=0.0) is True
    # Exactly at idle_ttl (10.0s elapsed) should still be retained
    assert lim.allow("beta", cost=1, now=10.0) is False
    # Strictly past idle_ttl (10.1s elapsed) evicts and resets full burst capacity
    assert lim.allow("beta", cost=5, now=10.1) is True


def test_refill_cursor_advances_and_caps_at_capacity():
    lim = TenantLimiter(capacity=10, refill_per_sec=2.0)

    # Long idle period must not inflate tokens above capacity=10
    assert lim.remaining("gamma", now=100.0) == 10.0
    assert lim.allow("gamma", cost=8, now=100.0) is True
    # 2 seconds later: 2 + (2 * 2.0) = 6 tokens available
    assert lim.allow("gamma", cost=5, now=102.0) is True
    # Only 1 token remains at t=102.0; second request of cost=2 must fail
    assert lim.allow("gamma", cost=2, now=102.0) is False


def test_backward_clock_skew_does_not_drain_tokens_or_isolate_tenants():
    lim = TenantLimiter(capacity=6, refill_per_sec=1.0)

    assert lim.allow("t1", cost=3, now=10.0) is True
    # Out-of-order timestamp (now=8.0 < last_ts=10.0) must clamp elapsed to 0
    assert lim.remaining("t1", now=8.0) == 3.0
    assert lim.allow("t1", cost=3, now=8.0) is True
    assert lim.allow("t1", cost=1, now=10.0) is False
    # Tenant t2 remains completely unaffected
    assert lim.allow("t2", cost=6, now=10.0) is True
