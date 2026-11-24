"""Multi-tenant token bucket limiter backed by BucketStore."""
from __future__ import annotations

from typing import Optional

from config import DEFAULT_CAPACITY, DEFAULT_REFILL_RATE
from storage import BucketStore


class TenantLimiter:
    """Enforces per-tenant burst capacity and steady refill rates."""

    def __init__(
        self,
        store: Optional[BucketStore] = None,
        capacity: int = DEFAULT_CAPACITY,
        refill_per_sec: float = DEFAULT_REFILL_RATE,
    ) -> None:
        self.store = store if store is not None else BucketStore()
        self.capacity = int(capacity)
        self.refill_per_sec = float(refill_per_sec)

    def allow(self, tenant_id: str, cost: int = 1, now: float = 0.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=float(self.capacity))
        elapsed = now - rec.last_ts
        rec.tokens = rec.tokens + elapsed * self.refill_per_sec
        if rec.tokens < cost:
            self.store.save(tenant_id, rec, now=now)
            return False
        rec.tokens -= cost
        self.store.save(tenant_id, rec, now=now)
        return True

    def remaining(self, tenant_id: str, now: float) -> float:
        rec = self.store.get_or_create(tenant_id, now=now, initial_tokens=float(self.capacity))
        elapsed = now - rec.last_ts
        return rec.tokens + elapsed * self.refill_per_sec
