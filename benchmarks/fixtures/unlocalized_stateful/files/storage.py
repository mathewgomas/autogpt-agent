"""In-memory tenant bucket store with TTL expiration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from config import DEFAULT_CAPACITY, IDLE_TTL_SECONDS


@dataclass
class BucketRecord:
    tokens: float
    last_ts: float
    updated_at: float


class BucketStore:
    """Stores per-tenant token bucket state with idle TTL cleanup."""

    def __init__(self, idle_ttl: float = IDLE_TTL_SECONDS) -> None:
        self.idle_ttl = float(idle_ttl)
        self._records: Dict[str, BucketRecord] = {}

    def get_or_create(
        self,
        tenant_id: str,
        now: float,
        initial_tokens: float = float(DEFAULT_CAPACITY),
    ) -> BucketRecord:
        rec = self._records.get(tenant_id)
        if rec is not None and (now - rec.updated_at) >= self.idle_ttl:
            del self._records[tenant_id]
            rec = None
        if rec is None:
            rec = BucketRecord(
                tokens=float(initial_tokens),
                last_ts=float(now),
                updated_at=float(now),
            )
            self._records[tenant_id] = rec
        return rec

    def save(self, tenant_id: str, record: BucketRecord, now: Optional[float] = None) -> None:
        self._records[tenant_id] = record

    def active_count(self) -> int:
        return len(self._records)
