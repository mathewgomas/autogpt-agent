class TokenBucket:
    def __init__(self, capacity: int, refill_per_sec: float) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = float(capacity)
        self.last_ts = 0.0

    def consume(self, amount: int, now: float) -> bool:
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False
