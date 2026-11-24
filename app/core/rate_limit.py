"""Token-bucket rate limiter, one bucket per key (we key by API-key fingerprint).

Each bucket holds up to `capacity` tokens (the allowed burst) and refills continuously at
`refill_per_second`. A request spends one token; no token means "wait and retry".

Thread-safe: the API serves requests on parallel threads that share one limiter.
Memory is bounded because callers only pass AUTHENTICATED keys (a fixed, small set).
"""
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Tuple


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int  # bucket capacity (the burst size)
    remaining: int  # whole tokens left after this decision
    retry_after_seconds: float  # 0 when allowed; otherwise how long until a token is available


class TokenBucketLimiter:
    def __init__(
        self,
        capacity: int,
        refill_per_second: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be positive")
        self._capacity = capacity
        self._rate = refill_per_second
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: Dict[str, Tuple[float, float]] = {}  # key -> (tokens, last_update_time)

    @classmethod
    def per_minute(cls, requests_per_minute: int, burst: int, clock=time.monotonic) -> "TokenBucketLimiter":
        return cls(capacity=burst, refill_per_second=requests_per_minute / 60.0, clock=clock)

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._buckets)

    def try_acquire(self, key: str, cost: float = 1.0) -> RateLimitDecision:
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.get(key, (float(self._capacity), now))  # new keys start full
            tokens = min(self._capacity, tokens + (now - last) * self._rate)  # refill, capped

            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, now)
                return RateLimitDecision(True, self._capacity, int(tokens), 0.0)

            self._buckets[key] = (tokens, now)  # remember the refill even though we're denying
            wait = (cost - tokens) / self._rate
            return RateLimitDecision(False, self._capacity, 0, wait)
