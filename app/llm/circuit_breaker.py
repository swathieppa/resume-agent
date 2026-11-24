"""A circuit breaker: stop calling a provider that keeps failing, and re-test it later.

States:
  CLOSED     normal. Calls go through. N consecutive failures -> OPEN.
  OPEN       calls are skipped instantly (no waiting on a dead service) until
             `recovery_seconds` have passed.
  HALF_OPEN  recovery time is up: let exactly ONE call through as a probe.
             Probe succeeds -> CLOSED.  Probe fails -> OPEN again (fresh timer).

Thread-safe: the API serves requests on parallel threads that share one breaker.
"""
import threading
import time
from typing import Callable

from app.core.logging import get_logger
from app.core.metrics import get_metrics

log = get_logger(__name__)

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 2,
        recovery_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")
        self.name = name
        self._threshold = failure_threshold
        self._recovery = recovery_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        get_metrics().circuit_state(name, CLOSED)  # so the series exists from startup

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def allow(self) -> bool:
        """May a call go to this provider right now?"""
        with self._lock:
            if self._state == CLOSED:
                return True
            if self._state == OPEN:
                if self._clock() - self._opened_at < self._recovery:
                    return False
                self._state = HALF_OPEN
                self._probe_in_flight = False
                log.info("circuit_half_open", extra={"provider": self.name})
                get_metrics().circuit_state(self.name, HALF_OPEN)
            # HALF_OPEN: only the first caller becomes the probe.
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    def record_success(self, *, deliberate: bool = False) -> None:
        """`deliberate=True` means the caller KNEW the circuit was open and tried anyway (the router's
        last-resort path), so a success is genuine evidence of recovery, unlike a stale result."""
        with self._lock:
            if self._state == OPEN and not deliberate:
                # A late result from a call that STARTED before the circuit tripped (with many
                # requests in flight this happens constantly). It says nothing about whether the
                # provider has recovered, so it must not re-close the circuit: only a probe, after
                # the recovery time, may do that. (Found by the load test: without this, a provider
                # failing 40% of the time made the circuit flap open/closed dozens of times.)
                return
            if self._state != CLOSED:
                log.info("circuit_closed", extra={"provider": self.name})
                get_metrics().circuit_state(self.name, CLOSED)
            self._state = CLOSED
            self._failures = 0
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._probe_in_flight = False
            if self._state == HALF_OPEN:
                self._trip("probe_failed")
                return
            self._failures += 1
            if self._state == CLOSED and self._failures >= self._threshold:
                self._trip("consecutive_failures")

    def cancel_probe(self) -> None:
        """A probe ended in neither success nor a provider failure (e.g. a bug raised).
        Free the probe slot so the breaker can't get stuck in HALF_OPEN."""
        with self._lock:
            self._probe_in_flight = False

    def _trip(self, reason: str) -> None:  # caller holds the lock
        self._state = OPEN
        self._opened_at = self._clock()
        get_metrics().circuit_state(self.name, OPEN)
        get_metrics().circuit_opened(self.name)
        log.warning(
            "circuit_opened",
            extra={
                "provider": self.name,
                "reason": reason,
                "consecutive_failures": self._failures,
                "recovery_seconds": self._recovery,
            },
        )
