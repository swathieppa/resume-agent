import logging
import threading

import pytest

from app.core.errors import LLMUnavailableError
from app.llm.circuit_breaker import CLOSED, HALF_OPEN, OPEN, CircuitBreaker
from app.llm.fake import FakeLLMClient
from app.llm.router import LLMRouter
from app.orchestrator.pipeline import ResumePipeline
from tests.test_orchestrator import HAPPY, Clock, TickingFake, make_request

DOWN = LLMUnavailableError("provider down")


def breaker(threshold=2, recovery=60, clock=None):
    clock = clock or Clock()
    return CircuitBreaker("gemini", threshold, recovery, clock), clock


# ======================================================================== the breaker alone
def test_starts_closed_and_allows_calls():
    b, _ = breaker()
    assert b.state == CLOSED and b.allow()


def test_opens_after_consecutive_failures_and_then_blocks():
    b, _ = breaker(threshold=2)
    b.allow(); b.record_failure()
    assert b.state == CLOSED  # one failure is a blip, not a pattern
    b.allow(); b.record_failure()
    assert b.state == OPEN
    assert b.allow() is False


def test_a_success_resets_the_failure_count():
    b, _ = breaker(threshold=2)
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state == CLOSED  # failures were not consecutive


def test_stays_blocked_until_the_recovery_time_has_passed():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()
    clock.now = 59.9
    assert b.allow() is False
    clock.now = 60.0
    assert b.allow() is True and b.state == HALF_OPEN


def test_half_open_lets_exactly_one_probe_through():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()
    clock.now = 100
    assert b.allow() is True  # the probe
    assert b.allow() is False  # everyone else keeps skipping while the probe is in flight
    assert b.allow() is False


def test_successful_probe_closes_the_circuit():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()
    clock.now = 100
    b.allow(); b.record_success()
    assert b.state == CLOSED and b.allow() and b.allow()


def test_failed_probe_reopens_with_a_fresh_timer():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()  # opened at t=0
    clock.now = 100
    b.allow(); b.record_failure()  # probe fails at t=100
    assert b.state == OPEN
    clock.now = 159
    assert b.allow() is False  # a NEW 60s window started at t=100
    clock.now = 160
    assert b.allow() is True


def test_a_late_success_from_a_call_started_before_the_trip_does_not_close_an_open_circuit():
    """Found by the load test: two calls start while the circuit is closed; one fails and trips it; the
    other (a 'stale' call) then succeeds. That late success says nothing about recovery, so only a
    probe after the recovery time may close the circuit. Before the fix this re-closed it instantly,
    and a provider failing 40% of the time made the circuit flap open/closed constantly."""
    b, clock = breaker(threshold=1, recovery=60)
    assert b.allow() and b.allow()  # two calls are now in flight
    b.record_failure()  # the first fails: trips
    assert b.state == OPEN
    b.record_success()  # the second, started before the trip, succeeds
    assert b.state == OPEN  # still open
    assert b.allow() is False  # new calls keep skipping the provider
    clock.now = 61
    assert b.allow() is True  # and a proper probe is allowed after the recovery time
    b.record_success()
    assert b.state == CLOSED


def test_a_late_failure_while_open_does_not_extend_or_reset_the_recovery_timer():
    b, clock = breaker(threshold=1, recovery=60)
    assert b.allow() and b.allow()
    b.record_failure()  # trips at t=0
    clock.now = 40
    b.record_failure()  # a stale failure arrives at t=40
    clock.now = 60
    assert b.allow() is True  # the window still ends at t=60, not t=100


def test_cancel_probe_frees_the_slot_so_the_breaker_cannot_wedge():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()
    clock.now = 100
    assert b.allow() is True  # probe taken...
    b.cancel_probe()  # ...but it ended in a bug, not a verdict
    assert b.allow() is True  # next caller may probe


def test_state_changes_are_logged(caplog):
    b, clock = breaker(threshold=1, recovery=60)
    with caplog.at_level(logging.INFO):
        b.record_failure()
        clock.now = 61
        b.allow()
        b.record_success()
    events = [r.getMessage() for r in caplog.records]
    assert events == ["circuit_opened", "circuit_half_open", "circuit_closed"]
    opened = caplog.records[0]
    assert opened.provider == "gemini" and opened.recovery_seconds == 60


def test_only_one_of_many_concurrent_callers_becomes_the_probe():
    b, clock = breaker(threshold=1, recovery=60)
    b.record_failure()
    clock.now = 100
    results, barrier = [], threading.Barrier(20)

    def worker():
        barrier.wait()
        results.append(b.allow())

    threads = [threading.Thread(target=worker) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(True) == 1


@pytest.mark.parametrize("kwargs", [{"failure_threshold": 0}, {"recovery_seconds": 0}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        CircuitBreaker("x", **{"failure_threshold": 2, "recovery_seconds": 60, **kwargs})


# ======================================================================== inside the router
def make_router(primary_replies, backup_replies, threshold=2, recovery=60):
    clock = Clock()
    primary, backup = FakeLLMClient(primary_replies), FakeLLMClient(backup_replies)
    primary.name, backup.name = "gemini", "ollama"
    router = LLMRouter([primary, backup], threshold, recovery, clock)
    return router, primary, backup, clock


def call(router):
    return router._complete("sys", "prompt", {})


def test_primary_is_skipped_once_its_circuit_opens():
    router, primary, backup, _ = make_router([DOWN, DOWN], ["ok"] * 5)
    for _ in range(4):
        assert call(router).provider == "ollama"  # always answered (by the backup)
    assert len(primary.calls) == 2  # tried twice, then skipped for calls 3 and 4
    assert len(backup.calls) == 4
    assert router.circuit_states() == {"gemini": "open", "ollama": "closed"}


def test_primary_is_probed_again_after_recovery_and_closes_on_success():
    router, primary, backup, clock = make_router([DOWN, DOWN, "gemini-ok"], ["ok"] * 5)
    call(router); call(router)  # trips
    call(router)  # skipped
    assert len(primary.calls) == 2
    clock.now = 61  # recovery time passes
    call(router)  # this call is the probe
    assert len(primary.calls) == 3
    assert router.circuit_states()["gemini"] == "closed"


def test_failed_probe_sends_the_request_to_the_backup_and_reopens():
    router, primary, backup, clock = make_router([DOWN, DOWN, DOWN], ["ok"] * 5)
    call(router); call(router)
    clock.now = 61
    result = call(router)  # probe fails, but the request is still served by the backup
    assert result.text == "ok"
    assert router.circuit_states()["gemini"] == "open"


def test_a_garbage_reply_does_not_trip_the_breaker():
    # The provider ANSWERED (badly). That's an output problem, not an availability problem.
    from app.schemas.agents import ATSResult

    router, primary, _, _ = make_router(["not json"] * 6, [])
    for _ in range(3):
        with pytest.raises(Exception):
            router.generate_structured("s", "p", ATSResult)
    assert router.circuit_states()["gemini"] == "closed"


def test_last_provider_is_tried_even_when_every_circuit_is_open():
    router, primary, backup, _ = make_router([DOWN, DOWN], [DOWN, DOWN, "rescued"], threshold=2)
    for _ in range(2):  # both providers fail twice -> both circuits open
        with pytest.raises(LLMUnavailableError):
            call(router)
    assert router.circuit_states() == {"gemini": "open", "ollama": "open"}
    assert call(router).text == "rescued"  # last resort: tried anyway, and it worked
    assert router.circuit_states()["ollama"] == "closed"
    assert len(primary.calls) == 2  # but gemini stayed skipped


def test_an_unexpected_exception_does_not_wedge_a_half_open_breaker():
    router, primary, backup, clock = make_router([DOWN, DOWN, RuntimeError("bug"), "gemini-ok"], ["ok"] * 5)
    call(router); call(router)  # trips
    clock.now = 61
    with pytest.raises(RuntimeError):
        call(router)  # the probe hits a bug
    assert call(router).text == "gemini-ok"  # another probe was still allowed


def test_one_failure_in_the_middle_does_not_open_the_circuit():
    router, primary, _, _ = make_router([DOWN, "ok", DOWN, "ok"], ["backup"] * 4)
    for _ in range(4):
        call(router)
    assert router.circuit_states()["gemini"] == "closed"


# ======================================================================== the payoff, measured
def run_pipeline(threshold):
    """4 agents, Gemini completely down. Each failed Gemini call burns 30s, each Ollama call 5s."""
    clock = Clock()
    primary = TickingFake([DOWN] * 8, clock, tick=30)
    backup = TickingFake(list(HAPPY), clock, tick=5)
    primary.name, backup.name = "gemini", "ollama"
    router = LLMRouter([primary, backup], failure_threshold=threshold, recovery_seconds=300, clock=clock)
    pipe = ResumePipeline(router, deadline_seconds=600, clock=clock)
    return pipe.run(make_request(), "req-cb"), len(primary.calls)


def test_breaker_saves_wasted_waiting_when_a_provider_is_down():
    with_breaker, gemini_calls_with = run_pipeline(threshold=2)
    without_breaker, gemini_calls_without = run_pipeline(threshold=1000)  # effectively disabled

    assert without_breaker.meta.duration_ms == 140_000  # 4 stages x (30s wasted + 5s)
    assert with_breaker.meta.duration_ms == 80_000  # 2 x 35s, then 2 x 5s (Gemini skipped)
    assert gemini_calls_with == 2 and gemini_calls_without == 4
    assert with_breaker.status == without_breaker.status == "success"
