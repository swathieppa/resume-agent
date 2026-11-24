import threading

import pytest
from fastapi.testclient import TestClient

from app.core.rate_limit import TokenBucketLimiter
from app.llm.fake import FakeLLMClient
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from tests.test_api import AUTH, KEY, URL, body, make_settings
from tests.test_orchestrator import HAPPY, Clock


def limiter(capacity=3, per_second=1.0, clock=None):
    clock = clock or Clock()
    return TokenBucketLimiter(capacity, per_second, clock), clock


# ====================================================================== the algorithm
def test_a_burst_up_to_capacity_is_allowed_then_denied():
    lim, _ = limiter(capacity=3)
    decisions = [lim.try_acquire("k") for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.remaining for d in decisions] == [2, 1, 0, 0]
    assert all(d.limit == 3 for d in decisions)


def test_denied_decision_says_how_long_to_wait():
    lim, _ = limiter(capacity=1, per_second=0.5)  # one token every 2 seconds
    lim.try_acquire("k")
    denied = lim.try_acquire("k")
    assert not denied.allowed
    assert denied.retry_after_seconds == pytest.approx(2.0)


def test_tokens_refill_continuously_not_in_lumps():
    lim, clock = limiter(capacity=1, per_second=1.0)
    lim.try_acquire("k")
    clock.now = 0.5
    half = lim.try_acquire("k")
    assert not half.allowed and half.retry_after_seconds == pytest.approx(0.5)  # half a token so far
    clock.now = 1.0
    assert lim.try_acquire("k").allowed


def test_idle_time_never_stores_more_than_capacity():
    lim, clock = limiter(capacity=3, per_second=1.0)
    lim.try_acquire("k")
    clock.now = 10_000  # idle for ages
    results = [lim.try_acquire("k").allowed for _ in range(4)]
    assert results == [True, True, True, False]  # still only a burst of 3


def test_keys_have_independent_buckets():
    lim, _ = limiter(capacity=1)
    assert lim.try_acquire("alice").allowed
    assert not lim.try_acquire("alice").allowed
    assert lim.try_acquire("bob").allowed  # bob is unaffected by alice


def test_a_denied_request_does_not_cost_extra_tokens():
    lim, clock = limiter(capacity=1, per_second=1.0)
    lim.try_acquire("k")
    for _ in range(50):  # hammering while empty must not dig a deeper hole
        lim.try_acquire("k")
    clock.now = 1.0
    assert lim.try_acquire("k").allowed  # exactly one second still restores one token


def test_per_minute_constructor_converts_the_rate():
    clock = Clock()
    lim = TokenBucketLimiter.per_minute(requests_per_minute=60, burst=1, clock=clock)
    lim.try_acquire("k")
    clock.now = 1.0  # 60/min = 1 per second
    assert lim.try_acquire("k").allowed


def test_exactly_capacity_requests_win_when_threads_race():
    lim = TokenBucketLimiter(10, 0.0001, Clock())  # effectively no refill during the test
    results, barrier = [], threading.Barrier(50)

    def worker():
        barrier.wait()
        results.append(lim.try_acquire("k").allowed)

    threads = [threading.Thread(target=worker) for _ in range(50)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(True) == 10


@pytest.mark.parametrize("args", [(0, 1.0), (1, 0), (1, -1)])
def test_invalid_configuration_is_rejected(args):
    with pytest.raises(ValueError):
        TokenBucketLimiter(*args)


# ====================================================================== through the HTTP API
def make_limited_client(burst=3, per_minute=60, extra_keys="", replies=None, **settings_kw):
    """An app whose limiter uses a fake clock, so tests control time."""
    clock = Clock()
    api_keys = KEY + ("," + extra_keys if extra_keys else "")
    settings = make_settings(
        api_keys=api_keys, rate_limit_burst=burst, rate_limit_per_minute=per_minute, **settings_kw
    )
    llm = FakeLLMClient(list(replies if replies is not None else HAPPY * 10))
    lim = TokenBucketLimiter.per_minute(per_minute, burst, clock)
    app = create_app(settings, pipeline=ResumePipeline(llm), configure_logging=False, rate_limiter=lim)
    return TestClient(app), llm, lim, clock


def test_requests_within_the_burst_succeed_and_report_remaining_tokens():
    client, _, _, _ = make_limited_client(burst=3)
    remaining = []
    for _ in range(3):
        r = client.post(URL, json=body(), headers=AUTH)
        assert r.status_code == 200
        assert r.headers["X-RateLimit-Limit"] == "3"
        remaining.append(r.headers["X-RateLimit-Remaining"])
    assert remaining == ["2", "1", "0"]


def test_exceeding_the_burst_is_429_with_retry_after_and_the_standard_error_shape():
    client, llm, _, _ = make_limited_client(burst=2, per_minute=60)  # 1 token per second
    for _ in range(2):
        assert client.post(URL, json=body(), headers=AUTH).status_code == 200
    calls_before = len(llm.calls)

    r = client.post(URL, json=body(), headers=AUTH)
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "1"
    assert r.headers["X-RateLimit-Remaining"] == "0"
    err = r.json()
    assert err["error"]["code"] == "rate_limited"
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert len(llm.calls) == calls_before  # a limited request spends NO LLM calls


def test_retry_after_rounds_up_to_whole_seconds():
    client, _, _, _ = make_limited_client(burst=1, per_minute=10)  # one token every 6 s
    client.post(URL, json=body(), headers=AUTH)
    r = client.post(URL, json=body(), headers=AUTH)
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "6"
    assert "6 second" in r.json()["error"]["message"]


def test_the_caller_can_succeed_again_after_waiting():
    client, _, _, clock = make_limited_client(burst=1, per_minute=60)
    assert client.post(URL, json=body(), headers=AUTH).status_code == 200
    assert client.post(URL, json=body(), headers=AUTH).status_code == 429
    clock.now = 1.0  # the Retry-After time passes
    assert client.post(URL, json=body(), headers=AUTH).status_code == 200


def test_each_api_key_has_its_own_limit():
    client, _, _, _ = make_limited_client(burst=1, extra_keys="second-key-0123456789")
    assert client.post(URL, json=body(), headers=AUTH).status_code == 200
    assert client.post(URL, json=body(), headers=AUTH).status_code == 429  # first key exhausted
    other = {"X-API-Key": "second-key-0123456789"}
    assert client.post(URL, json=body(), headers=other).status_code == 200  # second key unaffected


def test_unauthenticated_requests_never_touch_the_limiter():
    client, _, lim, _ = make_limited_client(burst=1)
    for bad in (None, "wrong-key-aaaaaaaa", "wrong-key-bbbbbbbb"):
        headers = {"X-API-Key": bad} if bad else {}
        assert client.post(URL, json=body(), headers=headers).status_code == 401
    assert lim.tracked_keys() == 0  # junk callers can't create buckets (no memory growth)
    assert client.post(URL, json=body(), headers=AUTH).status_code == 200  # real caller's bucket is still full


def test_a_bad_key_still_gets_401_not_429_when_the_real_key_is_exhausted():
    client, _, _, _ = make_limited_client(burst=1)
    client.post(URL, json=body(), headers=AUTH)
    assert client.post(URL, json=body(), headers={"X-API-Key": "wrong-key-aaaaaaaa"}).status_code == 401


def test_health_and_ready_are_never_rate_limited():
    client, _, _, _ = make_limited_client(burst=1)
    for _ in range(20):
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
    assert "X-RateLimit-Limit" not in client.get("/health").headers


def test_requests_that_fail_validation_still_cost_a_token():
    client, _, _, _ = make_limited_client(burst=2)
    assert client.post(URL, json={"junk": 1}, headers=AUTH).status_code == 422
    assert client.post(URL, json={"junk": 1}, headers=AUTH).status_code == 422
    assert client.post(URL, json=body(), headers=AUTH).status_code == 429  # the cheap failures used the burst


def test_rate_limiting_can_be_switched_off():
    client, _, _, _ = make_limited_client(burst=1, rate_limit_enabled=False)
    codes = [client.post(URL, json=body(), headers=AUTH).status_code for _ in range(3)]
    assert codes == [200, 200, 200]
    assert "X-RateLimit-Limit" not in client.post(URL, json=body(), headers=AUTH).headers


def test_the_limiter_is_built_from_settings_when_none_is_injected():
    app = create_app(
        make_settings(rate_limit_burst=2, rate_limit_per_minute=1),
        pipeline=ResumePipeline(FakeLLMClient(list(HAPPY * 5))),
        configure_logging=False,
    )
    client = TestClient(app)
    codes = [client.post(URL, json=body(), headers=AUTH).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limit_events_are_logged_with_the_key_fingerprint_not_the_key(caplog):
    import logging

    from app.core.security import key_fingerprint

    client, _, _, _ = make_limited_client(burst=1)
    with caplog.at_level(logging.INFO):
        client.post(URL, json=body(), headers=AUTH)
        client.post(URL, json=body(), headers=AUTH)
    (rec,) = [r for r in caplog.records if r.getMessage() == "rate_limited"]
    assert rec.client_id == key_fingerprint(KEY)
    assert KEY not in str(rec.__dict__)
