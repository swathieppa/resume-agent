"""The simulated LLM drives the load tests, so a bug here would silently invalidate every measurement."""
import time

import pytest

from app.core.errors import LLMUnavailableError
from app.llm.router import LLMRouter
from app.llm.simulated import SimulatedLLM
from app.orchestrator.pipeline import ResumePipeline
from tests.test_orchestrator import make_request


def test_the_full_pipeline_succeeds_end_to_end_on_the_simulated_llm():
    pipe = ResumePipeline(LLMRouter([SimulatedLLM(latency_ms=0)]))
    resp = pipe.run(make_request(), "sim-1")
    assert resp.status == "success" and resp.meta.llm_calls == 4
    assert resp.resume.experience[0].company == "Acme"


def test_latency_is_applied_with_jitter_within_bounds():
    llm = SimulatedLLM(latency_ms=100, jitter=0.5, seed=1)
    elapsed = []
    for _ in range(4):
        t = time.perf_counter()
        llm._complete("You are a senior technical recruiter.", "<candidate_data>\n{}\n</candidate_data>", {})
        elapsed.append(time.perf_counter() - t)
    assert all(0.045 <= e <= 0.2 for e in elapsed), elapsed
    assert len({round(e, 3) for e in elapsed}) > 1  # jitter really varies the delay


def test_failure_rate_is_honoured_and_seeded_runs_are_repeatable():
    def outcomes(seed):
        llm, out = SimulatedLLM(latency_ms=0, fail_rate=0.5, seed=seed), []
        for _ in range(40):
            try:
                llm._complete("You are a senior technical recruiter.", "x", {})
                out.append("ok")
            except LLMUnavailableError:
                out.append("fail")
        return out

    first = outcomes(3)
    assert first == outcomes(3)  # same seed, same sequence
    assert 10 < first.count("fail") < 30  # roughly half
    with pytest.raises(LLMUnavailableError):
        SimulatedLLM(latency_ms=0, fail_rate=1.0)._complete("You are a senior technical recruiter.", "x", {})


def test_an_unrecognised_agent_prompt_fails_loudly():
    with pytest.raises(AssertionError, match="unrecognised"):
        SimulatedLLM(latency_ms=0)._complete("You are a pirate.", "x", {})


def test_the_load_test_server_factory_builds_a_working_app(monkeypatch):
    from fastapi.testclient import TestClient

    from loadtest.server import API_KEY, create

    monkeypatch.setenv("LT_LATENCY_MS", "0")
    monkeypatch.setenv("LT_FAIL_RATE", "0.3")  # also exercises the flaky-primary wiring
    monkeypatch.setenv("LT_CAP", "3")
    client = TestClient(create())
    assert client.get("/ready").json()["providers"] == {"flaky": "closed", "steady": "closed"}
    body = make_request().model_dump(mode="json")
    assert client.post("/v1/resume/generate", json=body, headers={"X-API-Key": API_KEY}).status_code == 200
    assert client.app.state.settings.max_concurrent_requests == 3
