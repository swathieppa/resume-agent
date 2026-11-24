import json

import httpx
import pytest
from google.genai import errors as genai_errors

from app.core.errors import LLMOutputError, LLMUnavailableError
from app.llm import gemini_client, ollama_client
from app.llm.base import describe_problem, extract_json
from app.llm.fake import FakeLLMClient
from app.llm.router import LLMRouter
from app.schemas.agents import ATSResult

GOOD = json.dumps({"ats_score": 78, "missing_keywords": ["SQL"], "target_role": "Data Analyst"})


# ---------- extract_json ----------
def test_extract_plain_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_fenced_json():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_with_surrounding_prose():
    assert extract_json('Sure! Here you go: {"a": 1} Hope that helps.') == {"a": 1}


def test_extract_raises_when_no_json():
    with pytest.raises(ValueError):
        extract_json("I cannot help with that")


# ---------- generate_structured ----------
def test_valid_reply_returns_validated_object():
    fake = FakeLLMClient([GOOD])
    result = fake.generate_structured("sys", "prompt", ATSResult)
    assert isinstance(result.data, ATSResult)
    assert result.data.ats_score == 78
    assert result.llm_calls == 1
    assert result.provider == "fake"


def test_schema_is_included_in_the_system_prompt():
    fake = FakeLLMClient([GOOD])
    fake.generate_structured("You are an ATS expert.", "prompt", ATSResult)
    system, _ = fake.calls[0]
    assert "You are an ATS expert." in system
    assert "ats_score" in system  # the JSON schema was appended


def test_invalid_then_valid_retries_with_feedback():
    bad = json.dumps({"ats_score": 150, "target_role": "X"})  # score out of range
    fake = FakeLLMClient([bad, GOOD])
    result = fake.generate_structured("sys", "original prompt", ATSResult)
    assert result.llm_calls == 2
    retry_prompt = fake.calls[1][1]
    assert "original prompt" in retry_prompt
    assert "ats_score" in retry_prompt  # told the model WHICH field was wrong


def test_not_json_then_valid_also_retries():
    fake = FakeLLMClient(["sorry, no json", GOOD])
    assert fake.generate_structured("s", "p", ATSResult).llm_calls == 2


def test_two_bad_replies_raise_output_error():
    fake = FakeLLMClient(["nope", "still nope"])
    with pytest.raises(LLMOutputError) as exc:
        fake.generate_structured("s", "p", ATSResult)
    assert exc.value.status_code == 502


def test_check_hook_rejection_triggers_retry_with_its_message():
    from app.llm.base import OutputCheckError

    def check(data):
        if data.ats_score > 90:
            raise OutputCheckError("score is implausibly high")

    high = json.dumps({"ats_score": 99, "target_role": "X"})
    fake = FakeLLMClient([high, GOOD])
    result = fake.generate_structured("s", "p", ATSResult, check=check)
    assert result.data.ats_score == 78 and result.llm_calls == 2
    assert "output rejected - score is implausibly high" in fake.calls[1][1]


def test_check_hook_failing_twice_raises_output_error():
    from app.llm.base import OutputCheckError

    def always_reject(data):
        raise OutputCheckError("no")

    with pytest.raises(LLMOutputError):
        FakeLLMClient([GOOD, GOOD]).generate_structured("s", "p", ATSResult, check=always_reject)


def test_timeout_factor_is_passed_to_the_provider():
    fake = FakeLLMClient([GOOD])
    fake.generate_structured("s", "p", ATSResult, timeout_factor=3.0)
    assert fake.timeout_factors == [3.0]


def test_describe_problem_contains_no_input_values():
    try:
        ATSResult(ats_score=150, target_role="SECRET-VALUE")
    except Exception as e:  # noqa: BLE001
        text = describe_problem(e)
    assert "ats_score" in text
    assert "SECRET-VALUE" not in text


# ---------- router ----------
def test_router_uses_primary_when_healthy():
    primary, backup = FakeLLMClient([GOOD]), FakeLLMClient([])
    result = LLMRouter([primary, backup]).generate_structured("s", "p", ATSResult)
    assert result.provider == "fake"
    assert backup.calls == []


def test_router_falls_back_when_primary_unavailable():
    primary = FakeLLMClient([LLMUnavailableError("down")])
    backup = FakeLLMClient([GOOD])
    result = LLMRouter([primary, backup]).generate_structured("s", "p", ATSResult)
    assert result.data.ats_score == 78
    assert len(backup.calls) == 1


def test_router_raises_503_when_everyone_is_down():
    router = LLMRouter(
        [FakeLLMClient([LLMUnavailableError("a")]), FakeLLMClient([LLMUnavailableError("b")])]
    )
    with pytest.raises(LLMUnavailableError) as exc:
        router.generate_structured("s", "p", ATSResult)
    assert exc.value.status_code == 503


def test_router_needs_at_least_one_client():
    with pytest.raises(ValueError):
        LLMRouter([])


# ---------- transient-error classification ----------
@pytest.mark.parametrize("code,expected", [
    (429, True), (500, True), (502, True), (503, True),   # fast failures: worth one retry
    (504, False), (408, False),                            # a timeout in disguise: the budget is already spent
    (400, False), (401, False), (403, False), (404, False),
])
def test_gemini_transient_classification(code, expected):
    err = genai_errors.APIError(code, {"error": {"message": "x"}})
    assert gemini_client.is_transient(err) is expected


def test_timeouts_are_never_retried_but_connection_failures_are():
    for provider in (gemini_client, ollama_client):
        assert not provider.is_transient(httpx.ReadTimeout("slow"))
        assert not provider.is_transient(httpx.ConnectTimeout("slow"))  # a TransportError subclass: must still be excluded
        assert provider.is_transient(httpx.ConnectError("refused"))


def test_unrelated_errors_are_not_transient():
    assert not gemini_client.is_transient(ValueError("bug"))
    assert not ollama_client.is_transient(ValueError("bug"))


# ---------- how many times each provider is ACTUALLY called (the real retry behaviour) ----------
class _ScriptedGenAI:
    """Stands in for google-genai's client: each call pops the next outcome."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return type("R", (), {"text": outcome})()


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setattr(gemini_client.GeminiClient._call.retry, "sleep", lambda s: None)  # don't really wait
    client = gemini_client.GeminiClient(api_key="fake", model="m", timeout_seconds=25)

    def use(outcomes):
        client._client = _ScriptedGenAI(outcomes)
        return client

    return use


def gerr(code):
    return genai_errors.APIError(code, {"error": {"message": "x"}})


@pytest.mark.parametrize("failure", [gerr(504), gerr(408), httpx.ReadTimeout("slow"), gerr(404), gerr(401), gerr(400)])
def test_gemini_does_not_retry_timeouts_or_unfixable_errors(gemini, failure):
    client = gemini([failure, "should-never-be-reached"])
    with pytest.raises(LLMUnavailableError):
        client._complete("s", "p", {})
    assert client._client.calls == 1  # ONE attempt: the fallback provider takes over immediately


@pytest.mark.parametrize("failure", [gerr(429), gerr(500), gerr(503), httpx.ConnectError("refused")])
def test_gemini_retries_fast_failures_once_and_can_recover(gemini, failure):
    client = gemini([failure, '{"ok": true}'])
    assert client._complete("s", "p", {}).text == '{"ok": true}'
    assert client._client.calls == 2


def test_gemini_gives_up_after_two_attempts(gemini):
    client = gemini([gerr(503), gerr(503), "never"])
    with pytest.raises(LLMUnavailableError):
        client._complete("s", "p", {})
    assert client._client.calls == 2


def test_worst_case_wait_for_a_dead_gemini_is_one_timeout_not_two(gemini):
    # The measured problem: a Gemini timeout (HTTP 504) used to be retried, costing 2 x 25 s.
    client = gemini([gerr(504), gerr(504)])
    with pytest.raises(LLMUnavailableError):
        client._complete("s", "p", {})
    assert client._client.calls * 25 == 25  # attempts x timeout = worst-case seconds burned


class _ScriptedOllama:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def chat(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        msg = type("M", (), {"content": outcome})()
        return type("R", (), {"message": msg})()


@pytest.fixture
def ollama(monkeypatch):
    monkeypatch.setattr(ollama_client.OllamaClient._call.retry, "sleep", lambda s: None)
    client = ollama_client.OllamaClient(host="http://x", model="m", timeout_seconds=25)

    def use(outcomes):
        fake = _ScriptedOllama(outcomes)
        monkeypatch.setattr(client, "_client_for", lambda factor: fake)
        return client, fake

    return use


def test_ollama_does_not_retry_a_timeout(ollama):
    client, fake = ollama([httpx.ReadTimeout("slow"), "never"])
    with pytest.raises(LLMUnavailableError):
        client._complete("s", "p", {})
    assert fake.calls == 1


def test_ollama_retries_a_refused_connection_once(ollama):
    client, fake = ollama([httpx.ConnectError("refused"), '{"ok": true}'])
    assert client._complete("s", "p", {}).text == '{"ok": true}'
    assert fake.calls == 2


# ---------- live (skipped unless: pytest -m live) ----------
@pytest.mark.live
def test_live_real_providers_return_valid_structured_output():
    from app.config import get_settings
    from app.llm.router import build_llm_client

    client = build_llm_client(get_settings())
    result = client.generate_structured(
        "You are an ATS expert.",
        "Candidate skills: Python, Excel. Target role: Data Analyst. Score the keyword match.",
        ATSResult,
    )
    assert 0 <= result.data.ats_score <= 100
    print("provider used:", result.provider)
