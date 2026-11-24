"""Tests for code paths the rest of the suite never exercised (found with a coverage report).

Each one checks a real behaviour, not just 'the line ran'.
"""
import json
import logging
import logging.handlers

import ollama
import pytest

from app.agents.ats_optimizer import keyword_present
from app.config import get_settings
from app.core.errors import ResponseAssemblyError
from app.core.logging import get_logger, setup_logging
from app.core.metrics import get_metrics
from app.llm import ollama_client
from app.llm.fake import FakeLLMClient
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from tests.test_api import AUTH, URL, make_client, make_settings
from tests.test_orchestrator import ANALYSIS, ATS, make_request, review, writer


def close_file_handlers():
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            h.close()


# ================================================================== pipeline: restore breaks a size limit
def request_with_huge_url():
    profile = make_request().profile.model_dump()
    profile["projects"][0]["description"] = "Portfolio: https://example.com/" + "a" * 1500
    return make_request(profile=profile)


# The summary mentions the masked URL. After restoring, the summary is ~1,550 chars, over its 1,000 cap.
LONG_URL_REPLIES = [
    ANALYSIS,
    ATS,
    writer(summary="Data analyst with 5+ years of SQL work; portfolio at [URL_1]."),
    review(),
]


def test_restored_values_that_break_a_size_limit_raise_a_clean_assembly_error():
    pipe = ResumePipeline(FakeLLMClient(list(LONG_URL_REPLIES)))
    with pytest.raises(ResponseAssemblyError) as exc:
        pipe.run(request_with_huge_url(), "r")
    assert exc.value.status_code == 500
    assert exc.value.code == "response_assembly_failed"
    assert "example.com" not in exc.value.message  # the message never echoes user data
    assert get_metrics().value("resume_pipeline_runs_total", {"outcome": "error"}) == 1


def test_assembly_error_over_http_is_a_generic_500_with_its_own_code():
    client, _ = make_client(replies=list(LONG_URL_REPLIES), raise_server_exceptions=False)
    r = client.post(URL, json=request_with_huge_url().model_dump(mode="json"), headers=AUTH)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "response_assembly_failed"
    assert "aaaa" not in r.text


# ================================================================== ollama client
@pytest.mark.parametrize("status,expected", [(500, True), (502, True), (503, True),
                                             (504, False), (404, False), (400, False)])
def test_ollama_response_error_retry_rule(status, expected):
    assert ollama_client.is_transient(ollama.ResponseError("x", status_code=status)) is expected


def test_ollama_reuses_one_http_client_per_timeout_value_and_scales_the_timeout():
    client = ollama_client.OllamaClient(host="http://localhost:11434", model="m", timeout_seconds=25)
    normal, again, slow = client._client_for(1.0), client._client_for(1.0), client._client_for(2.0)
    assert normal is again  # cached, not rebuilt on every call
    assert slow is not normal
    assert normal._client.timeout.read == 25.0
    assert slow._client.timeout.read == 50.0  # the Writer's 2x factor


def test_ollama_client_connection_errors_are_translated_to_unavailable(monkeypatch):
    from app.core.errors import LLMUnavailableError

    monkeypatch.setattr(ollama_client.OllamaClient._call.retry, "sleep", lambda s: None)
    client = ollama_client.OllamaClient(host="http://localhost:1", model="m", timeout_seconds=5)
    with pytest.raises(LLMUnavailableError):
        client._complete("s", "p", {})  # nothing listens on port 1: a real connection failure


# ================================================================== logging to a file
def test_file_logging_writes_json_lines_with_rotation_configured(tmp_path):
    try:
        setup_logging("INFO", log_dir=tmp_path / "logs")
        get_logger("t").info("hello_file", extra={"n": 7})
        for h in logging.getLogger().handlers:
            h.flush()
        line = json.loads((tmp_path / "logs" / "app.log").read_text().splitlines()[-1])
        assert line["event"] == "hello_file" and line["n"] == 7

        (file_handler,) = [h for h in logging.getLogger().handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert file_handler.maxBytes == 5_000_000 and file_handler.backupCount == 3  # bounded disk use
    finally:
        close_file_handlers()


def test_startup_configures_file_logging_from_settings(tmp_path):
    try:
        create_app(make_settings(log_dir=str(tmp_path / "applogs")), pipeline=ResumePipeline(FakeLLMClient([])))
        kinds = {type(h) for h in logging.getLogger().handlers}
        assert logging.handlers.RotatingFileHandler in kinds
        assert (tmp_path / "applogs").is_dir()
    finally:
        close_file_handlers()


def test_startup_with_no_log_dir_logs_to_stdout_only():
    create_app(make_settings(log_dir=""), pipeline=ResumePipeline(FakeLLMClient([])))
    handlers = logging.getLogger().handlers
    assert len(handlers) == 1 and not isinstance(handlers[0], logging.FileHandler)


# ================================================================== small guards
def test_get_settings_reads_the_environment_and_is_cached(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini")
    monkeypatch.setenv("API_KEYS", "env-key-one")
    get_settings.cache_clear()
    try:
        first, second = get_settings(), get_settings()
        assert first is second  # one shared instance
        assert first.api_key_list == ["env-key-one"]
    finally:
        get_settings.cache_clear()


def test_fake_llm_fails_loudly_when_it_runs_out_of_scripted_replies():
    fake = FakeLLMClient(["only one"])
    fake._complete("s", "p", {})
    with pytest.raises(AssertionError, match="ran out"):
        fake._complete("s", "p", {})


@pytest.mark.parametrize("empty", ["", "   ", "-", " - _ "])
def test_a_keyword_with_no_real_characters_never_matches(empty):
    assert keyword_present(empty, "anything at all, even - dashes") is False
