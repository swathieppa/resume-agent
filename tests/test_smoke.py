"""The smoke-test script gates real deployments, so it is tested too: it must PASS on a healthy
service, FAIL (not crash) on a broken one, and never leak the API key."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.llm.router import LLMRouter
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from scripts.smoke_test import main, run_smoke
from tests.test_api import KEY, make_settings
from tests.test_concurrency import AgentAwareLLM


def healthy_app(**settings_kw):
    settings = make_settings(max_concurrent_requests=10, **settings_kw)
    pipe = ResumePipeline(LLMRouter([AgentAwareLLM(delay=0)]))
    return create_app(settings, pipeline=pipe, configure_logging=False)


def failures(checks):
    return [c.name for c in checks if not c.ok]


def test_a_healthy_service_passes_every_check():
    checks = run_smoke(TestClient(healthy_app()), KEY)
    assert len(checks) == 8 and failures(checks) == []


def test_the_optional_real_generation_check_validates_the_published_schema():
    checks = run_smoke(TestClient(healthy_app()), KEY, generate=True)
    assert len(checks) == 9 and failures(checks) == []
    generation = checks[-1]
    assert "status=success" in generation.detail and "llm_calls=4" in generation.detail


def test_default_run_spends_no_llm_calls():
    llm = AgentAwareLLM(delay=0)
    app = create_app(make_settings(), pipeline=ResumePipeline(LLMRouter([llm])), configure_logging=False)
    run_smoke(TestClient(app), KEY, generate=False)
    assert llm.prompts == []  # every default check is answered before the pipeline runs


def test_a_wrong_api_key_is_reported_as_failures_not_crashes():
    checks = run_smoke(TestClient(healthy_app()), "wrong-key-for-this-deployment")
    bad = failures(checks)
    assert "a malformed request is a clean 422 that does not echo input" in bad  # got 401, not 422
    assert "prompt injection is rejected (400) before any LLM call" in bad
    assert "metrics are exposed to an authenticated caller" in bad
    assert "liveness: /health answers" not in bad  # the unauthenticated checks still pass


def test_an_unreachable_server_fails_every_check_without_raising():
    dead = httpx.Client(base_url="http://127.0.0.1:1", timeout=1)  # nothing listens on port 1
    checks = run_smoke(dead, KEY)
    assert len(checks) == 8 and len(failures(checks)) == 8
    assert all("ConnectError" in c.detail for c in checks)


def test_a_broken_health_endpoint_is_caught_but_the_other_checks_still_run():
    class BrokenHealth:
        def __init__(self, inner):
            self.inner = inner

        def get(self, url, **kw):
            if url == "/health":
                return self.inner.get("/nope")  # a 404 where a 200 is expected
            return self.inner.get(url, **kw)

        def post(self, *a, **kw):
            return self.inner.post(*a, **kw)

    checks = run_smoke(BrokenHealth(TestClient(healthy_app())), KEY)
    assert failures(checks) == ["liveness: /health answers"]  # exactly the broken thing, nothing else
    assert len(checks) == 8  # and everything still ran


# ------------------------------------------------------------------ the command line
def factory_for(app):
    return lambda base_url, timeout: TestClient(app)


def test_cli_exit_code_0_and_readable_report_when_healthy(capsys):
    code = main(["--api-key", KEY], client_factory=factory_for(healthy_app()))
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("PASS") == 8 and "FAIL" not in out
    assert "8/8 checks passed" in out


def test_cli_exit_code_1_and_a_loud_verdict_when_something_fails(capsys):
    code = main(["--api-key", "wrong-key"], client_factory=factory_for(healthy_app()))
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "DEPLOYMENT IS NOT HEALTHY" in out


def test_cli_without_a_key_is_a_usage_error(capsys, monkeypatch):
    monkeypatch.delenv("SMOKE_API_KEY", raising=False)
    assert main([]) == 2
    assert "SMOKE_API_KEY" in capsys.readouterr().err


def test_cli_reads_the_key_from_the_environment(monkeypatch, capsys):
    monkeypatch.setenv("SMOKE_API_KEY", KEY)
    assert main([], client_factory=factory_for(healthy_app())) == 0


@pytest.mark.parametrize("key", [KEY, "a-wrong-key-xyz"])  # a passing run AND a failing run
def test_the_api_key_never_appears_in_the_output(key, capsys):
    main(["--api-key", key], client_factory=lambda b, t: TestClient(healthy_app()))
    captured = capsys.readouterr()
    assert key not in captured.out and key not in captured.err
