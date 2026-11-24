"""Concurrency and isolation: many requests at once through ONE shared app.

The app shares a single pipeline, LLM router, circuit breaker, rate limiter and metrics
registry across all requests, while FastAPI runs each request in its own thread. These tests
prove that everything PER-REQUEST (PII mapping, request ID, response data) stays isolated, and
that everything SHARED stays correct (counters, rate limits, breaker).

The LLM is a prompt-aware fake: it answers from the CONTENT of each prompt. (A scripted,
ordered fake would hand replies to the wrong request once threads interleave.)
"""
import json
import logging
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.core.errors import LLMUnavailableError
from app.core.logging import RequestIdFilter
from app.core.metrics import get_metrics
from app.llm.base import Completion, LLMClient
from app.llm.router import LLMRouter
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from app.schemas.request import ResumeRequest
from tests.test_api import KEY, URL, make_settings

N = 24  # simultaneous requests


# ---------------------------------------------------------------- a prompt-aware fake LLM
class AgentAwareLLM(LLMClient):
    """Replies according to WHICH agent is asking and WHAT candidate data is in the prompt."""

    name = "agentaware"

    def __init__(self, delay: float = 0.03, fixed_delay: bool = False):
        self.delay, self.fixed_delay = delay, fixed_delay
        self.prompts = []  # system + user text, as the provider received it
        self.user_prompts = []  # only the per-request part (our system prompts mention example placeholders)
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_concurrent = 0  # proof that requests REALLY overlapped

    def _complete(self, system, prompt, json_schema, timeout_factor=1.0):
        with self._lock:
            self._in_flight += 1
            self.max_concurrent = max(self.max_concurrent, self._in_flight)
        try:
            time.sleep(self.delay if self.fixed_delay else random.uniform(0, self.delay))  # force interleaving
        finally:
            with self._lock:
                self._in_flight -= 1
        with self._lock:
            self.prompts.append(system + "\n" + prompt)
            self.user_prompts.append(prompt)
        candidate = self._candidate(prompt)

        if "senior technical recruiter" in system:
            reply = {"candidate_level": "Mid-Level", "primary_domain": "Data Analytics", "years_experience": 5}
        elif "Applicant Tracking Systems" in system:
            reply = {"target_role": "Data Analyst", "format_suggestions": [],
                     "keywords": [{"keyword": "SQL", "importance": "high"},
                                  {"keyword": "Tableau", "importance": "medium"},
                                  {"keyword": "Power BI", "importance": "low"}]}
        elif "professional resume writer" in system:
            summary = f"Data analyst with 5+ years of SQL experience, specialising in {candidate['skills'][0]}."
            if candidate["skills"][0] == "Hallucinate":  # a misbehaving model inventing a placeholder
                summary += " Contact: [EMAIL_1]."
            reply = {
                # Every field echoes something unique to THIS request's data:
                "summary": summary,
                "experience": [{"index": 0, "bullets": [candidate["experience"][0]["description"]]}],
                "skills": candidate["skills"],
                "projects": [{"index": 0, "description": candidate["projects"][0]["description"]}],
            }
        elif "meticulous resume editor" in system:
            reply = {"passed": True, "issues": [],
                     "scores": {"grammar": 90, "consistency": 90, "formatting": 90, "professionalism": 90}}
        else:
            raise AssertionError("unrecognised agent prompt")
        return Completion(json.dumps(reply), self.name)

    @staticmethod
    def _candidate(prompt: str) -> dict:
        m = re.search(r"<candidate_data>\n(.*?)\n</candidate_data>", prompt, re.DOTALL)
        return json.loads(m.group(1)) if m else {}


class DownProvider(LLMClient):
    name = "down"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def _complete(self, system, prompt, json_schema, timeout_factor=1.0):
        with self._lock:
            self.calls += 1
        raise LLMUnavailableError("provider down")


# ---------------------------------------------------------------- request factory: unique data per request
def payload(i: int) -> dict:
    return ResumeRequest(
        contact={"full_name": f"Alex Tester{i:03d}", "email": f"alex{i:03d}@contacts.example.com",
                 "phone": "555-123-4567"},
        profile={
            "skills": [f"Skill-{i:03d}", "SQL", "Tableau"],
            "experience": [{"job_title": "Data Analyst", "company": f"Company{i:03d}", "start_date": "Mar 2021",
                            "description": f"Prepared monthly reports for client-{i:03d}."}],
            "projects": [{"name": "Portfolio",
                          "description": f"Live at https://portfolio.example.com/u{i:03d} contact dev{i:03d}@mail.example.com."}],
        },
    ).model_dump(mode="json")


def request_id(i: int) -> str:
    return f"req-{i:08d}"


def build_app(llm, **settings_kw):
    # These tests deliberately stampede the app, so lift the default concurrency cap (the cap itself
    # is tested in tests/test_load_protection.py).
    settings = make_settings(rate_limit_enabled=False, max_concurrent_requests=100, **settings_kw)
    pipeline = ResumePipeline(LLMRouter([llm]) if not isinstance(llm, LLMRouter) else llm)
    return create_app(settings, pipeline=pipeline, configure_logging=False)


def fire(app, jobs, workers=None):
    """Run `jobs` (callables taking a TestClient) simultaneously, released together by a barrier."""
    barrier = threading.Barrier(len(jobs))

    def run(job):
        client = TestClient(app)  # one client (own event loop thread) per worker
        barrier.wait()
        return job(client)

    with ThreadPoolExecutor(max_workers=workers or len(jobs)) as pool:
        return list(pool.map(run, jobs))


def post(i, key=KEY):
    return lambda client: client.post(
        URL, json=payload(i), headers={"X-API-Key": key, "X-Request-ID": request_id(i)}
    )


# ================================================================ isolation of per-request data
def test_every_concurrent_response_contains_only_its_own_data():
    llm = AgentAwareLLM()
    app = build_app(llm)
    responses = fire(app, [post(i) for i in range(N)])
    assert llm.max_concurrent >= 8, llm.max_concurrent  # the requests genuinely overlapped

    for i, r in enumerate(responses):
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["request_id"] == request_id(i) == r.headers["X-Request-ID"]
        assert data["status"] == "success"
        assert data["contact"]["email"] == f"alex{i:03d}@contacts.example.com"
        resume = data["resume"]
        assert f"Skill-{i:03d}" in resume["summary"]
        assert resume["experience"][0]["company"] == f"Company{i:03d}"
        assert resume["experience"][0]["bullets"] == [f"Prepared monthly reports for client-{i:03d}."]

        # PII was masked for the LLM and restored for THIS request only:
        project = resume["projects"][0]["description"]
        assert project == (f"Live at https://portfolio.example.com/u{i:03d} "
                           f"contact dev{i:03d}@mail.example.com.")

    # No response mentions any OTHER request's identifiers.
    for i, r in enumerate(responses):
        others = {f"{j:03d}" for j in range(N) if j != i}
        found = set(re.findall(r"(?:Skill-|Company|client-|alex|dev|/u)(\d{3})", r.text))
        assert found == {f"{i:03d}"}, (i, found & others)


def test_no_raw_pii_reaches_the_llm_under_concurrency():
    llm = AgentAwareLLM()
    app = build_app(llm)
    fire(app, [post(i) for i in range(N)])

    assert len(llm.prompts) == 4 * N  # exactly four agents per request, nothing lost or doubled
    everything = "\n".join(llm.prompts)
    for leak in ("contacts.example.com", "mail.example.com", "portfolio.example.com", "Alex Tester", "555-123-4567"):
        assert leak not in everything, leak


def test_each_request_gets_its_own_placeholders_not_a_shared_counter():
    llm = AgentAwareLLM()
    app = build_app(llm)
    fire(app, [post(i) for i in range(N)])
    # If masking state were shared, later requests would see [EMAIL_2], [URL_3], ... Every request
    # has exactly one email and one URL in free text, so each must start numbering at 1.
    # (Only the user part of each prompt: our system prompts quote "[URL_2]" as an example.)
    placeholders = set(re.findall(r"\[(?:EMAIL|URL)_\d+\]", "\n".join(llm.user_prompts)))
    assert placeholders == {"[EMAIL_1]", "[URL_1]"}


def test_a_hallucinated_placeholder_never_resolves_to_another_requests_data():
    """The scenario a shared PII mapping would turn into a cross-user leak.

    Request A has an email, so ITS masker knows "[EMAIL_1]". Request B has no PII, but the
    (misbehaving) model writes "[EMAIL_1]" into B's output anyway. B's own masker has no such
    mapping, so it must stay unresolved and be flagged: it must NOT become A's email.
    """
    app = build_app(AgentAwareLLM(delay=0))
    client = TestClient(app)
    headers = {"X-API-Key": KEY}

    a = client.post(URL, json=payload(1), headers=headers)
    assert a.status_code == 200

    b_payload = payload(2)
    b_payload["profile"]["skills"] = ["Hallucinate", "Tier 1 Support", "SQL"]  # the stray "1" lets the
    b_payload["profile"]["projects"][0]["description"] = "Dashboards for finance teams."  # number check pass
    b = client.post(URL, json=b_payload, headers=headers)
    assert b.status_code == 200, b.text

    assert "dev001@mail.example.com" not in b.text and "portfolio.example.com/u001" not in b.text
    assert "[EMAIL_1]" in b.json()["resume"]["summary"]  # left as-is, not resolved to anyone's address
    assert b.json()["status"] == "needs_attention"
    assert "[EMAIL_1]" in b.json()["compliance"]["reasons"][0]  # and the safety check flagged it


def test_log_lines_carry_the_correct_request_id_and_no_pii(caplog):
    caplog.handler.addFilter(RequestIdFilter())  # the same filter production handlers use
    app = build_app(AgentAwareLLM())
    with caplog.at_level(logging.INFO):
        fire(app, [post(i) for i in range(N)])

    agents_by_request = {}
    for rec in caplog.records:
        if rec.getMessage() == "agent_completed":
            agents_by_request.setdefault(rec.request_id, []).append(rec.agent)
    assert set(agents_by_request) == {request_id(i) for i in range(N)}  # none lost, none under "-"
    for rid, agents in agents_by_request.items():
        assert sorted(agents) == ["ats_optimizer", "profile_analyzer", "resume_writer", "reviewer"], rid

    completed = [r for r in caplog.records if r.getMessage() == "pipeline_completed"]
    assert sorted(r.request_id for r in completed) == [request_id(i) for i in range(N)]

    logged = " ".join(str(r.__dict__) for r in caplog.records)
    for leak in ("contacts.example.com", "mail.example.com", "portfolio.example.com", "Alex Tester"):
        assert leak not in logged, leak


# ================================================================ shared state stays correct
def test_metrics_count_every_concurrent_request_exactly_once():
    app = build_app(AgentAwareLLM())
    fire(app, [post(i) for i in range(N)])
    m = get_metrics()
    assert m.value("resume_pipeline_runs_total", {"outcome": "success"}) == N
    assert m.value("resume_http_requests_total", {"method": "POST", "route": "/v1/resume/generate", "status": "200"}) == N
    assert m.value("resume_llm_calls_total", {"provider": "agentaware", "outcome": "success"}) == 4 * N
    for agent in ("profile_analyzer", "ats_optimizer", "resume_writer", "reviewer"):
        assert m.value("resume_agent_duration_seconds_count", {"agent": agent, "outcome": "success"}) == N
    assert m.value("resume_pii_masked_total", {"type": "EMAIL"}) == N
    assert m.value("resume_pii_masked_total", {"type": "URL"}) == N
    assert m.value("resume_http_requests_in_progress") == 0  # nothing stuck "in progress"


def test_rate_limit_holds_exactly_under_a_simultaneous_stampede_and_is_per_key():
    other_key = "second-key-0123456789"
    settings = make_settings(api_keys=f"{KEY},{other_key}", rate_limit_enabled=True,
                             rate_limit_burst=3, rate_limit_per_minute=1,  # 3 tokens, effectively no refill
                             max_concurrent_requests=100)
    app = create_app(settings, pipeline=ResumePipeline(LLMRouter([AgentAwareLLM(delay=0.0)])), configure_logging=False)

    jobs = [post(i, KEY) for i in range(12)] + [post(100 + i, other_key) for i in range(3)]
    responses = fire(app, jobs)
    first, second = responses[:12], responses[12:]

    assert sorted(r.status_code for r in first).count(200) == 3  # exactly the burst, never 4
    assert sorted(r.status_code for r in first).count(429) == 9
    assert all(r.status_code == 200 for r in second)  # the other key is untouched by the stampede
    assert all("Retry-After" in r.headers for r in first if r.status_code == 429)


def test_circuit_opens_under_concurrent_failures_and_every_request_still_succeeds():
    down, healthy = DownProvider(), AgentAwareLLM(delay=0.01)
    router = LLMRouter([down, healthy], failure_threshold=2, recovery_seconds=3600)
    app = build_app(router)

    responses = fire(app, [post(i) for i in range(12)])
    assert all(r.status_code == 200 for r in responses)  # the backup covered every request
    for i, r in enumerate(responses):  # ...and nothing got mixed up while the primary was failing
        assert f"Skill-{i:03d}" in r.json()["resume"]["summary"]

    assert router.circuit_states()["down"] == "open"
    calls_after_trip = down.calls
    TestClient(app).post(URL, json=payload(500), headers={"X-API-Key": KEY})
    assert down.calls == calls_after_trip  # open circuit: the dead provider is no longer contacted
    assert get_metrics().value("resume_circuit_opened_total", {"provider": "down"}) == 1


# ================================================================ the "plain def route" design claim
def test_a_slow_request_does_not_block_health_checks():
    llm = AgentAwareLLM(delay=0.4, fixed_delay=True)  # a generate call takes ~1.6 s (4 agents x 0.4 s)
    app = build_app(llm)

    slow = {}
    worker = threading.Thread(target=lambda: slow.update(r=TestClient(app).post(URL, json=payload(1), headers={"X-API-Key": KEY})))
    worker.start()
    time.sleep(0.3)  # the slow request is now in flight

    health_client = TestClient(app)
    latencies = []
    for _ in range(5):
        t = time.perf_counter()
        assert health_client.get("/health").status_code == 200
        latencies.append(time.perf_counter() - t)

    assert worker.is_alive(), "the slow request should still be running"
    assert max(latencies) < 0.35, latencies  # health answered promptly while a generate was in flight
    worker.join()
    assert slow["r"].status_code == 200
