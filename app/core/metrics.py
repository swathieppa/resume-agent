"""Prometheus metrics.

Rules this module follows:
  * Labels are LOW-CARDINALITY (fixed small sets). Each distinct label combination is a
    new time series, so unbounded values (raw URLs, user text) would exhaust memory.
  * Never user data: no names, emails, keys. PII masking is counted by TYPE only.
  * Code calls the facade methods on `get_metrics()`; tests swap in a fresh instance
    (`set_metrics(Metrics())`) so counters never leak between tests.
"""
from typing import Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client import GCCollector, PlatformCollector, ProcessCollector

# Seconds. Wide on purpose: a full resume request takes tens of seconds to minutes.
_SLOW_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 90, 120, 180, 300)
_FAST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)

_KNOWN_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
_CIRCUIT_STATE_VALUES = {"closed": 0, "half_open": 1, "open": 2}

CONTENT_TYPE = CONTENT_TYPE_LATEST


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry

        # ---- HTTP ----
        self._http_requests = Counter(
            "resume_http_requests_total", "HTTP requests handled.", ["method", "route", "status"], registry=r
        )
        self._http_duration = Histogram(
            "resume_http_request_duration_seconds", "HTTP request latency.", ["route"],
            buckets=_SLOW_BUCKETS, registry=r,
        )
        self._http_in_progress = Gauge(
            "resume_http_requests_in_progress", "Requests currently being handled.", registry=r
        )
        self._api_errors = Counter(
            "resume_api_errors_total", "Error responses by machine-readable error code.", ["code"], registry=r
        )

        # ---- pipeline / agents ----
        self._pipeline_runs = Counter(
            "resume_pipeline_runs_total", "Pipeline runs by outcome (success, needs_attention, error).",
            ["outcome"], registry=r,
        )
        self._pipeline_duration = Histogram(
            "resume_pipeline_duration_seconds", "End-to-end pipeline time.", ["outcome"],
            buckets=_SLOW_BUCKETS, registry=r,
        )
        self._pipeline_failures = Counter(
            "resume_pipeline_failures_total", "Pipeline failures by the stage that failed.", ["stage"], registry=r
        )
        self._agent_duration = Histogram(
            "resume_agent_duration_seconds", "Time spent in each agent.", ["agent", "outcome"],
            buckets=_SLOW_BUCKETS, registry=r,
        )
        self._ats_score = Histogram(
            "resume_ats_score", "Distribution of ATS scores returned.", buckets=tuple(range(10, 101, 10)), registry=r
        )
        self._revisions = Counter(
            "resume_revisions_applied_total", "Requests where the Reviewer triggered a revision.", registry=r
        )
        self._pii_masked = Counter(
            "resume_pii_masked_total", "PII items masked before reaching an LLM (by type; counts only).",
            ["type"], registry=r,
        )

        # ---- LLM providers ----
        self._llm_calls = Counter(
            "resume_llm_calls_total", "LLM provider calls.", ["provider", "outcome"], registry=r
        )
        self._llm_duration = Histogram(
            "resume_llm_call_duration_seconds", "LLM provider call latency.", ["provider", "outcome"],
            buckets=_SLOW_BUCKETS, registry=r,
        )
        self._llm_fallbacks = Counter(
            "resume_llm_fallbacks_total", "Times a request fell back to the next provider.",
            ["from_provider", "to_provider"], registry=r,
        )
        self._llm_circuit_skips = Counter(
            "resume_llm_circuit_skips_total", "Calls that skipped a provider because its circuit was open.",
            ["provider"], registry=r,
        )
        self._llm_invalid_output = Counter(
            "resume_llm_invalid_output_total", "Replies that failed validation (each triggers a retry).",
            ["provider"], registry=r,
        )
        self._circuit_state = Gauge(
            "resume_circuit_state", "Circuit state per provider: 0 closed, 1 half-open, 2 open.",
            ["provider"], registry=r,
        )
        self._circuit_opened = Counter(
            "resume_circuit_opened_total", "Times a provider's circuit tripped open.", ["provider"], registry=r
        )

        # ---- process / runtime (CPU, memory, GC; Linux exposes the most) ----
        ProcessCollector(registry=r)
        PlatformCollector(registry=r)
        GCCollector(registry=r)

    # ------------------------------------------------------------------ HTTP
    def request_started(self) -> None:
        self._http_in_progress.inc()

    def request_finished(self) -> None:
        self._http_in_progress.dec()

    def http_request(self, method: str, route: str, status: int, seconds: float) -> None:
        method = method.upper() if method.upper() in _KNOWN_METHODS else "OTHER"  # bound the label set
        self._http_requests.labels(method, route, str(status)).inc()
        self._http_duration.labels(route).observe(seconds)

    def api_error(self, code: str) -> None:
        self._api_errors.labels(code).inc()

    # ------------------------------------------------------------------ pipeline
    def pipeline_finished(self, outcome: str, seconds: float, failed_stage: Optional[str] = None) -> None:
        self._pipeline_runs.labels(outcome).inc()
        self._pipeline_duration.labels(outcome).observe(seconds)
        if outcome == "error":
            self._pipeline_failures.labels(failed_stage or "none").inc()

    def agent_finished(self, agent: str, outcome: str, seconds: float) -> None:
        self._agent_duration.labels(agent, outcome).observe(seconds)

    def ats_score(self, score: int) -> None:
        self._ats_score.observe(score)

    def revision_applied(self) -> None:
        self._revisions.inc()

    def pii_masked(self, counts: dict) -> None:
        for pii_type, n in counts.items():
            self._pii_masked.labels(pii_type).inc(n)

    # ------------------------------------------------------------------ LLM
    def llm_call(self, provider: str, outcome: str, seconds: float) -> None:
        self._llm_calls.labels(provider, outcome).inc()
        self._llm_duration.labels(provider, outcome).observe(seconds)

    def llm_fallback(self, from_provider: str, to_provider: str) -> None:
        self._llm_fallbacks.labels(from_provider, to_provider).inc()

    def llm_circuit_skip(self, provider: str) -> None:
        self._llm_circuit_skips.labels(provider).inc()

    def llm_invalid_output(self, provider: str) -> None:
        self._llm_invalid_output.labels(provider).inc()

    def circuit_state(self, provider: str, state: str) -> None:
        self._circuit_state.labels(provider).set(_CIRCUIT_STATE_VALUES[state])

    def circuit_opened(self, provider: str) -> None:
        self._circuit_opened.labels(provider).inc()

    # ------------------------------------------------------------------ exposition
    def render(self) -> bytes:
        return generate_latest(self.registry)

    def value(self, name: str, labels: Optional[dict] = None) -> Optional[float]:
        """Read one sample (handy in tests)."""
        return self.registry.get_sample_value(name, labels or {})


_metrics = Metrics()


def get_metrics() -> Metrics:
    return _metrics


def set_metrics(metrics: Metrics) -> None:
    """Swap the active instance. Tests use this to start every test from zero."""
    global _metrics
    _metrics = metrics
