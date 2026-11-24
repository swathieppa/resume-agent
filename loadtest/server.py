"""The REAL app (real middleware, thread pool, breaker, metrics) wired to a simulated LLM.

Launched by the load-test driver as a separate process:

    LT_LATENCY_MS=250 uvicorn loadtest.server:create --factory --port 8100

Everything is controlled by environment variables so one driver can run many scenarios.
"""
import os

from app.config import Settings
from app.llm.router import LLMRouter
from app.llm.simulated import SimulatedLLM
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline

API_KEY = "load-test-key-0123456789"


def create():
    env = os.environ
    latency = float(env.get("LT_LATENCY_MS", "250"))
    fail_rate = float(env.get("LT_FAIL_RATE", "0"))
    deadline = int(env.get("LT_DEADLINE", "180"))

    settings_kwargs = dict(
        gemini_api_key="unused", api_keys=API_KEY, rate_limit_enabled=False, log_level="WARNING",
        request_deadline_seconds=deadline, circuit_failure_threshold=2,
        circuit_recovery_seconds=int(env.get("LT_RECOVERY", "30")),
    )
    # Present only after the concurrency-cap feature exists (lets the same driver measure before/after).
    if "max_concurrent_requests" in Settings.model_fields:
        settings_kwargs["max_concurrent_requests"] = int(env.get("LT_CAP", "8"))
    settings = Settings(_env_file=None, **settings_kwargs)

    if fail_rate > 0:  # a flaky primary with a steady backup, behind the real router and breakers
        clients = [SimulatedLLM("flaky", latency, fail_rate=fail_rate, seed=7), SimulatedLLM("steady", latency)]
    else:
        clients = [SimulatedLLM("simulated", latency)]
    router = LLMRouter(clients, failure_threshold=2, recovery_seconds=settings.circuit_recovery_seconds)
    pipeline = ResumePipeline(router, deadline_seconds=deadline)
    return create_app(settings, pipeline=pipeline, configure_logging=True)
