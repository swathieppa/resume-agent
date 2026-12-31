# Enterprise AI Resume Generator

A production-style, multi-agent API that turns a candidate's profile into an **ATS-optimized resume**, with
authentication, PII protection, structured output, monitoring and a container image. It was built as a
capstone project to show *"a scalable, secure, production-style AI workflow, not just a chatbot."*

```
Client ─▶ FastAPI ─▶ Authentication ─▶ Rate limit ─▶ Concurrency slot ─▶ Orchestrator ─▶ JSON response
                                                                            │
                                  injection scan ─▶ PII masking ─▶ ┌───────┴────────┐
                                                                   │ 1 Profile Analyzer │
                                                                   │ 2 ATS Optimizer    │
                                                                   │ 3 Resume Writer    │
                                                                   │ 4 Reviewer (+1 revision) │
                                                                   └───────┬────────┘
                                  PII restore ◀─ output safety check ◀─────┘
                                  Logs + Prometheus metrics on every layer
```

**New here?** Read the [architecture in one page](docs/ARCHITECTURE.md) (diagram, where code overrides the LLM, failure handling).

**Contents:** [Quick start](#quick-start) · [Using the API](#using-the-api) · [How it works](#how-it-works) ·
[Configuration](#configuration-reference) · [Security model](#security-model) · [Operations runbook](#operations-runbook) ·
[Development](#development) · [Known limitations](#known-limitations) · [Assignment map](#assignment-requirements-map)

---

## Quick start

### Run it with Docker (recommended)

```bash
cp .env.example .env            # then edit: set GEMINI_API_KEY and API_KEYS
# generate a client key:  python3 -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose up --build
```

The API listens on `http://127.0.0.1:8000` (localhost only). The compose file starts one hardened container
(read-only filesystem, non-root, no Linux capabilities, memory/CPU limits). By default it uses **the Ollama
running on your own machine** as the fallback LLM (`qwen2.5:14b`); no model is downloaded by Docker. No Ollama?
See [docker-compose.yml](docker-compose.yml) for the optional `local-llm` profile.

Check that it works (uses no LLM calls; add `--generate` to also create one real resume, which takes minutes):

```bash
SMOKE_API_KEY=<one of your API_KEYS> python -m scripts.smoke_test --base-url http://127.0.0.1:8000
```

### Run it locally (for development)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # set GEMINI_API_KEY and API_KEYS
uvicorn app.main:create_app --factory --port 8000
```

`create_app` is a *factory*: nothing runs at import time, which keeps the app testable. Interactive API docs are at
`http://127.0.0.1:8000/docs` when `ENABLE_DOCS=true` (the default outside Docker).

---

## Using the API

Every request to `/v1/resume/generate` needs an API key in the `X-API-Key` header.

```bash
curl -s -X POST http://127.0.0.1:8000/v1/resume/generate \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d @request.json
```

**Request.** `contact` (name, email, optional phone, location, links) is returned in the response but is **never
sent to an LLM**. `profile` holds the career data. `job_description` and `target_role` are optional free text for
*any* kind of job. Unknown fields are rejected. Field limits are in the [OpenAPI spec](tests/snapshots/openapi.json).

<!-- example: request -->
```json
{
  "contact": {
    "full_name": "Maria Gonzalez-Pérez",
    "email": "maria.gp@example.com",
    "phone": "(312) 555-0147",
    "location": "Chicago, IL"
  },
  "profile": {
    "skills": ["Patient Assessment", "Medication Administration", "Epic EHR", "Wound Care", "IV Therapy"],
    "experience": [
      {
        "job_title": "Registered Nurse",
        "company": "St. Mary's Hospital",
        "start_date": "Aug 2018",
        "description": "Provided direct care at a 1:4 nurse-to-patient ratio on a 32-bed medical-surgical unit. Administered medications and documented care in Epic. Precepted 6 new graduate nurses."
      }
    ],
    "education": [
      {"degree": "BSN", "institution": "University of Illinois Chicago", "graduation_year": 2018}
    ],
    "certifications": ["RN License (IL)", "BLS", "ACLS"]
  },
  "job_description": "Registered Nurse, Med-Surg. Requires BLS and ACLS, electronic health records, telemetry."
}
```

**Response** (`200`). One block per agent, plus the contact details, safety results and run metadata.
Values such as `duration_ms` are illustrative.

<!-- example: response -->
```json
{
  "request_id": "3f2a9c1e-7b64-4d10-9a55-2e8c0d7f41ab",
  "status": "success",
  "analysis": {
    "candidate_level": "Mid-Level",
    "primary_domain": "Nursing",
    "years_experience": 8.0,
    "strengths": []
  },
  "ats": {
    "ats_score": 79,
    "missing_keywords": ["Telemetry", "Care Planning"],
    "matched_keywords": ["Patient Care", "Electronic Health Records", "BLS", "ACLS"],
    "format_suggestions": ["List licenses and certifications in their own section"],
    "target_role": "Registered Nurse"
  },
  "contact": {
    "full_name": "Maria Gonzalez-Pérez",
    "email": "maria.gp@example.com",
    "phone": "(312) 555-0147",
    "location": "Chicago, IL",
    "links": []
  },
  "resume": {
    "summary": "Registered nurse with 8+ years of experience in medical-surgical care, medication administration and mentoring new nurses.",
    "experience": [
      {
        "job_title": "Registered Nurse",
        "company": "St. Mary's Hospital",
        "start_date": "Aug 2018",
        "end_date": "Present",
        "bullets": [
          "Provided direct care at a 1:4 nurse-to-patient ratio on a 32-bed medical-surgical unit.",
          "Administered medications and documented care in Epic.",
          "Precepted 6 new graduate nurses."
        ]
      }
    ],
    "skills": ["Patient Assessment", "Medication Administration", "Epic EHR", "Wound Care", "IV Therapy"],
    "projects": [],
    "education": ["BSN, University of Illinois Chicago (2018)"],
    "certifications": ["RN License (IL)", "BLS", "ACLS"]
  },
  "review": {
    "passed": true,
    "scores": {"grammar": 92, "consistency": 92, "formatting": 92, "professionalism": 92},
    "issues": []
  },
  "compliance": {"compliant": true, "reasons": [], "blocking": false},
  "warnings": [],
  "meta": {"duration_ms": 97412, "llm_calls": 4, "pii_masked": false, "revision_applied": false}
}
```

**`status`** is `success` when the Reviewer passed and the output safety check is clean, otherwise
`needs_attention`: the resume is still returned, and `warnings`, `review.issues` and `compliance.reasons` say why
(for example a role with no description, or a revision that did not fully fix the Reviewer's findings).

**The ATS score is explainable, not a guess.** The LLM only chooses the keywords that matter for the target role
(with aliases). Code then checks which of them literally appear in the profile and computes a *weighted keyword
coverage* (high = 3, medium = 2, low = 1). It estimates keyword coverage; it does not predict any particular
employer's ATS.

### Errors

Every error uses one shape: `{"request_id": "...", "error": {"code": "...", "message": "..."}, "failed_stage": null}`.
`failed_stage` names the agent that failed, when there is one. Quote the `request_id` (also in the `X-Request-ID`
response header) when reporting a problem.

<!-- error-codes -->
| `error.code` | HTTP | Meaning | What the client should do |
|---|---|---|---|
| `invalid_request` | 422 | Body is malformed or violates a limit (the message lists field names, never your values) | Fix the request |
| `unauthorized` | 401 | Missing or wrong `X-API-Key` (identical response either way) | Send a valid key |
| `prompt_injection_detected` | 400 | Input contains instruction-like content aimed at the AI | Remove it; see [limitations](#known-limitations) about false positives |
| `request_too_large` | 413 | Body or profile exceeds `MAX_BODY_BYTES` / `MAX_PROFILE_CHARS` | Send less text |
| `rate_limited` | 429 | This key exceeded its rate limit | Wait for the `Retry-After` header |
| `server_busy` | 503 | The server is at capacity (`MAX_CONCURRENT_REQUESTS`) | Retry after the `Retry-After` header |
| `service_not_ready` | 503 | The service is still starting | Retry shortly |
| `llm_unavailable` | 503 | Every LLM provider is failing or timing out | Retry later; operators see [troubleshooting](#troubleshooting) |
| `llm_invalid_output` | 502 | The model never returned valid structured output (after one corrective retry) | Retry; report if persistent |
| `output_rejected` | 502 | The generated text failed the final safety check and was withheld | Retry; report if persistent |
| `request_timeout` | 504 | The request exhausted its time budget | Retry; operators see [troubleshooting](#troubleshooting) |
| `response_assembly_failed` | 500 | The final response could not be built (e.g. a very long URL in free text pushed a field over its limit) | Shorten long links |
| `internal_error` | 500 | An unexpected bug. Details are logged, never returned | Report with the `request_id` |
| `not_found` / `method_not_allowed` | 404 / 405 | Unknown path or wrong HTTP method | Check the URL |

### Other endpoints

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | none | **Liveness**: the process is up. Always instant, even under load |
| `GET /ready` | none | **Readiness**: can serve; also shows each LLM provider's circuit state (`closed` = healthy, `open` = skipped) |
| `GET /metrics` | API key | Prometheus metrics. Accepts `X-API-Key` or `Authorization: Bearer <key>` |

**Limits per key** (all configurable): a burst of `RATE_LIMIT_BURST` requests, refilling at `RATE_LIMIT_PER_MINUTE`;
responses carry `X-RateLimit-Limit` and `X-RateLimit-Remaining`. Separately, at most `MAX_CONCURRENT_REQUESTS`
resumes run at once on one instance; extra requests get an instant `503` instead of waiting in a queue.

---

## How it works

| Stage | Done by | What it does |
|---|---|---|
| Security guard | code | Rejects prompt-injection attempts (with Unicode/leetspeak/split-field evasion handling) **before any LLM call** |
| PII masking | code | Replaces emails, phones, links, SSNs, card numbers and labeled birth dates with placeholders like `[EMAIL_1]`; the contact block never enters the pipeline |
| 1. **Profile Analyzer** | LLM + schema | Level, domain, years of experience. A validator rejects contradictions (e.g. "Entry-Level, 5.5 years") and the model is asked to correct itself |
| 2. **ATS Optimizer** | LLM + code | LLM chooses keywords (with aliases); **code** matches and scores them |
| 3. **Resume Writer** | LLM + code | LLM writes summary, bullets, skills and project text, keyed by index. **Code** attaches titles, companies, dates, education and certifications from your data, rejects any number that is not in your data, and drops skills you did not list |
| 4. **Reviewer** | LLM + code | LLM checks grammar, consistency and tone; code runs mechanical lint rules and makes the pass/fail decision. A failed review triggers **one** revision |
| Restore + safety check | code | Real values go back in (never SSNs, cards or birth dates); leftover placeholders or instruction-like output are flagged or withheld |

The design principle is **"the LLM advises, code decides."** Anything that must be exact (scores, facts, pass/fail,
limits) is computed in plain code. The orchestrator ([app/orchestrator/pipeline.py](app/orchestrator/pipeline.py)) is
ordinary Python on purpose: predictable, testable, free. If the revision step fails, the first draft is returned
with a warning rather than an error. If the time budget runs short, the revision is skipped.

LLM providers: **Gemini** first, **Ollama** as a fallback, each behind a **circuit breaker** (a provider that keeps
failing is skipped for a while, then probed once) with timeouts, and retries only for fast failures.

---

## Configuration reference

All settings are environment variables (or entries in `.env`). Generated from
[app/config.py](app/config.py); the test suite fails if this table and the code disagree. Secrets are never logged.

<!-- config-table -->
| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *required* | Gemini API key (free tier works). Required. |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Primary LLM model name. Providers retire models, so keep it configurable. |
| `OLLAMA_MODEL` | `qwen2.5:14b` | Fallback model served by Ollama. |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama listens. |
| `API_KEYS` | *required* | Comma-separated API keys clients may send in X-API-Key. Required. Rotate by adding the new key, then removing the old one. |
| `LOG_LEVEL` | `INFO` | Log verbosity. Case-insensitive. |
| `LLM_TIMEOUT_SECONDS` | `25` | Per-call LLM timeout in seconds (the Writer gets 2x). A timed-out call is not retried; the fallback provider takes over. |
| `MAX_PROFILE_CHARS` | `20000` | Maximum size of a request's JSON in characters. Larger requests get 413. |
| `MAX_BODY_BYTES` | `262144` | Hard cap on the HTTP body in bytes, enforced before the body is read into memory. |
| `MAX_CONCURRENT_REQUESTS` | `4` | Resume pipelines allowed to run at once. Beyond this the API answers 503 server_busy immediately (no queueing). Keep it below ~40 (the worker-thread pool) and within what your LLM can serve. |
| `METRICS_REQUIRE_AUTH` | `true` | Require an API key to read /metrics (X-API-Key or Authorization: Bearer). |
| `RATE_LIMIT_ENABLED` | `true` | Per-API-key rate limiting (token bucket). |
| `RATE_LIMIT_PER_MINUTE` | `10` | Sustained requests per minute per API key. |
| `RATE_LIMIT_BURST` | `5` | Requests a key may send at once before being limited. |
| `CIRCUIT_FAILURE_THRESHOLD` | `2` | Consecutive failures that trip an LLM provider's circuit breaker. |
| `CIRCUIT_RECOVERY_SECONDS` | `60` | Seconds a tripped circuit stays open before one probe call is allowed. |
| `REQUEST_DEADLINE_SECONDS` | `180` | Total time budget for one resume request. Checked between stages, so the worst case is the budget plus one in-flight LLM call. |
| `LOG_DIR` | *(empty)* | Empty = log to stdout only (right for containers). Otherwise a folder, relative to the project root, for a rotating app.log. |
| `ENABLE_DOCS` | `true` | Serve the interactive API docs at /docs and /openapi.json. The Docker setup turns this off by default. |

**Docker-only variables** (read by [docker-compose.yml](docker-compose.yml), deliberately *not* the same names as
above, because a developer's `.env` says `OLLAMA_HOST=localhost`, `LOG_DIR=logs` and `ENABLE_DOCS=true`, all of
which are wrong inside a container): `DOCKER_OLLAMA_HOST`, `DOCKER_ENABLE_DOCS`, `API_PORT`.

---

## Security model

| Threat | Control | Where |
|---|---|---|
| Unauthenticated use | `X-API-Key`; timing-safe comparison against every configured key; wrong and missing keys look identical; logs show a key *fingerprint*, never the key | [security.py](app/core/security.py), [dependencies.py](app/api/dependencies.py) |
| Abuse / cost | Per-key token-bucket rate limit; concurrency cap; request-size limits enforced before the body is read | [rate_limit.py](app/core/rate_limit.py), [middleware.py](app/api/middleware.py) |
| Prompt injection | Pattern scan (with Unicode, leetspeak and split-field handling); untrusted data fenced in tags the model is told never to obey; strict output schemas; output safety scan | [security.py](app/core/security.py), [agents/base.py](app/agents/base.py) |
| Personal data leaving the system | Contact block never sent; emails/phones/links/SSNs/cards/birth dates masked before any LLM call and restored after (SSNs, cards and birth dates are *never* restored); logs hold counts, never values | [pii.py](app/core/pii.py) |
| Fabricated resume content | Facts copied from your data by code; numbers must exist in the input; unlisted skills dropped; Reviewer flags unsupported claims | [resume_writer.py](app/agents/resume_writer.py) |
| Information leaks in errors | One error shape; validation errors list field names only; unexpected errors return a generic message | [errors.py](app/api/errors.py) |
| Compromised container | Non-root, read-only filesystem, all capabilities dropped, no privilege escalation, code not writable | [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) |

**Data handling.** The service is **stateless**: nothing is written to a database or disk. Candidate data is held in
memory for the duration of a request. The LLM providers do receive the *masked* career text, so **review your
provider's data-use terms** (free tiers commonly allow submitted data to be used to improve products). For sensitive
workloads use a paid tier with suitable terms or a local model.

**Not covered here:** TLS (terminate it at a reverse proxy or load balancer), secrets management beyond environment
variables, and network policy.

---

## Operations runbook

### What to watch (Prometheus, `GET /metrics`)

| Question | Metric |
|---|---|
| Traffic and errors | `resume_http_requests_total{method,route,status}`, `resume_api_errors_total{code}` |
| End-to-end latency | `resume_pipeline_duration_seconds`, `resume_http_request_duration_seconds`, `resume_agent_duration_seconds{agent,outcome}` |
| Are the LLMs healthy? | `resume_llm_calls_total{provider,outcome}`, `resume_llm_call_duration_seconds`, `resume_llm_fallbacks_total`, `resume_llm_circuit_skips_total`, `resume_llm_invalid_output_total` |
| Circuit breakers | `resume_circuit_state{provider}` (0 closed, 1 half-open, 2 open), `resume_circuit_opened_total` |
| Output quality | `resume_pipeline_runs_total{outcome}` (`success` / `needs_attention` / `error`), `resume_pipeline_failures_total{stage}`, `resume_ats_score`, `resume_revisions_applied_total` |
| Load | `resume_http_requests_in_progress` |
| PII handling | `resume_pii_masked_total{type}` (counts only) |

Suggested alerts. These expressions are **starting points that have not been run against a live Prometheus**; tune the
thresholds to your traffic:

| Alert | Expression (sketch) | Why |
|---|---|---|
| Error rate high | `sum(rate(resume_api_errors_total{code=~"llm_.*\|output_rejected\|internal_error\|request_timeout"}[5m])) / sum(rate(resume_http_requests_total{route="/v1/resume/generate"}[5m])) > 0.05` | Users are getting failures |
| Provider circuit open | `max by (provider) (resume_circuit_state) == 2` for 10 m | A provider is down; degraded (fallback) service |
| No LLM working | `sum(rate(resume_llm_calls_total{outcome="success"}[5m])) == 0 and sum(rate(resume_llm_calls_total{outcome="unavailable"}[5m])) > 0` | Every provider is failing (page someone) |
| Slow requests | `histogram_quantile(0.95, sum by (le) (rate(resume_pipeline_duration_seconds_bucket{outcome="success"}[15m]))) > 150` | Approaching the 180 s budget |
| At capacity | `sum(rate(resume_api_errors_total{code="server_busy"}[5m])) > 0.1` for 10 m | Scale out or raise `MAX_CONCURRENT_REQUESTS` |
| Quality drop | `sum(rate(resume_pipeline_runs_total{outcome="needs_attention"}[1h])) / sum(rate(resume_pipeline_runs_total[1h])) > 0.3` | Reviewer/safety checks failing often |
| Possible attack | `sum(rate(resume_api_errors_total{code=~"unauthorized\|prompt_injection_detected"}[5m])) > 1` | Key guessing or injection attempts |

### Logs

One JSON object per line on stdout. Every line has `timestamp`, `level`, `logger`, `event` and `request_id`.
To trace one request: `docker compose logs api | grep <request_id>`. (uvicorn's own few startup lines are plain
text.) Logs never contain candidate data, prompts, model replies or keys; PII appears only as counts.

### Capacity and sizing

Measured end to end through the **real** LLMs, a resume took roughly **100-170 s** while Gemini was timing out and
Ollama was covering (a run with Gemini fully healthy has not been timed end to end). With the default
`MAX_CONCURRENT_REQUESTS=4`, one instance therefore serves on the order of **2 requests per minute**. The default
rate limit (10/min per key) is well above that, so under sustained load you will mostly see `503 server_busy`:
honest back-pressure, but a sizing decision to make. Scale by running more containers (the circuit breaker, rate
limiter and metrics are *per process*, so each container keeps its own). With a simulated instant LLM, one instance
sustained about 27 requests/s, so the application itself is not the bottleneck; the LLMs are.

### Routine operations

- **Rotate an API key:** add the new key to `API_KEYS` (comma-separated), redeploy, move clients over, then remove the old key.
- **Change the Gemini model** (providers retire models; a retired one returns 404 and trips the circuit): set `GEMINI_MODEL`.
- **Deploy without dropping requests:** the container drains in-flight requests on `SIGTERM` for up to 190 s
  (`docker compose stop` waits up to 200 s). Verified: a request in flight during `stop` completed with `200`.
- **Backups:** none needed; the service is stateless.

### Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| Container exits at start with a validation error | A required variable is missing or out of range | The error names the setting; compare with the [reference](#configuration-reference) |
| `/ready` shows `gemini: open` | Gemini is failing/timing out; Ollama is serving | Check `resume_llm_calls_total{provider="gemini"}` and the logs; expect slower, lower-quality output; verify `GEMINI_MODEL` and the key |
| Requests take ~2 minutes | Gemini timeouts (25 s each) before the Ollama fallback | Same as above; the breaker skips a failing provider after 2 failures |
| `503 llm_unavailable` | Both providers failing | Is Ollama running and `OLLAMA_MODEL` pulled? Is the Gemini key valid? Check `/ready` |
| `503 server_busy` | At `MAX_CONCURRENT_REQUESTS` | Scale out, or raise it (keep below ~40) if the LLMs can take more |
| `502 llm_invalid_output` | The model keeps returning unusable JSON | Check `resume_llm_invalid_output_total`; try another model |
| `504 request_timeout` | The LLMs were too slow for the budget | Check provider latency; consider a larger `REQUEST_DEADLINE_SECONDS` |
| `status: needs_attention` | Reviewer issues, a role without a description, or a leftover placeholder | Read `warnings`, `review.issues` and `compliance.reasons` |
| `400 prompt_injection_detected` on a legitimate resume | The pattern scan matched ordinary text | Report the `request_id` and the phrase; the patterns are intentionally narrow, but false positives are possible |
| Docs page (`/docs`) returns 404 in Docker | Docs are off by default in the container | Set `DOCKER_ENABLE_DOCS=true` |

---

## Development

```bash
make install      # create .venv and install requirements-dev.txt
make lint         # static checks
make test         # the full test suite
make cov          # tests with coverage (fails below the CI threshold)
make snapshots    # regenerate the API-contract snapshots after an INTENDED API change
make docker-smoke # build the image, run the container, smoke-test it
make ci           # lint + coverage: what CI runs first
```

| Layer | Where | What it proves |
|---|---|---|
| Unit and component tests | `tests/test_*.py` | Each module, with a scripted fake LLM (no network, no quota) |
| Adversarial tests | [tests/test_adversarial.py](tests/test_adversarial.py) | Injection evasion, hostile input, PII corpus; **known limits are documented as strict-xfail tests** |
| Concurrency tests | [tests/test_concurrency.py](tests/test_concurrency.py) | 24 simultaneous requests share one app without mixing data |
| Scenario tests | [tests/test_scenarios.py](tests/test_scenarios.py) | Nurse, retail manager, new graduate, career changer, Spanish and Chinese candidates |
| Contract tests | [tests/test_contract.py](tests/test_contract.py), [tests/snapshots/](tests/snapshots/) | API changes must be deliberate: the OpenAPI spec and response shapes are snapshotted |
| Deployment tests | [tests/test_deployment_config.py](tests/test_deployment_config.py) | What the container would actually receive; Dockerfile properties |
| Docs tests | [tests/test_docs.py](tests/test_docs.py) | This README matches the code |
| Load test | [loadtest/run.py](loadtest/run.py) | Real server, simulated LLM: `python -m loadtest.run all` |
| Smoke test | [scripts/smoke_test.py](scripts/smoke_test.py) | Post-deployment check against a live URL |
| Live tests | `pytest -m live` | Talks to the real LLMs; skipped by default |

Changing the API on purpose: run `make snapshots`, then review the snapshot diff in code review like any other
change; removing or renaming a field breaks existing clients.

### Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) (GitHub Actions) runs on every pull request, every push to
`main`, and weekly (new vulnerabilities appear even when no code changes). Each step is a `make` target, so CI and a
developer's machine run the same commands. It has no secrets and read-only permissions.

| Job | Runs | Gate |
|---|---|---|
| `test` | `make ci`: ruff, then the whole suite with coverage | any lint error, test failure, API-contract change or docs drift; coverage below 98% |
| `audit` | `make audit`: scan the pinned runtime dependencies for known vulnerabilities | any known vulnerability |
| `docker` | `make docker-smoke`: build the image, run it with the production hardening flags and dummy secrets, smoke-test it | runs only if `test` passed |

The workflow is checked by [tests/test_ci_workflow.py](tests/test_ci_workflow.py), and its first run on GitHub Actions
passed all three jobs (the image was built on an x86_64 runner). Branch protection on `main` requires the three CI
jobs to pass and one approving review before a merge (the repository owner can override), and deployment is
deliberately not automated yet; see the [deployment checklist](docs/DEPLOYMENT_CHECKLIST.md) for what that needs.

### Project layout

```
app/
  main.py                 app factory (middleware, routes, settings)
  config.py               all settings, validated at startup
  api/                    routes, dependencies (auth, rate limit, concurrency), middleware, error handlers
  orchestrator/pipeline.py  the pipeline: guard -> mask -> 4 agents -> revise -> restore -> safety check
  agents/                 profile_analyzer, ats_optimizer, resume_writer, reviewer (+ base, context)
  prompts/                the agents' system prompts, as plain text
  llm/                    Gemini + Ollama clients, router, circuit breaker, fake + simulated LLMs
  core/                   security, PII, rate limiter, logging, metrics, errors
  schemas/                Pydantic contracts: request, agent outputs, response
scripts/smoke_test.py     post-deployment smoke test
loadtest/                 load-test driver and simulated-LLM server
tests/                    ~600 tests; snapshots/ holds the API contract
```

---

## Known limitations

Stated plainly, so nobody finds them by surprise. Several are asserted by `xfail` tests in the suite.

- **Prompt-injection detection is pattern-based.** It catches common evasions but not paraphrases, other languages,
  encodings or social-engineering text. Other layers (fenced untrusted data, strict schemas, fact and number
  grounding, the output scan, the Reviewer) are the defense for those.
- **PII in free text:** names and street addresses are *not* detected (that needs an ML model); structured names live
  in `contact` and never reach the LLM. A plain 10-digit number is not treated as a phone number (it would also match
  metrics). Contact-style values (email, phone, links) are restored for the user; SSNs, cards and birth dates are not.
- **Keyword matching is literal** (case- and accent-insensitive, whole-term). "Scheduling" does not match "scheduled"
  unless the ATS agent lists it as an alias. Real ATS software behaves similarly.
- **The Reviewer's first-person lint is English-only**, and LLM reviewers occasionally flag correct text.
- **State is per process** (circuit breakers, rate limits, metrics). Several workers or replicas multiply the limits.
- **Deadlines are checked between stages**, so a request can run up to the budget plus one in-flight LLM call.
- **A very long URL in free text can fail the response** (`response_assembly_failed`) because the restored value
  exceeds a field limit.
- **There is no local-only mode:** `GEMINI_API_KEY` is required, so masked candidate text is sent to Gemini whenever
  it is healthy.
- A request rejected as `server_busy` still spends one rate-limit token.

---

## Assignment requirements map

| Requirement from the capstone brief | Where it is |
|---|---|
| FastAPI endpoint | [app/api/routes.py](app/api/routes.py), [app/main.py](app/main.py) |
| Authentication layer | [dependencies.py](app/api/dependencies.py), [security.py](app/core/security.py) |
| Orchestrator | [app/orchestrator/pipeline.py](app/orchestrator/pipeline.py) |
| Profile Analyzer agent | [profile_analyzer.py](app/agents/profile_analyzer.py) |
| ATS Optimization agent | [ats_optimizer.py](app/agents/ats_optimizer.py) |
| Resume Writer agent | [resume_writer.py](app/agents/resume_writer.py) |
| Reviewer agent | [reviewer.py](app/agents/reviewer.py) |
| Structured JSON responses | [app/schemas/](app/schemas/) |
| Logging and monitoring | [logging.py](app/core/logging.py), [metrics.py](app/core/metrics.py), [Operations runbook](#operations-runbook) |
| Enterprise security | [Security model](#security-model) |
| Deployment readiness | [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [deployment checklist](docs/DEPLOYMENT_CHECKLIST.md), CI |
