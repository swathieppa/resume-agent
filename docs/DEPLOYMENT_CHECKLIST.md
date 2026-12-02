# Deployment readiness checklist

An honest ledger of what has been **verified**, what is **partial**, and what is still **open** before this service
runs in front of real users. Written for whoever owns the deployment decision.

**Status key:** ✅ Verified (evidence given) · ⚠️ Partial (works, but with a stated gap) · ⬜ Open (not done; needs an owner or a decision)

**Summary: ✅ 24 verified · ⚠️ 8 partial · ⬜ 19 open**

> **Verdict.** Ready for an **internal demo or a pilot with trusted users** behind a TLS-terminating proxy.
> **Not yet ready for public production.** The blockers are not code defects; they are decisions and
> infrastructure nobody has made yet: TLS and secrets handling (B7, B8), capacity sizing against a real LLM
> quota (C6, C9), a place to publish and run the image (E5-E8), and a data-protection review (F2, F3).

Re-verify at any time: `make ci && make audit && make docker-smoke` (all three were run before this was written).

---

## A. Correctness and quality

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| A1 | Automated test suite | ✅ | About 630 tests, 100% line coverage; CI gate is 98%. `make cov` |
| A2 | Adversarial and security tests | ✅ | Injection evasions, hostile input, PII corpus. 7 known limits are documented as strict-xfail tests ([test_adversarial.py](../tests/test_adversarial.py)) |
| A3 | Concurrency and isolation | ✅ | 24 simultaneous requests never mix data; the tests were mutation-checked against an injected shared-state bug ([test_concurrency.py](../tests/test_concurrency.py)) |
| A4 | API contract is protected | ✅ | OpenAPI and response-shape snapshots plus golden requests; accidental breaking changes fail with a diff ([test_contract.py](../tests/test_contract.py)) |
| A5 | Docs match the code | ✅ | Config table, examples, error codes, metrics and links are tested ([test_docs.py](../tests/test_docs.py)) |
| A6 | Resume quality with the real LLMs | ⚠️ | Live runs on a handful of profiles succeeded; multi-industry behavior was tested with a *scripted* LLM. **No human-rated evaluation set** exists, so quality across industries is unmeasured |
| A7 | Meaning of the ATS score | ⚠️ | Explainable weighted keyword coverage; **not validated against any real employer's ATS** |

## B. Security

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| B1 | API-key authentication | ✅ | Timing-safe comparison, identical 401s, key fingerprints in logs; live-verified over HTTP |
| B2 | Abuse controls | ✅ | Per-key rate limit, concurrency cap, body-size limit (413 verified over real HTTP including chunked uploads) |
| B3 | Prompt-injection defenses | ✅ | Pattern scan with evasion handling, fenced untrusted data, strict schemas, output scan. Pattern limits are documented ([README](../README.md#known-limitations)) |
| B4 | PII protection | ✅ | Masking before any LLM call; SSNs, cards and birth dates never restored; **0 occurrences** of keys or candidate data in the container logs |
| B5 | Container hardening | ✅ | Verified on a running container: non-root, read-only filesystem, all capabilities dropped, no privilege escalation, memory/CPU/process limits |
| B6 | Python dependency vulnerabilities | ✅ | `make audit` found none; CI re-runs it weekly |
| B7 | TLS | ⬜ | **Not provided.** Terminate TLS at a reverse proxy or load balancer; compose binds to `127.0.0.1` for this reason |
| B8 | Secrets management | ⬜ | Secrets are environment variables, which anyone with `docker inspect` can read. Use the platform's secret store |
| B9 | OS-level image scan | ⬜ | `pip-audit` covers Python packages only; run Trivy or Grype on the image |
| B10 | Supply-chain pinning | ⬜ | GitHub Actions and the base image are pinned to version *tags*; pin to commit SHAs / image digests. Transitive Python dependencies are unpinned (no lock file) |
| B11 | Independent security review | ⬜ | All testing so far was done by the author; get an independent review or penetration test |
| B12 | API-key lifecycle | ⚠️ | Rotation is documented ([README](../README.md#routine-operations)) but manual; keys have no per-client quotas, scopes or expiry |

## C. Reliability and capacity

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| C1 | Timeouts and retries | ✅ | Every LLM call has a timeout; timeouts are never retried (measured: failed Gemini call 50 s → 24.5 s) |
| C2 | Provider failover | ✅ | Circuit breaker plus fallback, verified live and under concurrent load; the load test found and fixed a breaker race |
| C3 | Graceful shutdown | ✅ | Stopped a container with a real request in flight: it completed with HTTP 200 (101 s), Docker waited instead of killing it |
| C4 | Behavior under overload | ✅ | 80 simultaneous requests: excess answered `503` in ~150 ms; `/health` p95 11 ms (was 2.4 s before the fix) |
| C5 | Stability over time | ✅ | 600-request soak: memory flat (52→56 MB), latency flat |
| C6 | Capacity for real traffic | ⚠️ | Measured with the real LLMs only in a *degraded* state (Gemini timing out): ~100-170 s per resume, ~2 requests/min per instance at the default cap. A fully healthy-Gemini end-to-end time has **not** been measured. See the sizing worksheet below |
| C7 | Running several instances | ⚠️ | Breaker, rate limiter and metrics are per process, so limits multiply per replica. Multi-instance operation was never tested |
| C8 | Real-LLM concurrency | ⚠️ | Load tests used a simulated LLM (to avoid burning quota). Behavior of Gemini/Ollama under parallel load is unmeasured |
| C9 | LLM quota and cost | ⬜ | The Gemini free-tier rate limits were never established. Decide on a paid tier or another provider before real traffic |

## D. Observability

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| D1 | Structured logs | ✅ | JSON lines with request IDs; audited for secrets and PII |
| D2 | Metrics | ✅ | 20 Prometheus metrics; a live scrape was parsed by the official parser; labels are cardinality-safe |
| D3 | Alert rules | ⚠️ | Written as sketches in the [README](../README.md#operations-runbook); **never run against a real Prometheus** |
| D4 | Dashboards | ⬜ | None built. Create views for traffic, error rate by code, latency percentiles, circuit state and ATS-score distribution from the metrics listed in the [README](../README.md#operations-runbook) |
| D5 | Log shipping and retention | ⬜ | Logs go to stdout only; a collector and a retention policy are needed |
| D6 | Distributed tracing | ⬜ | Not implemented (the request ID is the only correlation) |
| D7 | On-call and escalation | ⬜ | A troubleshooting table exists; paging, ownership and escalation do not |
| D8 | Service-level objectives | ⬜ | Undefined (availability, latency, error budget) |

## E. Build and release

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| E1 | Reproducible container image | ✅ | Multi-stage, 308 MB, healthcheck, no secrets or tests inside (verified by inspecting the image) |
| E2 | Container smoke test | ✅ | `make docker-smoke`: 8/8 with dummy secrets in 11 s; 9/9 with a real resume against Docker Compose |
| E3 | CI pipeline | ✅ | The first run on GitHub Actions passed all three jobs: lint + tests + 98% coverage gate, dependency audit, and image build + container smoke test (8/8). The weekly scheduled run has not triggered yet |
| E4 | `linux/amd64` image | ✅ | The CI log shows the image built on an x86_64 runner (the dependency install inside the build downloaded `x86_64` wheels) and the container smoke test passed there; `arm64` was verified locally |
| E5 | Container registry | ⬜ | Nowhere to publish images yet |
| E6 | Versioning and release tags | ⬜ | Images are tagged `local` / `ci` only |
| E7 | Deployment target and CD | ⬜ | No platform chosen (Kubernetes, ECS, Cloud Run, ...); no automated deployment |
| E8 | Rollback procedure | ⬜ | Depends on the platform; graceful shutdown is ready for rolling updates |
| E9 | Version-control state | ✅ | The project is in a private GitHub repository with its history, and CI runs on every push and pull request. Commits are authored with a personal address, not a work one |
| E10 | Branch protection | ⬜ | Nothing yet *requires* CI to pass before changes reach `main`. Attempted via the API and refused: GitHub does not offer branch protection on private repositories of a free account. Current mitigation: collaborators get Read access only. To close it, make the repo public or upgrade the plan, then require the three CI jobs and one review |

## F. Data and compliance

| ID | Item | Status | Evidence / what is needed |
|---|---|---|---|
| F1 | Data retention | ✅ | Stateless: nothing is written to disk or a database |
| F2 | Data sent to LLM providers | ⚠️ | Only masked career text leaves the system, but **provider data-use terms have not been reviewed** (free tiers commonly allow use for product improvement) |
| F3 | Privacy and legal review | ⬜ | GDPR/CCPA applicability, lawful basis, user notice: owner decision |
| F4 | Local-only mode | ⬜ | Not implemented: `GEMINI_API_KEY` is required, so text goes to Gemini whenever it is healthy |
| F5 | Names and addresses in free text | ⬜ | Known gap; closing it needs an NER model (a documented xfail test tracks it) |

---

## Sizing worksheet (decision C6)

One instance handles `MAX_CONCURRENT_REQUESTS` resumes at once, each taking `T` seconds:

```
capacity per instance (requests/min) = MAX_CONCURRENT_REQUESTS x 60 / T
instances needed                     = ceil( peak requests/min / capacity per instance )
```

| Assumption | `T` | Capacity per instance (cap = 4) | Instances for 20 requests/min at peak |
|---|---|---|---|
| Measured, Gemini degraded, Ollama covering | ~130 s | ~1.8 / min | 11 |
| Illustrative, only if Gemini is healthy and fast | ~40 s *(not measured)* | ~6 / min | 4 |

Two limits sit outside this formula: the **LLM provider's own quota** (C9), and the fallback **Ollama** model, which
usually serves one request at a time on a single machine. Measure `T` for your real provider before trusting any
row. `resume_pipeline_duration_seconds` gives it directly.

## Decisions only the owner can make

1. **Target scale and the LLM plan:** expected peak requests per minute, and which provider tier can serve it (C6, C9).
2. **Where it runs:** platform, region, registry, and how secrets are injected (B8, E5-E8).
3. **TLS and network exposure:** which proxy or load balancer, and who may reach `/metrics` (B7).
4. **Data policy:** whether masked text may go to a third-party LLM, and whether a local-only mode is required (F2-F4).
5. **Quality bar:** who rates real output across industries, and what score is acceptable (A6, A7).
6. **Operations:** who is on call, the SLOs, and where logs and metrics are kept (D3-D8).

## Verification commands

```bash
make ci            # ruff, then all tests with the coverage gate
make audit         # known-vulnerability scan of the runtime dependencies
make docker-smoke  # build, run the hardened container, smoke-test it
python -m loadtest.run all    # load test: real server, simulated LLM (takes a few minutes)
SMOKE_API_KEY=... python -m scripts.smoke_test --base-url http://127.0.0.1:8000 --generate   # one real resume
```
