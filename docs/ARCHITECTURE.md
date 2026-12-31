# Architecture in one page

A FastAPI service that turns a candidate profile and a job description into an ATS-optimized resume, using four
LLM agents run in sequence. The design rule behind every choice: **the LLM advises, code decides.**

## 1. What happens to one request

```mermaid
flowchart TD
    C["Client<br/>POST /v1/resume/generate"] --> G

    subgraph G["Gate: before any LLM is called"]
        direction LR
        G1["Body size limit"] --> G2["API key check<br/>(timing-safe)"] --> G3["Rate limit<br/>per key"] --> G4["Concurrency cap<br/>503 if busy"]
    end

    G --> S

    subgraph S["Safety in"]
        direction LR
        S1["Schema validation<br/>(unknown fields rejected)"] --> S2["Prompt-injection scan"] --> S3["PII masking<br/>contact block never enters a prompt"]
    end

    S --> P

    subgraph P["Pipeline: four agents, in order, one deadline (180 s)"]
        direction LR
        A1["1. Profile<br/>Analyzer"] --> A2["2. ATS<br/>Optimizer"] --> A3["3. Resume<br/>Writer"] --> A4["4. Reviewer"]
        A4 -- "failed review:<br/>one revision pass" --> A3
    end

    P <--> R

    subgraph R["LLM router"]
        direction LR
        R1["Gemini<br/>(primary)"] -- "circuit breaker open,<br/>or call failed" --> R2["Ollama<br/>(fallback)"]
    end

    P --> O

    subgraph O["Safety out"]
        direction LR
        O1["Restore PII<br/>(SSN, card, birth date<br/>are never restored)"] --> O2["Output compliance<br/>scan"]
    end

    O --> OUT["JSON response<br/>resume, ATS score, review,<br/>warnings, metadata"]
```

## 2. Where code overrides the LLM

Each agent's output is checked, repaired or replaced by plain code. This is why a small, fallible model can sit
inside a system that makes strong guarantees.

| Agent | The LLM decides | Code decides |
|---|---|---|
| Profile Analyzer | Candidate level, domain, strengths | Whether the answer makes sense (for example, level versus years of experience); otherwise it retries with feedback |
| ATS Optimizer | Which keywords matter, with weights and aliases | The **score itself**: weighted coverage computed deterministically, so it is explainable and repeatable |
| Resume Writer | Wording of the summary and bullets | Facts (titles, companies, dates, education) are copied from the profile; **any number not in the profile is rejected**; skills are filtered to the profile |
| Reviewer | Grammar, consistency and tone notes | **Pass or fail**: a fixed rule (every category score at least 70 and no high-severity issue); the model's own pass flag is ignored |

## 3. Failure handling

| Failure | Behavior |
|---|---|
| Gemini errors or times out | Router falls back to Ollama. After 2 consecutive failures the circuit opens for 60 s and Gemini is skipped. |
| Both providers fail | `503 llm_unavailable`, naming the stage that failed. |
| Call timed out | Never retried (a hung provider would double the wait). Only 429/500/502/503 and connection errors are retried once. |
| Revision pass fails | The first draft is returned with its review and a warning, not an error. |
| Too many requests | `429` (per-key rate limit) or `503 server_busy` with `Retry-After` (concurrency cap). |
| 180 s deadline exceeded | `504`, checked before each stage. |

## 4. Observability

- **Logs:** JSON lines, one `request_id` on every line of a request. Counts of masked data are logged, never values.
- **Metrics:** `/metrics` (Prometheus), low-cardinality labels. `/health` says the process is alive; `/ready` also
  reports each provider's circuit state.
- **Errors:** one shape for every error (`request_id`, `error.code`, `error.message`, `failed_stage`).

## 5. Where the code lives

| Concern | Location |
|---|---|
| App factory, middleware, routes, auth, rate limit | `app/main.py`, `app/api/` |
| Pipeline and stage order, revision, deadline | `app/orchestrator/pipeline.py` |
| The four agents and their shared base | `app/agents/` |
| Gemini and Ollama clients, router, circuit breaker | `app/llm/` |
| PII masking, injection scan, compliance, metrics, logging | `app/core/` |
| Request and response schemas | `app/schemas/` |
| Prompts (plain text, one file per agent) | `app/prompts/` |

## 6. Known limits

Rate limits, circuit breakers and metrics are kept **per process**, so several workers multiply the limits. There is
no local-only mode yet, and names or addresses written in free text are not masked. The full list, with status, is in
the [deployment checklist](DEPLOYMENT_CHECKLIST.md).
