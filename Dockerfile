# syntax=docker/dockerfile:1
#
# Production image for the Enterprise AI Resume Generator.
#   docker build -t resume-agent .
#   docker run --rm -p 8000:8000 -e GEMINI_API_KEY=... -e API_KEYS=... resume-agent
# Secrets are passed at RUN time as environment variables. Nothing secret is ever baked into the image.

ARG PYTHON_VERSION=3.10

# ---------------------------------------------------------------- stage 1: build the dependencies
# Everything needed only to INSTALL packages stays in this throw-away stage.
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy ONLY the requirements first: Docker caches this layer, so editing application code does not
# re-download every dependency on the next build.
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---------------------------------------------------------------- stage 2: the runtime image
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="Enterprise AI Resume Generator" \
      org.opencontainers.image.description="Multi-agent, ATS-optimizing resume generation API (FastAPI)"

# PYTHONUNBUFFERED: logs reach `docker logs` immediately. PYTHONDONTWRITEBYTECODE: nothing is written
# at run time, so the container can run with a READ-ONLY root filesystem.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

# A dedicated, unprivileged user with no login shell and no home directory.
RUN groupadd --system --gid 10001 app \
 && useradd  --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /srv
# Code is owned by root and merely READABLE by the app user: even a compromised process cannot rewrite it.
COPY --chown=root:root app ./app
COPY --chown=root:root scripts ./scripts

USER 10001:10001
EXPOSE 8000

# No curl in the slim image, so use Python's standard library. urlopen raises on any non-2xx status,
# which makes the check fail (exit code 1) exactly when /health is not healthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# ONE worker on purpose: the circuit breaker, rate limiter and metrics are per-process, so several workers
# in one container would each hold a different (wrong) picture. Scale by running more CONTAINERS.
# --no-access-log: our own structured request log replaces it (uvicorn's prints URLs with query strings).
# --timeout-graceful-shutdown: on SIGTERM, let in-flight requests (which can take minutes) finish.
CMD ["uvicorn", "app.main:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--no-access-log", "--timeout-graceful-shutdown", "190"]
