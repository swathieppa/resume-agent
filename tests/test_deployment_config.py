"""Deployment configuration tests: what would the CONTAINER actually receive?

Compose reads the developer's `.env` for ${...} values, and a dev .env legitimately says things that are
WRONG inside a container (OLLAMA_HOST=localhost, LOG_DIR=logs, ENABLE_DOCS=true). Eyeballing the YAML
missed this once, so these tests resolve the compose file with deliberately hostile dev values and check
the result. The Dockerfile is checked statically for the properties that keep the image safe.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
needs_docker = pytest.mark.skipif(shutil.which("docker") is None, reason="the docker CLI is not installed")


def resolved_compose(extra_env=None, profiles=()):
    """The compose file exactly as Compose would hand it to Docker, as a dict."""
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"),
           "GEMINI_API_KEY": "test-gemini-key", "API_KEYS": "test-client-key", **(extra_env or {})}
    cmd = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "--env-file", os.devnull]
    for p in profiles:
        cmd += ["--profile", p]
    out = subprocess.run(cmd + ["config", "--format", "json"], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


# What a developer's .env typically contains, and what must NOT reach the container.
HOSTILE_DEV_ENV = {
    "OLLAMA_HOST": "http://localhost:11434",  # "localhost" inside a container is the container itself
    "LOG_DIR": "logs",  # the root filesystem is read-only
    "ENABLE_DOCS": "true",
}


@needs_docker
def test_dev_env_values_cannot_leak_wrong_settings_into_the_container():
    env = resolved_compose(HOSTILE_DEV_ENV)["services"]["api"]["environment"]
    assert env["OLLAMA_HOST"] == "http://host.docker.internal:11434"
    assert env["LOG_DIR"] == ""  # stdout only
    assert env["ENABLE_DOCS"] == "false"  # the interactive docs stay OFF


@needs_docker
def test_docker_specific_overrides_do_work():
    env = resolved_compose({"DOCKER_OLLAMA_HOST": "http://ollama:11434", "DOCKER_ENABLE_DOCS": "true"})
    api = env["services"]["api"]["environment"]
    assert api["OLLAMA_HOST"] == "http://ollama:11434" and api["ENABLE_DOCS"] == "true"


@needs_docker
@pytest.mark.parametrize("missing", ["GEMINI_API_KEY", "API_KEYS"])
def test_compose_refuses_to_start_without_the_required_secrets(missing):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"),
           "GEMINI_API_KEY": "x", "API_KEYS": "y"}
    del env[missing]
    out = subprocess.run(["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "--env-file", os.devnull,
                          "config", "--quiet"], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and missing in out.stderr


@needs_docker
def test_the_api_container_is_hardened():
    api = resolved_compose()["services"]["api"]
    assert api["read_only"] is True
    assert api["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in api["security_opt"]
    assert api["init"] is True
    assert api["pids_limit"] == 128 and int(api["mem_limit"]) <= 1_073_741_824
    assert api["restart"] == "unless-stopped"
    assert "env_file" not in api  # secrets are passed explicitly, never by shipping a whole file in


@needs_docker
def test_the_port_is_bound_to_localhost_only():
    (port,) = resolved_compose()["services"]["api"]["ports"]
    assert port["host_ip"] == "127.0.0.1" and port["target"] == 8000


def duration_seconds(text: str) -> int:
    """Parse Compose's Go-style duration, e.g. '3m20s', '200s', '1h2m3s'."""
    units = {"h": 3600, "m": 60, "s": 1}
    parts = re.findall(r"(\d+)([hms])", text)
    assert parts and "".join(n + u for n, u in parts) == text, f"unrecognised duration {text!r}"
    return sum(int(n) * units[u] for n, u in parts)


def test_duration_parser_is_exact():
    assert duration_seconds("3m20s") == 200 and duration_seconds("200s") == 200
    assert duration_seconds("1h2m3s") == 3723 and duration_seconds("45s") == 45


@needs_docker
def test_shutdown_grace_outlasts_the_servers_graceful_period():
    grace = duration_seconds(resolved_compose()["services"]["api"]["stop_grace_period"])
    server_grace = int(re.search(r"--timeout-graceful-shutdown\W+(\d+)", (ROOT / "Dockerfile").read_text()).group(1))
    # Docker must not SIGKILL the container while uvicorn is still draining requests, AND the drain
    # must be at least as long as a request is allowed to run (the pipeline's own deadline).
    assert grace > server_grace >= 180


@needs_docker
def test_the_optional_local_llm_service_only_exists_under_its_profile():
    assert "ollama" not in resolved_compose()["services"]
    assert "ollama" in resolved_compose(profiles=["local-llm"])["services"]


# ------------------------------------------------------------------ the Dockerfile, checked statically
DOCKERFILE = (ROOT / "Dockerfile").read_text()


def instructions(name):
    return [line for line in DOCKERFILE.splitlines() if line.strip().upper().startswith(name)]


def test_dockerfile_runs_as_a_non_root_user():
    users = [u.split(None, 1)[1].strip() for u in instructions("USER")]
    assert users and users[-1] not in {"root", "0", "0:0", "root:root"}


def test_dockerfile_is_multi_stage_and_installs_only_runtime_requirements():
    assert len(instructions("FROM")) >= 2
    assert "requirements.txt" in DOCKERFILE and "requirements-dev.txt" not in DOCKERFILE


def test_dockerfile_never_copies_secrets_or_tests_into_the_image():
    copies = " ".join(instructions("COPY") + instructions("ADD"))
    for forbidden in (".env", "tests", "loadtest", ".git", "*.pem"):
        assert forbidden not in copies.replace("--from=builder", ""), forbidden
    assert not re.search(r"^\s*(ENV|ARG)\s+\w*(KEY|SECRET|TOKEN|PASSWORD)\w*\s*=?\s*\S+", DOCKERFILE, re.M | re.I)


def test_dockerfile_has_a_healthcheck_on_the_liveness_endpoint():
    # The HEALTHCHECK instruction spans several lines (line continuations), so look at the whole block.
    block = re.search(r"^HEALTHCHECK\b.*?(?=^\S|\Z)", DOCKERFILE, re.M | re.S)
    assert block, "no HEALTHCHECK instruction"
    assert "/health" in block.group(0) and "127.0.0.1:8000" in block.group(0)
    assert "/ready" not in block.group(0)  # liveness only: a degraded-but-serving app must not be killed


def test_dockerfile_starts_one_worker_through_the_app_factory():
    cmd = " ".join(instructions("CMD") + [ln for ln in DOCKERFILE.splitlines() if ln.startswith('     "')])
    assert "app.main:create_app" in cmd and "--factory" in cmd
    assert "--workers" not in cmd  # per-process breaker/limiter/metrics: scale by containers, not workers
    assert "--no-access-log" in cmd


def test_dockerignore_excludes_secrets_and_dev_material():
    lines = {ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    for must in (".env", ".env.*", ".git", ".venv", "tests", "loadtest", "logs"):
        assert must in lines, must


def test_requirements_are_split_so_test_tools_stay_out_of_production():
    runtime = (ROOT / "requirements.txt").read_text()
    dev = (ROOT / "requirements-dev.txt").read_text()
    assert "pytest" not in runtime and "pytest" in dev and "-r requirements.txt" in dev
    for line in runtime.splitlines():  # every runtime dependency is pinned to an exact version
        if line.strip() and not line.startswith("#"):
            assert re.match(r"^[A-Za-z0-9_.\-\[\]]+==\d", line), f"unpinned: {line}"
