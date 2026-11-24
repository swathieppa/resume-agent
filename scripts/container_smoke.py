"""Build the image, run it as a container, and smoke-test it. Used by `make docker-smoke` and by CI.

    python -m scripts.container_smoke              # build + run + smoke test + clean up
    python -m scripts.container_smoke --no-build   # reuse the image that is already built

The container gets DUMMY secrets: every check in the smoke test is answered before the pipeline runs, so no
real LLM is contacted and no real key is needed. The container is always removed afterwards, even on failure.
"""
import argparse
import secrets
import socket
import subprocess
import sys
import time
import uuid

import httpx

from scripts.smoke_test import main as smoke_main

IMAGE = "resume-agent:ci"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sh(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def run(build: bool = True) -> int:
    if build:
        print(f"building {IMAGE} ...", flush=True)
        subprocess.run(["docker", "build", "-t", IMAGE, "."], check=True)

    name = f"resume-agent-smoke-{uuid.uuid4().hex[:8]}"
    port = free_port()
    api_key = secrets.token_urlsafe(24)  # a throw-away key, valid only for this container
    try:
        sh("docker", "run", "-d", "--name", name, "-p", f"127.0.0.1:{port}:8000",
           "-e", "GEMINI_API_KEY=dummy-not-used", "-e", f"API_KEYS={api_key}", "-e", "ENABLE_DOCS=false",
           "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
           IMAGE)

        print("waiting for the container's own healthcheck ...", flush=True)
        deadline = time.time() + 90
        while time.time() < deadline:
            status = sh("docker", "inspect", "--format", "{{.State.Health.Status}}", name, check=False).stdout.strip()
            if status == "healthy":
                break
            if sh("docker", "inspect", "--format", "{{.State.Running}}", name, check=False).stdout.strip() != "true":
                print("container exited early:\n" + sh("docker", "logs", name, check=False).stdout[-2000:])
                return 1
            time.sleep(2)
        else:
            print("container never became healthy:\n" + sh("docker", "logs", name, check=False).stdout[-2000:])
            return 1

        return smoke_main(["--base-url", f"http://127.0.0.1:{port}", "--api-key", api_key, "--timeout", "30"],
                          client_factory=lambda base, timeout: httpx.Client(base_url=base, timeout=timeout))
    finally:
        sh("docker", "rm", "-f", name, check=False)  # always clean up


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-build", action="store_true", help="reuse the already-built image")
    sys.exit(run(build=not parser.parse_args().no_build))
