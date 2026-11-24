"""The CI workflow cannot be executed locally, so test the file for the mistakes that make pipelines unsafe,
flaky, or quietly useless (e.g. a coverage gate that is never run, or a step calling a `make` target that
does not exist)."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
TEXT = WORKFLOW_PATH.read_text()
WORKFLOW = yaml.safe_load(TEXT)
MAKEFILE = (ROOT / "Makefile").read_text()
JOBS = WORKFLOW["jobs"]


def steps(job):
    return JOBS[job]["steps"]


def all_steps():
    for name, job in JOBS.items():
        for step in job["steps"]:
            yield name, step


def triggers():
    return WORKFLOW.get("on") or WORKFLOW.get(True)  # YAML 1.1 parses the key `on` as the boolean True


def test_the_pipeline_has_the_expected_jobs():
    assert set(JOBS) == {"test", "audit", "docker"}


def test_triggers_cover_pull_requests_main_a_weekly_schedule_and_manual_runs():
    t = triggers()
    assert {"push", "pull_request", "schedule", "workflow_dispatch"} <= set(t)
    assert t["push"]["branches"] == ["main"]
    assert re.fullmatch(r"\S+ \S+ \S+ \S+ \S+", t["schedule"][0]["cron"])


def test_no_dangerous_pull_request_target_trigger():
    # pull_request_target runs with write access and secrets on code from forks: a classic supply-chain hole.
    assert "pull_request_target" not in triggers()


def test_permissions_are_read_only_by_default():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    for job in JOBS.values():
        assert "permissions" not in job or job["permissions"].get("contents") != "write"


def test_every_job_has_a_timeout():
    for name, job in JOBS.items():
        assert 1 <= job["timeout-minutes"] <= 30, name


def test_newer_pushes_cancel_older_runs():
    assert WORKFLOW["concurrency"]["cancel-in-progress"] is True and "github.ref" in WORKFLOW["concurrency"]["group"]


def test_every_third_party_action_is_pinned_to_a_version():
    uses = [s["uses"] for _, s in all_steps() if "uses" in s]
    assert uses
    for u in uses:
        assert re.search(r"@(v\d+(\.\d+)*|[0-9a-f]{40})$", u), f"{u} is not pinned (never @main or @master)"


def test_make_targets_called_by_ci_exist_in_the_makefile():
    defined = set(re.findall(r"^([A-Za-z0-9_-]+):", MAKEFILE, re.M))
    called = {m for _, s in all_steps() for m in re.findall(r"\bmake ([a-z0-9-]+)", s.get("run", ""))}
    assert {"ci", "audit", "docker-smoke"} <= called, called
    assert called <= defined, f"CI calls missing targets: {called - defined}"


def test_ci_uses_the_runner_python_not_a_local_venv_path():
    for _, s in all_steps():
        if "make " in s.get("run", ""):
            assert "PY=python" in s["run"], "the Makefile defaults to .venv/bin/python, which does not exist in CI"


def test_the_ci_target_runs_both_lint_and_a_coverage_gate():
    ci_line = re.search(r"^ci:\s*(.*)$", MAKEFILE, re.M).group(1)
    assert "lint" in ci_line and "cov" in ci_line
    assert "--cov-fail-under=$(COV_MIN)" in MAKEFILE
    assert int(re.search(r"^COV_MIN \?= (\d+)", MAKEFILE, re.M).group(1)) >= 95  # a gate that means something


def test_ci_tests_on_the_same_python_version_as_the_docker_image():
    image_version = re.search(r"^ARG PYTHON_VERSION=(\S+)", (ROOT / "Dockerfile").read_text(), re.M).group(1)
    versions = {str(s["with"]["python-version"]) for _, s in all_steps() if s.get("uses", "").startswith("actions/setup-python")}
    assert versions == {image_version}


def test_the_image_is_only_built_after_the_tests_pass():
    assert JOBS["docker"]["needs"] == ["test"]


def test_the_pipeline_needs_no_secrets_at_all():
    assert "secrets." not in TEXT  # the container smoke test uses dummy keys, so nothing sensitive is exposed to CI


def test_the_test_job_installs_the_dev_requirements_and_the_docker_job_only_runtime_ones():
    test_runs = " ".join(s.get("run", "") for s in steps("test"))
    docker_runs = " ".join(s.get("run", "") for s in steps("docker"))
    assert "requirements-dev.txt" in test_runs
    assert "requirements.txt" in docker_runs and "requirements-dev.txt" not in docker_runs


@pytest.mark.parametrize("job", ["test", "audit", "docker"])
def test_every_job_checks_out_the_code_first(job):
    assert steps(job)[0]["uses"].startswith("actions/checkout@")
