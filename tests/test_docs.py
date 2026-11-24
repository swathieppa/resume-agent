"""Docs tests: the README must agree with the code.

A README that has drifted from the code is worse than none, so these tests fail when:
  * the configuration table differs from `Settings` (names, defaults, descriptions),
  * an example JSON block no longer validates against the real schemas,
  * an error code, endpoint or metric is missing from / invented in the docs,
  * a link, a `python -m` module or a `make` target in the docs does not exist.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.config import Settings
from app.core.errors import AppError
from app.core.metrics import Metrics
from app.main import create_app
from app.schemas.request import ResumeRequest
from app.schemas.response import ResumeResponse
from tests.test_api import make_settings

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def section_after(marker: str) -> str:
    """The text from an HTML-comment marker to the end of the README."""
    assert marker in README, f"README is missing the marker {marker}"
    return README.split(marker, 1)[1]


def table_rows(text: str):
    """Yield the cells of consecutive markdown table rows (stops at the first non-table line)."""
    started = False
    for line in text.splitlines():
        if line.startswith("|"):
            started = True
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            if set("".join(cells)) <= set("-: "):  # the |---|---| separator row
                continue
            yield cells
        elif started:
            return


# ============================================================ configuration table
def expected_default_cell(field) -> str:
    if field.is_required():
        return "*required*"
    d = field.default
    if d == "":
        return "*(empty)*"
    if isinstance(d, bool):
        return f"`{str(d).lower()}`"
    return f"`{d}`"


def test_config_table_matches_settings_exactly():
    rows = list(table_rows(section_after("<!-- config-table -->")))
    header, *body = rows
    assert [h.lower() for h in header] == ["variable", "default", "description"]
    documented = {cells[0].strip("`"): cells for cells in body}

    expected_names = {name.upper() for name in Settings.model_fields}
    assert set(documented) == expected_names, (
        f"undocumented: {expected_names - set(documented)}; documented but not real: {set(documented) - expected_names}")

    for name, field in Settings.model_fields.items():
        _, default, description = documented[name.upper()]
        assert default == expected_default_cell(field), f"{name.upper()}: README default {default!r}"
        assert description == field.description, f"{name.upper()}: description differs from app/config.py"


def test_every_setting_is_in_env_example_with_the_same_default():
    text = (ROOT / ".env.example").read_text()
    values = dict(re.findall(r"^([A-Z_]+)=(.*)$", text, re.M))
    for name, field in Settings.model_fields.items():
        assert name.upper() in values, f"{name.upper()} missing from .env.example"
        if field.is_required():
            continue  # placeholders, not real defaults
        assert values[name.upper()] == (str(field.default).lower() if isinstance(field.default, bool) else str(field.default)), \
            f".env.example default for {name.upper()} differs from the code"


@pytest.mark.skipif(shutil.which("docker") is None, reason="the docker CLI is not installed")
def test_compose_passes_through_settings_with_the_applications_own_defaults():
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"), "GEMINI_API_KEY": "x", "API_KEYS": "y"}
    out = subprocess.run(["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "--env-file", os.devnull,
                          "config", "--format", "json"], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    container_env = json.loads(out.stdout)["services"]["api"]["environment"]
    deliberately_different = {"ENABLE_DOCS", "LOG_DIR", "OLLAMA_HOST"}  # container-specific, see docker-compose.yml
    for name, field in Settings.model_fields.items():
        key = name.upper()
        if field.is_required() or key in deliberately_different:
            continue
        assert key in container_env, f"{key} is not passed through by docker-compose.yml"
        want = str(field.default).lower() if isinstance(field.default, bool) else str(field.default)
        assert container_env[key].lower() == want.lower(), f"compose default for {key} differs from the code"


# ============================================================ example JSON
def example(kind: str) -> dict:
    match = re.search(rf"<!-- example: {kind} -->\s*```json\n(.*?)```", README, re.S)
    assert match, f"no '{kind}' example block in the README"
    return json.loads(match.group(1))


def test_the_request_example_is_a_valid_request():
    ResumeRequest.model_validate(example("request"))


def test_the_response_example_is_a_valid_response():
    parsed = ResumeResponse.model_validate(example("response"))
    assert parsed.status == "success" and parsed.meta.llm_calls == 4


def test_the_request_example_really_runs_and_matches_the_response_example():
    """Run the README's own request through the real pipeline (scripted LLM) and compare the facts."""
    from app.llm.router import LLMRouter
    from app.orchestrator.pipeline import ResumePipeline
    from tests.test_scenarios import NURSE_LLM

    request = ResumeRequest.model_validate(example("request"))
    got = ResumePipeline(LLMRouter([NURSE_LLM()])).run(request, "doc-check")
    shown = ResumeResponse.model_validate(example("response"))
    assert got.resume.experience[0].bullets == shown.resume.experience[0].bullets
    assert got.ats.ats_score == shown.ats.ats_score == 79
    assert got.resume.education == shown.resume.education
    assert got.contact == shown.contact


# ============================================================ error codes and endpoints
def all_error_classes():
    def walk(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from walk(sub)
    return [AppError, *walk(AppError)]


def test_error_table_lists_every_error_code_with_the_right_http_status():
    rows = list(table_rows(section_after("<!-- error-codes -->")))[1:]
    documented = {}
    for cells in rows:
        codes = re.findall(r"`([a-z_]+)`", cells[0])
        statuses = [s.strip() for s in cells[1].split("/")]
        documented.update(dict(zip(codes, statuses, strict=True)))

    for cls in all_error_classes():
        assert cls.code in documented, f"error code {cls.code} is not in the README table"
        assert documented[cls.code] == str(cls.status_code), f"{cls.code}: README says {documented[cls.code]}"
    for generic in ("invalid_request", "not_found", "method_not_allowed"):
        assert generic in documented
    # ...and nothing invented:
    real = {c.code for c in all_error_classes()} | {"invalid_request", "not_found", "method_not_allowed"}
    assert set(documented) == real


def test_every_endpoint_is_documented():
    app = create_app(make_settings(), pipeline=None, configure_logging=False)
    paths = set(app.openapi()["paths"]) | {"/metrics"}
    for path in paths:
        assert f"`{path}`" in README or f"POST {path}" in README or f"GET {path}" in README, path


# ============================================================ metrics
def metric_tokens_in_readme():
    # `(?![a-z_]|\.py)` keeps file names like resume_writer.py from being mistaken for metrics.
    return set(re.findall(r"\bresume_[a-z_]+(?![a-z_]|\.py)", README))


def real_metric_names():
    names = set()
    for family in Metrics().registry.collect():
        if not family.name.startswith("resume_"):
            continue
        if family.type == "counter":
            names.add(f"{family.name}_total")
        elif family.type == "histogram":
            names |= {family.name, f"{family.name}_bucket", f"{family.name}_sum", f"{family.name}_count"}
        else:
            names.add(family.name)
    return names


# Real identifiers that merely START with "resume_" but are not metric names (the Writer agent's name).
NOT_METRICS = {"resume_writer"}


def test_readme_mentions_only_metrics_that_exist():
    unknown = metric_tokens_in_readme() - real_metric_names() - NOT_METRICS
    assert not unknown, f"the README names metrics that do not exist: {sorted(unknown)}"


def test_every_metric_is_documented_in_the_readme():
    documented = metric_tokens_in_readme()
    missing = []
    for name in real_metric_names():
        base = re.sub(r"_(bucket|sum|count)$", "", name)
        if name not in documented and base not in documented:
            missing.append(name)
    assert not missing, f"metrics missing from the README: {sorted(missing)}"


# ============================================================ links, modules, make targets
def heading_slugs(text: str):
    slugs = set()
    for heading in re.findall(r"^#{1,6}\s+(.*)$", text, re.M):
        slug = re.sub(r"[^a-z0-9 \-]", "", heading.strip().lower()).replace(" ", "-")
        slugs.add(slug)
    return slugs


def test_every_relative_link_and_anchor_in_the_readme_resolves():
    slugs = heading_slugs(README)
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", README):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = target.partition("#")
        if path and not (ROOT / path).exists():
            broken.append(target)
        elif not path and anchor not in slugs:
            broken.append(target)
    assert not broken, f"broken links: {broken}"


def test_python_modules_named_in_the_readme_exist():
    for module in set(re.findall(r"python -m ([\w.]+)", README)):
        assert importlib.util.find_spec(module) is not None, module
    app_target = re.search(r"uvicorn ([\w.]+):(\w+) --factory", README)
    assert app_target and importlib.util.find_spec(app_target.group(1)) is not None


def test_make_targets_named_in_the_readme_exist_in_the_makefile():
    makefile = (ROOT / "Makefile").read_text()
    defined = set(re.findall(r"^([A-Za-z0-9_-]+):", makefile, re.M))
    mentioned = set(re.findall(r"^make ([a-z0-9-]+)", README, re.M))
    assert mentioned, "the README should document the make targets"
    assert mentioned <= defined, f"documented but not defined: {mentioned - defined}"


# ============================================================ the deployment checklist
CHECKLIST_PATH = ROOT / "docs" / "DEPLOYMENT_CHECKLIST.md"


def checklist_rows():
    return re.findall(r"^\| ([A-F]\d+) \| (.*?) \| (✅|⚠️|⬜) \| (.*) \|$", CHECKLIST_PATH.read_text(encoding="utf-8"), re.M)


def test_checklist_summary_counts_match_the_table():
    from collections import Counter

    text = CHECKLIST_PATH.read_text(encoding="utf-8")
    counts = Counter(status for _, _, status, _ in checklist_rows())
    stated = re.search(r"\*\*Summary: ✅ (\d+) verified · ⚠️ (\d+) partial · ⬜ (\d+) open\*\*", text)
    assert stated, "the summary line is missing or malformed"
    assert tuple(map(int, stated.groups())) == (counts["✅"], counts["⚠️"], counts["⬜"])


def test_checklist_ids_are_unique_and_grouped_by_section():
    ids = [i for i, *_ in checklist_rows()]
    assert len(ids) == len(set(ids)) >= 40
    for letter in "ABCDEF":
        numbers = [int(i[1:]) for i in ids if i[0] == letter]
        assert numbers == list(range(1, len(numbers) + 1)), f"section {letter} numbering is not 1..n"


def test_every_verified_item_cites_evidence_and_every_open_item_says_what_is_needed():
    for item_id, _, _status, detail in checklist_rows():
        assert len(detail.strip()) >= 25, f"{item_id} has no real evidence / explanation"


def test_every_link_in_the_checklist_resolves():
    text = CHECKLIST_PATH.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith("http"):
            continue
        path = target.partition("#")[0]
        assert (CHECKLIST_PATH.parent / path).exists(), target


def test_checklist_ids_referenced_in_the_verdict_exist():
    text = CHECKLIST_PATH.read_text(encoding="utf-8")
    verdict = text.split("> **Verdict.**", 1)[1].split("\n\n", 1)[0]
    known = {i for i, *_ in checklist_rows()}
    for ref in re.findall(r"\b([A-F]\d+)\b", verdict):
        assert ref in known, f"the verdict mentions {ref}, which is not in the table"


def test_the_assignment_map_points_at_real_files():
    section = README.split("## Assignment requirements map", 1)[1]
    links = re.findall(r"\]\(([^)#\s]+)\)", section)
    assert len(links) >= 10
    assert all((ROOT / link).exists() for link in links)
