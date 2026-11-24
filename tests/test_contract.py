"""API contract tests: did we change something clients depend on?

An API is a promise. Renaming a field or dropping an error code breaks every client, even when all our
own tests pass. These tests make such changes DELIBERATE:

  * snapshots   - the OpenAPI spec and the real response shapes are stored in tests/snapshots/.
                  A change fails the test and shows a diff. If the change is intended, regenerate with
                      UPDATE_SNAPSHOTS=1 pytest tests/test_contract.py
                  and review the snapshot diff in code review like any other change.
  * golden requests - payloads real clients may already be sending. They must stay valid FOREVER
                  (additive changes only), so removing or renaming an accepted field fails here.
  * explicit assertions - the parts of the contract the assignment itself names.
"""
import difflib
import json
import os
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel

from app.llm.router import LLMRouter
from app.main import create_app
from app.orchestrator.pipeline import ResumePipeline
from app.schemas.agents import ATSResult, ProfileAnalysis
from app.schemas.request import ResumeRequest
from tests.test_api import AUTH, URL, make_client, make_settings
from tests.test_orchestrator import make_request

SNAPSHOTS = Path(__file__).parent / "snapshots"


def check_snapshot(name: str, data) -> None:
    path = SNAPSHOTS / name
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        path.write_text(text, encoding="utf-8")
        return
    assert path.exists(), f"Snapshot {name} is missing. Create it with: UPDATE_SNAPSHOTS=1 pytest tests/test_contract.py"
    expected = path.read_text(encoding="utf-8")
    if text != expected:
        diff = "\n".join(list(difflib.unified_diff(expected.splitlines(), text.splitlines(),
                                                   "snapshot (committed)", "current API", lineterm=""))[:80])
        pytest.fail(
            f"The API contract changed ({name}). If this is intended, run\n"
            f"    UPDATE_SNAPSHOTS=1 pytest tests/test_contract.py\n"
            f"and review the snapshot diff. Removing or renaming anything breaks existing clients.\n\n{diff}"
        )


def shape(value):
    """The STRUCTURE of a JSON value (keys and types), with the data thrown away."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [shape(value[0])] if value else ["<empty list>"]
    if value is None:
        return "null"
    return type(value).__name__


def openapi():
    app = create_app(make_settings(), pipeline=None, configure_logging=False)
    return app.openapi()


# ================================================================ snapshots
def test_openapi_spec_matches_the_committed_snapshot():
    check_snapshot("openapi.json", openapi())


def test_a_successful_response_has_the_committed_shape():
    client, _ = make_client()
    r = client.post(URL, json=make_request().model_dump(mode="json"), headers=AUTH)
    assert r.status_code == 200
    check_snapshot("response_shape_success.json", shape(r.json()))


def test_an_error_response_has_the_committed_shape():
    client, _ = make_client()
    r = client.post(URL, json={})  # no key: 401
    assert r.status_code == 401
    check_snapshot("response_shape_error.json", shape(r.json()))


# ================================================================ golden requests
def golden(name):
    return json.loads((SNAPSHOTS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["golden_request_minimal.json", "golden_request_full.json"])
def test_golden_requests_remain_valid(name):
    ResumeRequest.model_validate(golden(name))  # raises if a field was removed, renamed or made stricter


@pytest.mark.parametrize("name", ["golden_request_minimal.json", "golden_request_full.json"])
def test_golden_requests_are_accepted_over_http(name):
    from tests.test_scenarios import ScenarioLLM  # answers from each prompt's content, so it fits any profile

    llm = ScenarioLLM(
        {"candidate_level": "Mid-Level", "primary_domain": "Healthcare", "years_experience": 5},
        {"target_role": "Registered Nurse", "format_suggestions": [],
         "keywords": [{"keyword": "BLS", "importance": "high"}, {"keyword": "ACLS", "importance": "medium"},
                      {"keyword": "Epic", "importance": "low"}]},
        "Healthcare professional with 5+ years of experience in patient-centred care.",
    )
    client, _ = make_client(pipeline=ResumePipeline(LLMRouter([llm])))
    r = client.post(URL, json=golden(name), headers=AUTH)
    assert r.status_code == 200, r.text
    assert r.json()["contact"]["email"] == golden(name)["contact"]["email"]


def field_paths(model, prefix=""):
    """Every leaf field of a Pydantic model, like 'profile.experience[].end_date'."""
    paths = set()
    for fname, info in model.model_fields.items():
        ann = info.annotation
        for _ in range(3):  # unwrap Optional[...] / List[...]
            origin = typing.get_origin(ann)
            if origin is typing.Union:
                ann = next(a for a in typing.get_args(ann) if a is not type(None))
            elif origin in (list, typing.List):
                ann, fname = typing.get_args(ann)[0], fname + "[]"
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            paths |= field_paths(ann, f"{prefix}{fname}.")
        else:
            paths.add(f"{prefix}{fname}")
    return paths


def json_paths(value, prefix=""):
    paths = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, dict):
                paths |= json_paths(v, f"{prefix}{k}.")
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for item in v:
                    paths |= json_paths(item, f"{prefix}{k}[].")
            elif isinstance(v, list):
                paths.add(f"{prefix}{k}[]")
            else:
                paths.add(f"{prefix}{k}")
    return paths


def test_the_full_golden_request_uses_every_request_field():
    """Adding a request field forces someone to extend the full golden file too, so it keeps proving that
    old clients (who do not send the new field) still work, and new clients (who do) validate."""
    schema_fields = field_paths(ResumeRequest)
    golden_fields = json_paths(golden("golden_request_full.json"))
    # list-of-strings fields appear as 'x[]' in both views
    assert golden_fields == schema_fields, (schema_fields - golden_fields, golden_fields - schema_fields)


# ================================================================ explicit contract assertions
def test_documented_paths_are_exactly_the_public_api():
    assert set(openapi()["paths"]) == {"/v1/resume/generate", "/health", "/ready"}  # /metrics is internal


def test_the_generate_endpoint_documents_every_error_with_the_standard_error_model():
    op = openapi()["paths"]["/v1/resume/generate"]["post"]
    assert set(op["responses"]) == {"200", "400", "401", "413", "422", "429", "502", "503", "504"}
    for status, response in op["responses"].items():
        if status != "200":
            ref = response["content"]["application/json"]["schema"]["$ref"]
            assert ref.endswith("/ErrorResponse"), (status, ref)


def test_the_api_key_is_declared_as_a_security_scheme_and_required():
    spec = openapi()
    scheme = spec["components"]["securitySchemes"]["APIKeyHeader"]
    assert scheme == {"type": "apiKey", "in": "header", "name": "X-API-Key",
                      "description": "Your API key. Send it in the X-API-Key header."}
    assert {"APIKeyHeader": []} in spec["paths"]["/v1/resume/generate"]["post"]["security"]
    for open_path in ("/health", "/ready"):  # probes need no key
        assert "security" not in spec["paths"][open_path]["get"]


def test_the_endpoint_is_versioned_so_breaking_changes_can_ship_as_v2():
    assert all(p.startswith("/v1/") or p in {"/health", "/ready"} for p in openapi()["paths"])


def test_assignment_contract_agent_outputs_keep_their_documented_fields():
    """The assignment's own examples. If these fields disappear, the project no longer meets the brief."""
    assert {"candidate_level", "primary_domain", "years_experience"} <= set(ProfileAnalysis.model_fields)
    assert {"missing_keywords", "ats_score"} <= set(ATSResult.model_fields)
    schema = openapi()["components"]["schemas"]["ResumeResponse"]["properties"]
    for field in ("analysis", "ats", "resume", "review"):  # one block per agent, per the architecture
        assert field in schema
    assert {"request_id", "status", "meta", "contact", "compliance", "warnings"} <= set(schema)


def test_every_response_carries_the_documented_headers_even_errors():
    client, _ = make_client()
    for response in (client.get("/health"), client.post(URL, json={}), client.get("/nope")):
        for header in ("X-Request-ID", "Cache-Control", "X-Content-Type-Options", "Referrer-Policy"):
            assert header in response.headers, (response.status_code, header)
