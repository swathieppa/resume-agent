import pytest
from pydantic import ValidationError

from app.schemas.agents import ATSResult, ProfileAnalysis, ReviewResult
from app.schemas.request import ResumeRequest


def valid_request(**overrides):
    data = {
        "contact": {"full_name": "Jane Doe", "email": "jane@example.com"},
        "profile": {
            "skills": ["SQL", "Python"],
            "experience": [
                {"job_title": "Data Analyst", "company": "Acme", "start_date": "Jan 2020"}
            ],
        },
    }
    data.update(overrides)
    return data


# ---- request ----
def test_minimal_valid_request():
    req = ResumeRequest(**valid_request())
    assert req.job_description is None
    assert req.profile.experience[0].end_date is None  # None means "current job"


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        ResumeRequest(**valid_request(surprise="x"))


def test_bad_email_rejected():
    bad = valid_request(contact={"full_name": "Jane", "email": "not-an-email"})
    with pytest.raises(ValidationError):
        ResumeRequest(**bad)


def test_oversized_job_description_rejected():
    with pytest.raises(ValidationError):
        ResumeRequest(**valid_request(job_description="x" * 10001))


def test_too_many_skills_rejected():
    big = valid_request(profile={"skills": [f"s{i}" for i in range(101)]})
    with pytest.raises(ValidationError):
        ResumeRequest(**big)


def test_whitespace_is_stripped():
    req = ResumeRequest(**valid_request(contact={"full_name": "  Jane  ", "email": "j@x.com"}))
    assert req.contact.full_name == "Jane"


# ---- agent outputs (these guard against bad LLM output) ----
def test_assignment_example_for_profile_analyzer_validates():
    a = ProfileAnalysis(
        candidate_level="Mid-Level", primary_domain="Data Analytics", years_experience=5
    )
    assert a.years_experience == 5


def test_invalid_candidate_level_rejected():
    with pytest.raises(ValidationError):
        ProfileAnalysis(candidate_level="Wizard", primary_domain="X", years_experience=1)


@pytest.mark.parametrize(
    "level,years",
    [("Entry-Level", 5.5), ("Mid-Level", 0), ("Mid-Level", 15), ("Senior", 2), ("Lead/Executive", 3)],
)
def test_level_contradicting_years_is_rejected(level, years):
    with pytest.raises(ValidationError):
        ProfileAnalysis(candidate_level=level, primary_domain="X", years_experience=years)


@pytest.mark.parametrize(
    "level,years",
    [("Entry-Level", 0), ("Entry-Level", 3), ("Mid-Level", 1), ("Mid-Level", 5.5), ("Senior", 4),
     ("Senior", 20), ("Lead/Executive", 5)],
)
def test_plausible_level_and_years_accepted(level, years):
    ProfileAnalysis(candidate_level=level, primary_domain="X", years_experience=years)


def test_assignment_example_for_ats_validates():
    r = ATSResult(ats_score=78, missing_keywords=["Power BI", "SQL"], target_role="Data Analyst")
    assert r.ats_score == 78


@pytest.mark.parametrize("score", [-1, 101])
def test_ats_score_out_of_range_rejected(score):
    with pytest.raises(ValidationError):
        ATSResult(ats_score=score, target_role="X")


def test_llm_extra_keys_are_tolerated():
    r = ATSResult(ats_score=50, target_role="X", some_extra_key="ignored")
    assert not hasattr(r, "some_extra_key")


def test_review_result_requires_all_scores():
    with pytest.raises(ValidationError):
        ReviewResult(passed=True, scores={"grammar": 90})
