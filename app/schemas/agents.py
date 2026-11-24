"""The output contract of each of the four agents.

The LLM must return JSON matching these shapes. If it doesn't, validation
fails and the agent retries. Models sometimes add extra keys, so (unlike the
request) we do NOT forbid extras here.
"""
from typing import Annotated, List, Literal

from pydantic import BaseModel, Field, model_validator

# ---------- 1. Profile Analyzer ----------


class ProfileAnalysis(BaseModel):
    candidate_level: Literal["Entry-Level", "Mid-Level", "Senior", "Lead/Executive"]
    primary_domain: str = Field(..., min_length=1, max_length=100)
    years_experience: float = Field(..., ge=0, le=60)
    strengths: List[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _level_must_not_contradict_years(self) -> "ProfileAnalysis":
        """Catch OBVIOUS contradictions only. Level is partly judgment (scope, leadership),
        so the bands are deliberately wide. A failure here triggers a retry with feedback."""
        y, level = self.years_experience, self.candidate_level
        if level == "Entry-Level" and y > 3:
            raise ValueError(f"candidate_level 'Entry-Level' contradicts years_experience={y} (max 3)")
        if level == "Mid-Level" and not (1 <= y <= 10):
            raise ValueError(f"candidate_level 'Mid-Level' contradicts years_experience={y} (expected 1-10)")
        if level == "Senior" and y < 4:
            raise ValueError(f"candidate_level 'Senior' contradicts years_experience={y} (min 4)")
        if level == "Lead/Executive" and y < 5:
            raise ValueError(f"candidate_level 'Lead/Executive' contradicts years_experience={y} (min 5)")
        return self


# ---------- 2. ATS Optimizer ----------


class KeywordTarget(BaseModel):
    keyword: str = Field(..., min_length=1, max_length=40)  # a term, not a sentence
    importance: Literal["high", "medium", "low"] = "medium"
    # Other literal terms that would prove the same requirement, e.g.
    # "Data Visualization" -> ["Tableau", "dashboards"]. Code accepts any alias as a match.
    aliases: List[Annotated[str, Field(min_length=1, max_length=40)]] = Field(
        default_factory=list, max_length=6
    )


class ATSKeywordPlan(BaseModel):
    """What the LLM returns. Code turns it into an ATSResult (score is computed, not guessed)."""

    target_role: str = Field(..., min_length=1, max_length=100)
    keywords: List[KeywordTarget] = Field(..., min_length=3, max_length=30)
    format_suggestions: List[str] = Field(default_factory=list, max_length=10)


class ATSResult(BaseModel):
    ats_score: int = Field(..., ge=0, le=100)
    missing_keywords: List[str] = Field(default_factory=list, max_length=30)
    matched_keywords: List[str] = Field(default_factory=list, max_length=50)
    format_suggestions: List[str] = Field(default_factory=list, max_length=10)
    target_role: str = Field(..., min_length=1, max_length=100)


# ---------- 3. Resume Writer ----------


class ResumeExperience(BaseModel):
    job_title: str
    company: str
    start_date: str
    end_date: str = "Present"
    bullets: List[str] = Field(default_factory=list, max_length=8)


class ResumeProject(BaseModel):
    name: str
    description: str


class ExperienceBullets(BaseModel):
    """Bullets for profile.experience[index]. The LLM never writes titles/companies/dates."""

    index: int = Field(..., ge=0)
    bullets: List[str] = Field(default_factory=list, max_length=6)


class ProjectBlurb(BaseModel):
    index: int = Field(..., ge=0)
    description: str = Field(..., max_length=600)


class ResumeContent(BaseModel):
    """What the Writer LLM returns: ONLY the creative parts. Code assembles the ResumeDraft."""

    summary: str = Field(..., min_length=20, max_length=1000)
    experience: List[ExperienceBullets] = Field(default_factory=list, max_length=20)
    skills: List[str] = Field(default_factory=list, max_length=60)
    projects: List[ProjectBlurb] = Field(default_factory=list, max_length=20)


class ResumeDraft(BaseModel):
    summary: str = Field(..., min_length=20, max_length=1000)
    experience: List[ResumeExperience] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list, max_length=50)
    projects: List[ResumeProject] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)


# ---------- 4. Reviewer ----------

ReviewCategory = Literal["grammar", "consistency", "formatting", "professionalism"]


class ReviewIssue(BaseModel):
    category: ReviewCategory
    severity: Literal["low", "medium", "high"]
    description: str
    suggestion: str = ""


class ReviewScores(BaseModel):
    grammar: int = Field(..., ge=0, le=100)
    consistency: int = Field(..., ge=0, le=100)
    formatting: int = Field(..., ge=0, le=100)
    professionalism: int = Field(..., ge=0, le=100)


class ReviewResult(BaseModel):
    passed: bool
    scores: ReviewScores
    issues: List[ReviewIssue] = Field(default_factory=list, max_length=30)
