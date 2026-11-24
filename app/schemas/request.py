"""What the client sends us.

Design notes:
  * `extra="forbid"`: unknown fields are rejected, so typos don't pass silently.
  * Every string/list has a size limit: bounds the work a bad client can cause.
  * `ContactInfo` (PII) is separate from the career data. It is never put in an
    LLM prompt; it is re-attached to the final resume.
"""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ContactInfo(_Strict):
    full_name: str = Field(..., min_length=1, max_length=100)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    phone: Optional[str] = Field(default=None, max_length=30)
    location: Optional[str] = Field(default=None, max_length=100)
    links: List[str] = Field(default_factory=list, max_length=5)  # LinkedIn, GitHub, ...


class WorkExperience(_Strict):
    job_title: str = Field(..., min_length=1, max_length=100)
    company: str = Field(..., min_length=1, max_length=100)
    start_date: str = Field(..., max_length=30)  # e.g. "Jan 2020"
    end_date: Optional[str] = Field(default=None, max_length=30)  # None = current job
    description: str = Field(default="", max_length=3000)


class Project(_Strict):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(default="", max_length=2000)
    technologies: List[str] = Field(default_factory=list, max_length=30)


class Education(_Strict):
    degree: str = Field(..., min_length=1, max_length=150)
    institution: str = Field(..., min_length=1, max_length=150)
    graduation_year: Optional[int] = Field(default=None, ge=1950, le=2100)


class Profile(_Strict):
    """The career data the agents are allowed to see."""

    skills: List[str] = Field(default_factory=list, max_length=100)
    experience: List[WorkExperience] = Field(default_factory=list, max_length=20)
    projects: List[Project] = Field(default_factory=list, max_length=20)
    education: List[Education] = Field(default_factory=list, max_length=10)
    certifications: List[str] = Field(default_factory=list, max_length=20)


class ResumeRequest(_Strict):
    contact: ContactInfo
    profile: Profile
    # Optional: any job description or target role. Free text, any kind of job.
    job_description: Optional[str] = Field(default=None, max_length=10000)
    target_role: Optional[str] = Field(default=None, max_length=100)
