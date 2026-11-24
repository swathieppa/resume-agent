"""What we send back to the client."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from app.core.security import ComplianceResult
from app.schemas.agents import ATSResult, ProfileAnalysis, ResumeDraft, ReviewResult
from app.schemas.request import ContactInfo


class ResponseMeta(BaseModel):
    duration_ms: int
    llm_calls: int
    pii_masked: bool
    revision_applied: bool  # True if the Reviewer sent the draft back once


class ResumeResponse(BaseModel):
    request_id: str
    # "success": reviewer passed. "needs_attention": resume returned, but the
    # reviewer still reports issues after the single allowed revision.
    status: Literal["success", "needs_attention"]
    analysis: ProfileAnalysis
    ats: ATSResult
    contact: ContactInfo  # re-attached after the LLM stages; never sent to the LLM
    resume: ResumeDraft
    review: ReviewResult
    compliance: ComplianceResult  # result of the final output safety check
    warnings: List[str] = Field(default_factory=list)  # human-readable notes for the user
    meta: ResponseMeta


class ErrorDetail(BaseModel):
    code: str  # machine-readable, e.g. "llm_unavailable"
    message: str  # safe to show a client: no stack traces, no secrets


class ErrorResponse(BaseModel):
    request_id: str
    error: ErrorDetail
    failed_stage: Optional[str] = None  # e.g. "ats_optimizer"
