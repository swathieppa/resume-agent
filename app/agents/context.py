"""The shared 'order ticket' that travels through the pipeline.

Each agent READS from it and returns its result; the orchestrator STORES the
result back on it. Agents never call each other.
"""
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from app.schemas.agents import ATSResult, ProfileAnalysis, ResumeDraft, ReviewResult


@dataclass
class PipelineContext:
    request_id: str
    profile: dict  # career data with PII ALREADY MASKED (never the contact block)
    job_description: Optional[str] = None  # masked
    target_role: Optional[str] = None
    today: date = field(default_factory=date.today)  # lets the LLM compute "Present" dates

    # Filled in by the orchestrator as agents finish:
    analysis: Optional[ProfileAnalysis] = None
    ats: Optional[ATSResult] = None
    draft: Optional[ResumeDraft] = None
    review: Optional[ReviewResult] = None

    llm_calls: int = 0  # running total, reported in the response meta
