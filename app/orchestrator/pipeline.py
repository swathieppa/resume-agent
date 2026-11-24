"""The orchestrator: runs one resume request through the whole pipeline.

It is plain Python on purpose (no AI deciding the flow): predictable, free, debuggable.

    injection scan -> mask PII -> Analyzer -> ATS -> Writer -> Reviewer
        -> (one optional revision) -> restore PII -> compliance check -> response
"""
import time
from typing import Callable, List, Tuple, TypeVar

from pydantic import BaseModel, ValidationError

from app.agents.ats_optimizer import ATSOptimizerAgent
from app.agents.base import BaseAgent
from app.agents.context import PipelineContext
from app.agents.profile_analyzer import ProfileAnalyzerAgent
from app.agents.resume_writer import ResumeWriterAgent
from app.agents.reviewer import ReviewerAgent
from app.config import Settings
from app.core.errors import (
    AppError,
    OutputRejectedError,
    RequestTimeoutError,
    ResponseAssemblyError,
)
from app.core.logging import get_logger, request_id_var
from app.core.metrics import get_metrics
from app.core.pii import NEVER_RESTORE, PIIMasker
from app.core.security import check_output_compliance, ensure_no_injection
from app.llm.base import LLMClient
from app.schemas.request import ResumeRequest
from app.schemas.response import ResponseMeta, ResumeResponse

log = get_logger(__name__)

# Don't START a revision (a Writer call plus a Reviewer call) with less time than this left.
REVISION_MIN_REMAINING_SECONDS = 60

_SENSITIVE_NAMES = {"SSN": "social security number", "CARD": "payment card number", "DOB": "date of birth"}

M = TypeVar("M", bound=BaseModel)


class ResumePipeline:
    def __init__(
        self,
        llm: LLMClient,
        deadline_seconds: int = 180,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._llm = llm
        self._analyzer = ProfileAnalyzerAgent(llm)
        self._ats = ATSOptimizerAgent(llm)
        self._writer = ResumeWriterAgent(llm)
        self._reviewer = ReviewerAgent(llm)
        self._deadline = deadline_seconds
        self._clock = clock  # injectable so tests can fake the passage of time

    # ------------------------------------------------------------------ public
    def provider_status(self) -> dict:
        """e.g. {"gemini": "open", "ollama": "closed"}: shown by /ready for operators."""
        return self._llm.circuit_states()

    def run(self, request: ResumeRequest, request_id: str) -> ResumeResponse:
        token = request_id_var.set(request_id)  # tags every log line of this request
        start = self._clock()
        try:
            return self._run(request, request_id, start)
        except Exception as exc:  # noqa: BLE001 - record, then re-raise unchanged
            get_metrics().pipeline_finished(
                "error", self._clock() - start, getattr(exc, "failed_stage", None)
            )
            raise
        finally:
            request_id_var.reset(token)

    # ------------------------------------------------------------------ the flow
    def _run(self, request: ResumeRequest, request_id: str, start: float) -> ResumeResponse:
        log.info("pipeline_started")

        # 1. Security guard: reject injection BEFORE spending any LLM calls.
        ensure_no_injection(request.model_dump())

        # 2. Mask PII. The contact block is never put in the context at all.
        masker = PIIMasker()
        ctx = PipelineContext(
            request_id=request_id,
            profile=masker.mask_data(request.profile.model_dump()),
            job_description=masker.mask(request.job_description) if request.job_description else None,
            target_role=masker.mask(request.target_role) if request.target_role else None,
        )

        warnings: List[str] = []
        sensitive = [_SENSITIVE_NAMES[k] for k in sorted(masker.summary()) if k in NEVER_RESTORE]
        if sensitive:  # e.g. an SSN pasted into a job description: masked, and deliberately NOT restored
            warnings.append(
                f"Sensitive data ({', '.join(sensitive)}) was found in your profile. It was removed "
                "before processing and is not included in the resume; resumes should not contain it."
            )

        # 3. The four required stages. Any failure here fails the request.
        ctx.analysis = self._stage(start, self._analyzer, ctx)
        ctx.ats = self._stage(start, self._ats, ctx)
        ctx.draft = self._stage(start, self._writer, ctx)
        ctx.review = self._stage(start, self._reviewer, ctx)

        # 4. One optional revision pass; failure here degrades gracefully.
        revision_applied, revision_warnings = self._maybe_revise(start, ctx)
        warnings.extend(revision_warnings)

        # 5. Restore PII in everything the client will see, then run the safety check.
        analysis = self._restore(masker, ctx.analysis)
        ats = self._restore(masker, ctx.ats)
        resume = self._restore(masker, ctx.draft)
        review = self._restore(masker, ctx.review)

        compliance = check_output_compliance(
            {"analysis": analysis.model_dump(), "ats": ats.model_dump(), "resume": resume.model_dump()}
        )
        if compliance.blocking:
            log.error("output_blocked", extra={"reasons": compliance.reasons})
            raise OutputRejectedError(
                "The generated content was withheld by the output safety check.",
                failed_stage="compliance",
            )

        for job in resume.experience:
            if not job.bullets:
                warnings.append(
                    f"The role '{job.job_title}' at '{job.company}' has no description, "
                    "so no bullet points could be written. Add details for a stronger resume."
                )

        duration_ms = int((self._clock() - start) * 1000)
        status = "success" if review.passed and compliance.compliant else "needs_attention"
        response = ResumeResponse(
            request_id=request_id,
            status=status,
            analysis=analysis,
            ats=ats,
            contact=request.contact,  # never went through the LLM
            resume=resume,
            review=review,
            compliance=compliance,
            warnings=warnings,
            meta=ResponseMeta(
                duration_ms=duration_ms,
                llm_calls=ctx.llm_calls,
                pii_masked=masker.masked_anything,
                revision_applied=revision_applied,
            ),
        )
        metrics = get_metrics()
        metrics.pipeline_finished(status, duration_ms / 1000)
        metrics.ats_score(ats.ats_score)
        metrics.pii_masked(masker.summary())  # counts by type only, never values
        if revision_applied:
            metrics.revision_applied()
        log.info(
            "pipeline_completed",
            extra={
                "status": status,
                "duration_ms": duration_ms,
                "llm_calls": ctx.llm_calls,
                "revision_applied": revision_applied,
                "ats_score": ats.ats_score,
                "pii_masked_counts": masker.summary(),  # counts only, never values
            },
        )
        return response

    # ------------------------------------------------------------------ helpers
    def _check_deadline(self, start: float, stage: str) -> None:
        elapsed = self._clock() - start
        if elapsed > self._deadline:
            raise RequestTimeoutError(
                f"The request exceeded its {self._deadline}s time budget before '{stage}'.",
                failed_stage=stage,
            )

    def _stage(self, start: float, agent: BaseAgent, ctx: PipelineContext):
        self._check_deadline(start, agent.name)
        return agent.run(ctx)

    def _maybe_revise(self, start: float, ctx: PipelineContext) -> Tuple[bool, List[str]]:
        """If the Reviewer failed the draft, give the Writer ONE chance to fix it.

        On any failure we keep the original draft and review (still a usable result).
        """
        assert ctx.review is not None and ctx.draft is not None
        if ctx.review.passed:
            return False, []

        remaining = self._deadline - (self._clock() - start)
        if remaining < REVISION_MIN_REMAINING_SECONDS:
            log.warning("revision_skipped", extra={"reason": "time_budget", "remaining_s": int(remaining)})
            return False, ["Automatic revision was skipped because the time budget was nearly used up."]

        original_draft, original_review = ctx.draft, ctx.review
        try:
            new_draft = self._writer.run(ctx)  # sees ctx.draft + ctx.review -> revision prompt
            ctx.draft = new_draft
            self._check_deadline(start, self._reviewer.name)
            new_review = self._reviewer.run(ctx)  # reviews the NEW draft
        except AppError as exc:
            ctx.draft, ctx.review = original_draft, original_review
            log.warning("revision_failed", extra={"failed_stage": exc.failed_stage, "error_code": exc.code})
            return False, ["Automatic revision failed, so the first draft is returned with its review."]

        ctx.review = new_review
        return True, []

    @staticmethod
    def _restore(masker: PIIMasker, model: M) -> M:
        """Put real values back into a model's text fields (re-validating the result)."""
        try:
            return type(model).model_validate(masker.restore_data(model.model_dump()))
        except ValidationError as exc:
            raise ResponseAssemblyError("The final response could not be assembled.") from exc


def build_pipeline(settings: Settings) -> ResumePipeline:
    """Wire the real LLM providers (Gemini, then Ollama) into a pipeline."""
    from app.llm.router import build_llm_client

    return ResumePipeline(build_llm_client(settings), deadline_seconds=settings.request_deadline_seconds)
