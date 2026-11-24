"""Agent 3: writes the resume content.

Anti-fabrication design:
  * The LLM writes only the creative parts (summary, bullets, skills, project text),
    keyed by INDEX. Titles, companies, dates, education and certifications are copied
    from the real profile by code, so they cannot be invented.
  * Numbers in the generated text must already exist in the candidate's data.
  * Skills that appear nowhere in the profile are dropped.
"""
import json
import math
import re
from typing import Any, Dict, List, Set

from app.agents.ats_optimizer import keyword_present
from app.agents.base import BaseAgent, untrusted_block
from app.agents.context import PipelineContext
from app.core.logging import get_logger
from app.core.security import iter_strings
from app.llm.base import OutputCheckError
from app.schemas.agents import (
    ProfileAnalysis,
    ResumeContent,
    ResumeDraft,
    ResumeExperience,
    ResumeProject,
)

log = get_logger(__name__)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


# ---------- number grounding ----------
def numbers_in(text: str) -> Set[str]:
    """Numeric tokens in text, normalized ('1,200' -> '1200', '40%' -> '40')."""
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def years_variants(analysis: ProfileAnalysis) -> Set[str]:
    """'5.5 years' may legitimately be written as 5, 6 or 5.5 ('5+ years')."""
    y = analysis.years_experience
    return {str(int(y)), str(math.ceil(y)), str(round(y)), f"{y:g}"}


def generated_texts(content: ResumeContent) -> List[str]:
    texts = [content.summary, *content.skills]
    for e in content.experience:
        texts.extend(e.bullets)
    texts.extend(p.description for p in content.projects)
    return texts


def ungrounded_numbers(content: ResumeContent, profile: Dict[str, Any], analysis: ProfileAnalysis) -> List[str]:
    allowed = numbers_in("\n".join(iter_strings(profile))) | years_variants(analysis)
    found: Set[str] = set()
    for text in generated_texts(content):
        found |= numbers_in(text)
    return sorted(found - allowed)


# ---------- assembling the final draft ----------
def format_education(item: Dict[str, Any]) -> str:
    text = f"{item.get('degree', '')}, {item.get('institution', '')}".strip(", ")
    if item.get("graduation_year"):
        text += f" ({item['graduation_year']})"
    return text


def assemble_draft(profile: Dict[str, Any], content: ResumeContent) -> ResumeDraft:
    """Facts come from `profile`; only creative text comes from `content`."""
    bullets_by_index = {e.index: e.bullets for e in content.experience}
    blurb_by_index = {p.index: p.description for p in content.projects}

    experience = []
    for i, job in enumerate(profile.get("experience", [])):
        bullets = [b.strip() for b in bullets_by_index.get(i, []) if b.strip()]
        if not bullets and job.get("description"):
            bullets = [job["description"].strip()]  # fall back to the candidate's own words
        experience.append(
            ResumeExperience(
                job_title=job["job_title"],
                company=job["company"],
                start_date=job["start_date"],
                end_date=job.get("end_date") or "Present",
                bullets=bullets,
            )
        )

    projects = [
        ResumeProject(
            name=proj["name"],
            description=(blurb_by_index.get(i) or proj.get("description") or "").strip(),
        )
        for i, proj in enumerate(profile.get("projects", []))
    ]

    profile_text = "\n".join(iter_strings(profile))
    skills = _dedupe_keep_order(s.strip() for s in content.skills if s.strip())
    grounded = [s for s in skills if keyword_present(s, profile_text)]
    if len(grounded) < len(skills):
        log.warning("writer_skills_dropped", extra={"dropped": len(skills) - len(grounded)})
    if not grounded:  # model gave nothing usable: use the candidate's own list
        grounded = _dedupe_keep_order(profile.get("skills", []))

    return ResumeDraft(
        summary=content.summary.strip(),
        experience=experience,
        skills=grounded[:50],
        projects=projects,
        education=[format_education(e) for e in profile.get("education", [])],
        certifications=list(profile.get("certifications", [])),
    )


def _dedupe_keep_order(items) -> List[str]:
    seen, out = set(), []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


# ---------- prompt views ----------
def indexed_profile_view(profile: Dict[str, Any]) -> Dict[str, Any]:
    """The profile with explicit indexes, so the model can refer to entries by number."""
    view = dict(profile)
    view["experience"] = [{"index": i, **job} for i, job in enumerate(profile.get("experience", []))]
    view["projects"] = [{"index": i, **p} for i, p in enumerate(profile.get("projects", []))]
    return view


def draft_view(draft: ResumeDraft) -> Dict[str, Any]:
    """The previous draft in the same shape the model must return (for revisions)."""
    return {
        "summary": draft.summary,
        "skills": draft.skills,
        "experience": [{"index": i, "bullets": e.bullets} for i, e in enumerate(draft.experience)],
        "projects": [{"index": i, "description": p.description} for i, p in enumerate(draft.projects)],
    }


class ResumeWriterAgent(BaseAgent):
    name = "resume_writer"
    output_schema = ResumeContent  # the LLM's part; postprocess() builds the ResumeDraft
    timeout_factor = 2.0  # long output: allow twice the normal time

    def build_user_prompt(self, ctx: PipelineContext) -> str:
        if ctx.analysis is None or ctx.ats is None:
            raise RuntimeError("ResumeWriterAgent needs ctx.analysis and ctx.ats")
        guidance = {
            "target_role": ctx.ats.target_role,
            "matched_keywords": ctx.ats.matched_keywords,
            "missing_keywords": ctx.ats.missing_keywords,
        }
        parts = [
            "Write the resume content for the candidate below.",
            "Profile analysis (trusted):\n" + json.dumps(ctx.analysis.model_dump(), indent=2),
            untrusted_block("ats_guidance", guidance),
        ]
        if ctx.job_description:
            parts.append(untrusted_block("job_description", ctx.job_description))
        parts.append(untrusted_block("candidate_data", indexed_profile_view(ctx.profile)))

        # Revision pass: the Reviewer found problems with the previous draft.
        if ctx.draft is not None and ctx.review is not None and not ctx.review.passed:
            parts.append(
                "REVISION REQUEST. A reviewer found problems in your previous draft. "
                "Return the complete corrected content, fixing every issue below and "
                "keeping everything that was already correct."
            )
            parts.append(untrusted_block("previous_draft", draft_view(ctx.draft)))
            parts.append(untrusted_block("reviewer_feedback", [i.model_dump() for i in ctx.review.issues]))
        return "\n\n".join(parts)

    def check(self, ctx: PipelineContext, data: ResumeContent) -> None:  # type: ignore[override]
        assert ctx.analysis is not None
        bad = ungrounded_numbers(data, ctx.profile, ctx.analysis)
        if bad:
            raise OutputCheckError(
                f"these numbers do not appear in the candidate data: {', '.join(bad)}. "
                "Never invent figures or metrics. Remove them or rewrite without numbers, "
                "using only figures present in the candidate data."
            )

    def postprocess(self, ctx: PipelineContext, data: ResumeContent) -> ResumeDraft:  # type: ignore[override]
        return assemble_draft(ctx.profile, data)
