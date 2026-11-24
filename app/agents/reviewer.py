"""Agent 4: reviews the drafted resume.

Hybrid design:
  * LLM  -> grammar, tone, wording consistency, claims unsupported by the source data.
  * CODE -> mechanical "lint" rules (exact, free, repeatable).
  * CODE -> the final `passed` decision. The model's own `passed` flag is ignored,
            so text hidden in a resume cannot talk the reviewer into approving it.

Pass rule: no HIGH-severity issue AND every category score >= MIN_SCORE.
"""
import re
from typing import Dict, List, Tuple

from app.agents.base import BaseAgent, untrusted_block
from app.agents.context import PipelineContext
from app.llm.base import OutputCheckError
from app.schemas.agents import ResumeDraft, ReviewIssue, ReviewResult, ReviewScores

MIN_SCORE = 70
EXPLAIN_BELOW = 80  # a score under this must be explained by at least one issue
MIN_DESCRIPTION_CHARS = 25  # shorter than this is just a location label, not an explanation
PENALTY = {"low": 5, "medium": 10, "high": 20}  # score points removed per lint issue

# "I led ...", "I've ..." (case-sensitive on purpose: "Phase I support" must not match)
_FIRST_PERSON_I = re.compile(r"(?:^|[.!?;,]\s+)I(?:\s+[a-z]|['’](?:m|ve|ll|d)\b)")
_FIRST_PERSON_OTHERS = re.compile(r"\b(?:my|me|myself|we|our|ours)\b", re.IGNORECASE)
_DECORATION = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]|\*\*|^\s*#|^\s*[•\-\*]\s")


# ---------------------------------------------------------------- lint (code)
def _texts(draft: ResumeDraft) -> List[Tuple[str, str]]:
    """(location label, text) for every piece of generated prose."""
    out = [("summary", draft.summary)]
    for i, job in enumerate(draft.experience):
        out += [(f"experience[{i}] bullet {j + 1}", b) for j, b in enumerate(job.bullets)]
    out += [(f"projects[{i}] description", p.description) for i, p in enumerate(draft.projects)]
    return out


def _has_first_person(text: str) -> bool:
    return bool(_FIRST_PERSON_I.search(text) or _FIRST_PERSON_OTHERS.search(text))


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def lint_draft(draft: ResumeDraft) -> List[ReviewIssue]:
    issues: List[ReviewIssue] = []

    def add(category, severity, description, suggestion=""):
        issues.append(ReviewIssue(category=category, severity=severity,
                                  description=description, suggestion=suggestion))

    for label, text in _texts(draft):
        if _has_first_person(text):
            add("professionalism", "medium", f"{label}: uses first-person wording.",
                "Rewrite in an implied third-person voice without I/my/we/our.")
        if _DECORATION.search(text):
            add("formatting", "medium", f"{label}: contains emoji or markdown/bullet characters.",
                "Use plain text only; bullets are added by the resume template.")

    bullets: List[Tuple[str, str]] = [
        (f"experience[{i}] bullet {j + 1}", b)
        for i, job in enumerate(draft.experience) for j, b in enumerate(job.bullets)
    ]
    for label, b in bullets:
        if len(b) > 300:
            add("formatting", "low", f"{label}: is very long ({len(b)} characters).",
                "Split into shorter bullets or tighten the wording.")
        elif len(b.strip()) < 15:
            add("formatting", "low", f"{label}: is too short to be meaningful.", "Expand or remove it.")
        if b.strip() and b.strip()[0].isalpha() and b.strip()[0].islower():
            add("formatting", "low", f"{label}: does not start with a capital letter.", "Capitalize it.")

    with_period = [b for _, b in bullets if b.strip().endswith(".")]
    if with_period and len(with_period) != len(bullets):
        add("consistency", "medium", "Bullets are inconsistent: some end with a period and some do not.",
            "End all bullets the same way.")

    seen: Dict[str, str] = {}
    for label, b in bullets:
        key = _norm(b)
        if key and key in seen:
            add("consistency", "medium", f"{label}: duplicates {seen[key]}.", "Remove or reword the duplicate.")
        seen.setdefault(key, label)

    if len(re.findall(r"[.!?](?:\s|$)", draft.summary)) > 5:
        add("formatting", "medium", "Summary is longer than 5 sentences.", "Tighten it to 2-4 sentences.")

    for i, job in enumerate(draft.experience):
        if not job.bullets:
            add("formatting", "low",
                f"experience[{i}] ('{job.job_title}' at '{job.company}') has no bullet points; "
                "the candidate provided no description for this role.",
                "Ask the candidate to add details about this role.")

    if not draft.skills:
        add("formatting", "medium", "The resume has no skills section.", "Add the candidate's key skills.")
    return issues


# ---------------------------------------------------------------- the agent
class ReviewerAgent(BaseAgent):
    name = "reviewer"
    output_schema = ReviewResult  # the LLM fills this in; postprocess() makes the final call

    def build_user_prompt(self, ctx: PipelineContext) -> str:
        if ctx.draft is None:
            raise RuntimeError("ReviewerAgent needs ctx.draft (run the Resume Writer first)")
        target = ctx.ats.target_role if ctx.ats else (ctx.target_role or "not provided")
        return "\n\n".join(
            [
                f"Review the resume draft below. Target role: {target}",
                untrusted_block("resume_draft", ctx.draft.model_dump()),
                untrusted_block("candidate_data", ctx.profile),
            ]
        )

    def check(self, ctx: PipelineContext, data: ReviewResult) -> None:  # type: ignore[override]
        vague = [i.description for i in data.issues if len(i.description.strip()) < MIN_DESCRIPTION_CHARS]
        if vague:
            raise OutputCheckError(
                f"{len(vague)} issue description(s) are too short to be useful (e.g. {vague[0]!r}). "
                "Each description must say WHAT is wrong and WHERE, in one sentence."
            )
        lowest = min(data.scores.model_dump().values())
        if lowest < EXPLAIN_BELOW and not data.issues:
            raise OutputCheckError(
                f"a category score is {lowest} (below {EXPLAIN_BELOW}) but no issues are listed. "
                "List the specific issues that justify each score below 80, with locations."
            )

    def postprocess(self, ctx: PipelineContext, data: ReviewResult) -> ReviewResult:  # type: ignore[override]
        assert ctx.draft is not None
        lint = lint_draft(ctx.draft)

        # Lint findings lower the matching category score (deterministic).
        scores = data.scores.model_dump()
        for issue in lint:
            scores[issue.category] = max(0, scores[issue.category] - PENALTY[issue.severity])

        issues = (lint + data.issues)[:30]
        passed = (not any(i.severity == "high" for i in issues)) and min(scores.values()) >= MIN_SCORE
        return ReviewResult(passed=passed, scores=ReviewScores(**scores), issues=issues)
