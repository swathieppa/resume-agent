"""Agent 2: ATS keyword analysis.

The LLM decides WHICH keywords matter (needs language understanding).
CODE decides which of them the profile contains and computes the score, so the
number is explainable and repeatable instead of a guess.
"""
import json
import re
import unicodedata
from typing import List, Tuple

from app.agents.base import BaseAgent, untrusted_block
from app.agents.context import PipelineContext
from app.core.security import iter_strings
from app.schemas.agents import ATSKeywordPlan, ATSResult, KeywordTarget

WEIGHTS = {"high": 3, "medium": 2, "low": 1}


def _fold(text: str) -> str:
    """Lowercase and strip accents, so 'Análisis', 'analisis' and a decomposed 'á' all compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def keyword_present(keyword: str, text: str) -> bool:
    """Literal, ATS-style match: case- and accent-insensitive, whole-term, flexible separators.

    'Power BI' matches 'power bi', 'PowerBI', 'power-bi'.
    'R' does NOT match inside 'React'; 'SQL' does NOT match inside 'PostgreSQL'
    (real ATS filters are literal too, so 'Scheduling' does not match 'scheduled':
    that is what aliases are for).
    Boundaries are UNICODE-aware: '[^\\W_]' is any letter or digit in any script, so 'Excel' is not
    found inside 'Excelente', and accented text is handled like plain text.
    """
    words = re.split(r"[\s\-_]+", _fold(keyword).strip())
    flexible = r"[\s\-_]*".join(re.escape(w) for w in words if w)
    if not flexible:
        return False
    pattern = rf"(?<![^\W_]){flexible}(?![^\W_])"
    return re.search(pattern, _fold(text)) is not None


def dedupe(keywords: List[KeywordTarget]) -> List[KeywordTarget]:
    """Drop repeated keywords (case/spacing-insensitive). Keep the highest importance
    and the union of aliases."""
    best: dict = {}
    order: List[str] = []
    for k in keywords:
        key = re.sub(r"[\s\-_]+", "", k.keyword.lower())
        if key not in best:
            best[key] = k.model_copy(deep=True)
            order.append(key)
        else:
            kept = best[key]
            if WEIGHTS[k.importance] > WEIGHTS[kept.importance]:
                kept.importance = k.importance
            for alias in k.aliases:
                if alias.lower() not in {a.lower() for a in kept.aliases}:
                    kept.aliases.append(alias)
    return [best[key] for key in order]


def is_covered(target: KeywordTarget, text: str) -> bool:
    """The keyword itself OR any of its aliases appears in the text."""
    return any(keyword_present(term, text) for term in [target.keyword, *target.aliases])


def score_keywords(keywords: List[KeywordTarget], text: str) -> Tuple[int, List[str], List[str]]:
    """Returns (score 0-100, matched keywords, missing keywords). Weighted by importance."""
    matched, missing = [], []
    got = total = 0
    for k in keywords:
        weight = WEIGHTS[k.importance]
        total += weight
        if is_covered(k, text):
            got += weight
            matched.append(k.keyword)
        else:
            missing.append(k.keyword)
    # Round half UP (62.5 -> 63). Python's round() rounds half to even (62.5 -> 62),
    # which would surprise anyone checking the score by hand.
    score = int(100 * got / total + 0.5) if total else 0
    return score, matched, missing


class ATSOptimizerAgent(BaseAgent):
    name = "ats_optimizer"
    output_schema = ATSKeywordPlan  # what the LLM returns; postprocess() builds the ATSResult

    def build_user_prompt(self, ctx: PipelineContext) -> str:
        if ctx.analysis is None:
            raise RuntimeError("ATSOptimizerAgent needs ctx.analysis (run the Profile Analyzer first)")
        parts = [
            "Build the ATS keyword plan for the target below.",
            f"Target role given by the candidate: {ctx.target_role or 'not provided'}",
            "Profile analysis (trusted, produced by an earlier step):\n"
            + json.dumps(ctx.analysis.model_dump(), indent=2),
        ]
        if ctx.job_description:
            parts.append(untrusted_block("job_description", ctx.job_description))
        else:
            parts.append("No job description was provided. Infer the role from the target role or the profile.")
        parts.append(untrusted_block("candidate_data", ctx.profile))
        return "\n\n".join(parts)

    def postprocess(self, ctx: PipelineContext, data: ATSKeywordPlan) -> ATSResult:  # type: ignore[override]
        keywords = dedupe(data.keywords)
        profile_text = "\n".join(iter_strings(ctx.profile))
        score, matched, missing = score_keywords(keywords, profile_text)
        return ATSResult(
            ats_score=score,
            missing_keywords=missing,
            matched_keywords=matched,
            format_suggestions=data.format_suggestions,
            target_role=data.target_role,
        )
