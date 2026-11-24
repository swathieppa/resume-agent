"""A simulated LLM for load tests and demos: realistic latency, jitter and failures, no network.

It answers each agent from the CONTENT of the prompt (like a tiny, honest model): the writer only
uses the candidate's own sentences, so every safety check in the pipeline passes. Not for production.
"""
import json
import random
import re
import time

from app.core.errors import LLMUnavailableError
from app.llm.base import Completion, LLMClient


class SimulatedLLM(LLMClient):
    def __init__(self, name: str = "simulated", latency_ms: float = 200, jitter: float = 0.3,
                 fail_rate: float = 0.0, seed: int | None = None):
        self.name = name
        self._latency = latency_ms / 1000
        self._jitter = jitter
        self._fail_rate = fail_rate
        self._rng = random.Random(seed)

    def _complete(self, system, prompt, json_schema, timeout_factor=1.0):
        time.sleep(self._latency * (1 + self._rng.uniform(-self._jitter, self._jitter)))
        if self._rng.random() < self._fail_rate:
            raise LLMUnavailableError("simulated provider failure")
        m = re.search(r"<candidate_data>\n(.*?)\n</candidate_data>", prompt, re.DOTALL)
        c = json.loads(m.group(1)) if m else {}

        if "senior technical recruiter" in system:
            reply = {"candidate_level": "Mid-Level", "primary_domain": "Data Analytics", "years_experience": 5}
        elif "Applicant Tracking Systems" in system:
            reply = {"target_role": "Data Analyst", "format_suggestions": ["Use standard section headings"],
                     "keywords": [{"keyword": "SQL", "importance": "high"},
                                  {"keyword": "Tableau", "importance": "medium"},
                                  {"keyword": "Power BI", "importance": "low"}]}
        elif "professional resume writer" in system:
            reply = {
                "summary": "Data analyst with 5+ years of experience building SQL and Tableau reporting.",
                "experience": [{"index": e["index"], "bullets": [s.strip() for s in re.split(r"(?<=\.)\s+", e.get("description", "")) if s.strip()]}
                               for e in c.get("experience", [])],
                "skills": c.get("skills", []),
                "projects": [{"index": p["index"], "description": p.get("description", "")} for p in c.get("projects", [])],
            }
        elif "meticulous resume editor" in system:
            reply = {"passed": True, "issues": [],
                     "scores": {"grammar": 90, "consistency": 90, "formatting": 90, "professionalism": 90}}
        else:
            raise AssertionError("unrecognised agent prompt")
        return Completion(json.dumps(reply), self.name)
