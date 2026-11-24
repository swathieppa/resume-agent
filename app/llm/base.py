"""The LLM interface every provider implements, plus the SHARED logic that turns
"free text from a model" into "a validated Pydantic object".

Providers only implement `_complete()` (send text, get text back).
Everything else - schema-in-prompt, JSON parsing, validation, retry-with-feedback -
lives here once, so every provider (and the router and the fake) gets it for free.
"""
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.errors import LLMOutputError
from app.core.logging import get_logger
from app.core.metrics import get_metrics

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

MAX_STRUCTURED_ATTEMPTS = 2  # first try + one retry with error feedback


class OutputCheckError(ValueError):
    """Raised by an agent's own check when a reply is schema-valid but unacceptable
    (e.g. it invents facts). The message is sent back to the model as feedback."""


@dataclass
class Completion:
    """Raw reply from one provider call."""

    text: str
    provider: str


@dataclass
class StructuredResult:
    """A validated object plus facts the orchestrator needs for metrics."""

    data: BaseModel
    llm_calls: int
    provider: str


class LLMClient(ABC):
    name: str = "base"

    @abstractmethod
    def _complete(
        self, system: str, prompt: str, json_schema: dict, timeout_factor: float = 1.0
    ) -> Completion:
        """Send the prompt, return the model's reply text.

        `timeout_factor` scales the configured timeout (long outputs need longer).
        Must raise LLMUnavailableError if the provider can't be reached.
        """

    def circuit_states(self) -> dict:
        """Provider name -> circuit state. Plain clients have no breakers; the router does."""
        return {}

    # ---------- shared logic ----------
    def generate_structured(
        self,
        system: str,
        prompt: str,
        schema: Type[T],
        check: Optional[Callable[[T], None]] = None,
        timeout_factor: float = 1.0,
    ) -> StructuredResult:
        json_schema = schema.model_json_schema()
        full_system = (
            f"{system}\n\n"
            "Respond with ONLY one JSON object that matches this JSON schema. "
            "No markdown, no commentary.\n"
            f"{json.dumps(json_schema)}"
        )

        current_prompt = prompt
        calls = 0
        last_problem = ""
        for attempt in range(1, MAX_STRUCTURED_ATTEMPTS + 1):
            completion = self._complete(full_system, current_prompt, json_schema, timeout_factor)
            calls += 1
            try:
                data = schema.model_validate(extract_json(completion.text))
                if check is not None:
                    check(data)  # raises OutputCheckError to reject a schema-valid reply
                return StructuredResult(data=data, llm_calls=calls, provider=completion.provider)
            except (ValueError, ValidationError) as exc:
                last_problem = describe_problem(exc)
                get_metrics().llm_invalid_output(completion.provider)
                # Log the problem description only - never the reply text (may hold PII).
                log.warning(
                    "llm_output_invalid",
                    extra={"provider": completion.provider, "attempt": attempt, "problem": last_problem},
                )
                current_prompt = (
                    f"{prompt}\n\nYour previous reply was rejected: {last_problem}\n"
                    "Return corrected JSON only."
                )

        raise LLMOutputError(
            f"The model did not return valid structured output after {MAX_STRUCTURED_ATTEMPTS} attempts."
        )


# ---------- helpers (module-level so they're easy to unit test) ----------
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> dict:
    """Turn model text into a dict. Tolerates ```json fences and surrounding prose."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("reply contained no JSON object") from None
        return json.loads(cleaned[start : end + 1])  # raises JSONDecodeError (a ValueError)


def describe_problem(exc: Exception) -> str:
    """Short, value-free description of what was wrong (safe to log and to send back)."""
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}" for e in exc.errors()[:8]]
        return "schema validation failed - " + "; ".join(parts)
    if isinstance(exc, OutputCheckError):
        return f"output rejected - {exc}"
    return f"invalid JSON - {exc}"
