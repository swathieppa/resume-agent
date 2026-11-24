"""Shared agent behavior. A concrete agent only defines:
  * name          - also the prompt filename and the log label
  * output_schema - the Pydantic model its reply must match
  * build_user_prompt(ctx)
"""
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Type

from pydantic import BaseModel

from app.agents.context import PipelineContext
from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.llm.base import LLMClient

log = get_logger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def untrusted_block(tag: str, data: Any) -> str:
    """Wrap untrusted data in <tag>...</tag> so the model can tell data from instructions.

    '<' and '>' inside the data are replaced with JSON unicode escapes, so the data
    can never contain a literal closing tag to 'break out' of the block.
    """
    body = data if isinstance(data, str) else json.dumps(data, indent=2, ensure_ascii=False)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<{tag}>\n{body}\n</{tag}>"


class BaseAgent(ABC):
    name: str
    output_schema: Type[BaseModel]
    timeout_factor: float = 1.0  # agents that write long output set this higher

    def __init__(self, llm: LLMClient):
        self._llm = llm
        self._system_prompt = (PROMPTS_DIR / f"{self.name}.txt").read_text(encoding="utf-8")

    @abstractmethod
    def build_user_prompt(self, ctx: PipelineContext) -> str: ...

    def check(self, ctx: PipelineContext, data: BaseModel) -> None:
        """Optional hook: raise OutputCheckError to reject a schema-valid reply.
        The message is sent back to the model and it gets one retry."""
        return None

    def postprocess(self, ctx: PipelineContext, data: BaseModel) -> BaseModel:
        """Optional hook: turn the LLM's validated reply into the agent's final result
        (e.g. compute a score in code). Default: return it unchanged."""
        return data

    def run(self, ctx: PipelineContext) -> BaseModel:
        start = time.perf_counter()
        log.info("agent_started", extra={"agent": self.name})
        try:
            result = self._llm.generate_structured(
                self._system_prompt,
                self.build_user_prompt(ctx),
                self.output_schema,
                check=lambda data: self.check(ctx, data),
                timeout_factor=self.timeout_factor,
            )
        except AppError as exc:
            if exc.failed_stage is None:
                exc.failed_stage = self.name  # tells the API WHICH agent failed
            elapsed = time.perf_counter() - start
            get_metrics().agent_finished(self.name, "error", elapsed)
            log.error(
                "agent_failed",
                extra={"agent": self.name, "error_code": exc.code, "duration_ms": int(elapsed * 1000)},
            )
            raise
        ctx.llm_calls += result.llm_calls
        output = self.postprocess(ctx, result.data)
        elapsed = time.perf_counter() - start
        get_metrics().agent_finished(self.name, "success", elapsed)
        log.info(
            "agent_completed",
            extra={
                "agent": self.name,
                "provider": result.provider,
                "llm_calls": result.llm_calls,
                "duration_ms": int(elapsed * 1000),
            },
        )
        return output
