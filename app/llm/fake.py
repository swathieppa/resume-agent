"""A scripted LLM for tests and offline demos: no network, no quota, deterministic."""
from typing import List, Tuple, Union

from app.llm.base import Completion, LLMClient


class FakeLLMClient(LLMClient):
    name = "fake"

    def __init__(self, responses: List[Union[str, Exception]]):
        """Each call consumes the next item: a string is returned, an Exception is raised."""
        self._responses = list(responses)
        self.calls: List[Tuple[str, str]] = []  # (system, prompt) for assertions
        self.timeout_factors: List[float] = []

    def _complete(
        self, system: str, prompt: str, json_schema: dict, timeout_factor: float = 1.0
    ) -> Completion:
        self.calls.append((system, prompt))
        self.timeout_factors.append(timeout_factor)
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return Completion(text=item, provider=self.name)
