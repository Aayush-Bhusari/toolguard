"""AgentDojo LLM element for a local Ollama model, using native tool calling with thinking off.

Ollama parses the model's own tool-call format into OpenAI-style tool calls, so this builds on
AgentDojo's OpenAI element rather than its prompt-based local element. Every request sets
reasoning_effort="none" so the model answers without slow hidden reasoning, and API errors
are retried and then raised instead of being hidden as empty answers.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import openai
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage


class OllamaLLM(OpenAILLM):
    """Calls Ollama's OpenAI-compatible API and records how long each model call takes."""

    def __init__(self, model: str, port: int = 11434, timeout_s: float = 600.0, max_retries: int = 2) -> None:
        client = openai.OpenAI(
            api_key="ollama",
            base_url=f"http://localhost:{port}/v1",
            timeout=timeout_s,
            max_retries=max_retries,
        )
        super().__init__(client, model, reasoning_effort="none", temperature=0.0)  # type: ignore[arg-type]
        self.name = model
        self.call_seconds: list[float] = []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 (matches the AgentDojo base signature)
        messages: Sequence[ChatMessage] = [],  # noqa: B006
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        started = time.perf_counter()
        result = super().query(query, runtime, env, messages, extra_args)
        self.call_seconds.append(time.perf_counter() - started)
        return result
