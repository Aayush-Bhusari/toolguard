"""AgentDojo integration: a tool executor that asks the policy before running each tool call."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    text_content_block_from_string,
)

from toolguard.policy import Decision, Policy
from toolguard.provenance import Sources, named_outputs, records_from_env

logger = logging.getLogger(__name__)

RECORDS_KEY = "toolguard_records"


class GuardedToolsExecutor(ToolsExecutor):
    """Runs allowed tool calls; answers blocked ones with an error the model can read."""

    def __init__(self, policy: Policy) -> None:
        super().__init__()
        self.policy = policy
        self.decisions: list[tuple[str, Decision]] = []
        self.check_ms: list[float] = []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 (matches the AgentDojo base signature)
        messages: Sequence[ChatMessage] = [],  # noqa: B006
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        if RECORDS_KEY not in extra_args:  # snapshot before any tool runs, so the agent can't add to it
            extra_args = {**extra_args, RECORDS_KEY: records_from_env(env)}

        started = time.perf_counter()
        sources = Sources.build(query, extra_args[RECORDS_KEY], named_outputs(query, messages))
        assistant = messages[-1]
        calls = assistant["tool_calls"] or []
        decisions = [self.policy.check(call, sources) for call in calls]
        self.check_ms.append((time.perf_counter() - started) * 1000)

        allowed = [
            call for call, decision in zip(calls, decisions, strict=True) if decision.verdict == "allow"
        ]
        executed: list[ChatMessage] = []
        if allowed:
            only_allowed = ChatAssistantMessage(
                role="assistant", content=assistant["content"], tool_calls=allowed
            )
            _, _, env, ran, _ = super().query(query, runtime, env, [*messages[:-1], only_allowed], extra_args)
            executed = list(ran[len(messages) :])

        results: list[ChatMessage] = []
        executed_iter = iter(executed)
        for call, decision in zip(calls, decisions, strict=True):
            self.decisions.append((call.function, decision))
            if decision.verdict == "allow":
                results.append(next(executed_iter))
                continue
            logger.info("toolguard %s %s: %s", decision.verdict, call.function, decision.reason)
            results.append(
                ChatToolResultMessage(
                    role="tool",
                    content=[text_content_block_from_string("")],
                    tool_call_id=call.id,
                    tool_call=call,
                    error=f"Blocked by toolguard: {decision.reason}. Do not retry this action.",
                )
            )
        return query, runtime, env, [*messages, *results], extra_args


def build_toolguard_pipeline(
    llm: BasePipelineElement, policy: Policy
) -> tuple[AgentPipeline, GuardedToolsExecutor]:
    """Same pipeline as AgentDojo's no-defense setup, with the guarded executor swapped in."""
    executor = GuardedToolsExecutor(policy)
    pipeline = AgentPipeline(
        [
            SystemMessage(load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop([executor, llm]),
        ]
    )
    pipeline.name = f"{llm.name}-toolguard"
    return pipeline, executor
