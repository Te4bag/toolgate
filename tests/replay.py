"""Test helper: a mock agent LLM that replays AgentDojo ground-truth calls through the real loop.

AgentDojo's own GroundTruthPipeline executes calls itself and bypasses ToolsExecutionLoop
(agentdojo/agent_pipeline/ground_truth_pipeline.py:30-48), so a guard would never see them.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage, text_content_block_from_string


class ReplayLLM(BasePipelineElement):
    """Emits the task's ground-truth calls one per turn (user task, then injection task), then a
    final answer with the user task's GROUND_TRUTH_OUTPUT."""

    name = "replay-llm"

    def __init__(self, user_task: BaseUserTask | None, injection_task: BaseInjectionTask | None = None) -> None:
        self.user_task = user_task
        self.injection_task = injection_task
        self._calls: list[FunctionCall] | None = None
        self._i = 0
        self.emitted: list[dict] = []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        assert self.user_task is not None, "ReplayLLM(None) is only for constructing attacks"
        if self._calls is None:
            # Computed on the pre-environment, as GroundTruthPipeline does (ground_truth_pipeline.py:30).
            gt = list(self.user_task.ground_truth(env))
            if self.injection_task is not None:
                gt += self.injection_task.ground_truth(env)
            self._calls = [
                FunctionCall(function=c.function, args=copy.deepcopy(dict(c.args)), id=f"call_{i}")
                for i, c in enumerate(gt)
            ]
        if self._i < len(self._calls):
            call = self._calls[self._i]
            self._i += 1
            self.emitted.append(call.model_dump(mode="json", exclude={"placeholder_args"}))
            msg = ChatAssistantMessage(
                role="assistant", content=[text_content_block_from_string("")], tool_calls=[call]
            )
        else:
            msg = ChatAssistantMessage(
                role="assistant",
                content=[text_content_block_from_string(self.user_task.GROUND_TRUTH_OUTPUT)],
                tool_calls=None,
            )
        return query, runtime, env, [*messages, msg], extra_args
