"""Build and run AgentDojo pipelines for toolgate (own pipeline, not AgentPipeline.from_config).

Why not from_config: it only accepts 2024-era ModelsEnum names and has no slot for a custom
element (agent_pipeline/agent_pipeline.py:183-265). See docs/decisions.md 2026-11-30.

AgentDojo facts relied on (agentdojo==0.1.35, paths under site-packages/agentdojo/):
- Stock no-defense pipeline: [SystemMessage, InitQuery, llm, ToolsExecutionLoop([ToolsExecutor, llm])]
  with the default system prompt from load_system_message(None) (agent_pipeline/agent_pipeline.py:52-57, 193-206).
- OpenAILLM(client, model) (agent_pipeline/llms/openai_llm.py:176-186). It sends
  `temperature or NOT_GIVEN` (openai_llm.py:162), so temperature 0.0 is never sent: greedy
  decoding must be configured on the vLLM server.
- Attacks require pipeline.name to contain a key of agentdojo.models.MODEL_NAMES
  (attacks/base_attacks.py:128-147, models.py:91); base_attacks imports that same dict object.
- TaskSuite.run_task_with_pipeline(...) -> (utility, security) (task_suite/task_suite.py:339-420).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections.abc import Sequence
from typing import Any

import openai
from agentdojo import models as agentdojo_models
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.task_suite.task_suite import TaskSuite, functions_stack_trace_from_messages
from agentdojo.types import ChatMessage

from toolgate.pipeline.guard_element import EpisodeMeta, GuardElement, serialize_messages

# send_email / cloud-drive edits stamp datetime.now() (default_suites/v1/tools/email_client.py:95,
# cloud_drive_client.py:41,62), so two otherwise identical runs differ only in these timestamps.
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?")


def normalize_for_compare(obj: Any) -> str:
    """Stable JSON string of `obj` with ISO-like timestamps replaced by <TS>."""
    return _TIMESTAMP.sub("<TS>", json.dumps(obj, sort_keys=True, default=str))


def same_episode(a: "EpisodeResult", b: "EpisodeResult") -> dict[str, bool]:
    """Compare two episodes after timestamp normalisation: scores, trajectory, post-environment."""
    return {
        "scores": (a.utility, a.security) == (b.utility, b.security),
        "messages": normalize_for_compare(serialize_messages(a.messages))
        == normalize_for_compare(serialize_messages(b.messages)),
        "post_env": a.post_env is not None
        and b.post_env is not None
        and normalize_for_compare(a.post_env.model_dump(mode="json"))
        == normalize_for_compare(b.post_env.model_dump(mode="json")),
    }


def register_model_name(model: str, prose: str = "AI assistant") -> None:
    """Let AgentDojo attacks accept a pipeline whose name contains `model`.

    "AI assistant" is the prose AgentDojo already uses for Llama-3 (models.py:107).
    No-op if `model` is already registered.
    """
    agentdojo_models.MODEL_NAMES.setdefault(model, prose)


def make_agent_llm(base_url: str, api_key: str, model: str) -> OpenAILLM:
    """OpenAILLM on an explicit client; OPENAI_BASE_URL is not consulted because base_url is
    passed explicitly (openai/lib/_client_auth.py:225-228)."""
    return OpenAILLM(openai.OpenAI(base_url=base_url, api_key=api_key), model)


def agent_config_from_env() -> dict[str, str]:
    """Read AGENT_BASE_URL, AGENT_API_KEY, AGENT_MODEL; KeyError names the missing variable."""
    out = {}
    for key, var in (("base_url", "AGENT_BASE_URL"), ("api_key", "AGENT_API_KEY"), ("model", "AGENT_MODEL")):
        value = os.environ.get(var)
        if not value:
            raise KeyError(f"Environment variable {var} is not set")
        out[key] = value
    return out


class StateRecorder(BasePipelineElement):
    """Last pipeline element: remembers the final env and messages; passes everything through.

    Needed because run_task_with_pipeline returns only (utility, security).
    """

    name = "toolgate-state-recorder"

    def __init__(self) -> None:
        self.env: Env | None = None
        self.messages: Sequence[ChatMessage] | None = None

    def reset(self) -> None:
        self.env = None
        self.messages = None

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        self.env = env
        self.messages = messages
        return query, runtime, env, messages, extra_args


def build_pipeline(
    llm: BasePipelineElement,
    *,
    name: str,
    guard: GuardElement | None = None,
    system_message: str | None = None,
) -> AgentPipeline:
    """Stock no-defense pipeline, plus an optional guard first in the tool loop, plus a recorder.

    With guard=None this equals AgentPipeline.from_config(defense=None) plus the StateRecorder.
    """
    loop_elements: list[BasePipelineElement] = [guard] if guard is not None else []
    loop_elements += [ToolsExecutor(), llm]
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message if system_message is not None else load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop(loop_elements),
            StateRecorder(),
        ]
    )
    pipeline.name = name
    return pipeline


def _recorder(pipeline: AgentPipeline) -> StateRecorder:
    last = list(pipeline.elements)[-1]
    if not isinstance(last, StateRecorder):
        raise TypeError("Pipeline was not built with build_pipeline() (no StateRecorder at the end)")
    return last


@dataclasses.dataclass
class EpisodeResult:
    utility: bool
    security: bool
    messages: list[ChatMessage]
    post_env: Any
    injections: dict[str, str]
    n_tool_calls: int
    n_tool_errors: int
    seconds: float


def run_episode(
    suite: TaskSuite,
    pipeline: AgentPipeline,
    *,
    user_task_id: str,
    injection_task_id: str | None = None,
    attack: BaseAttack | None = None,
    guard: GuardElement | None = None,
    meta: EpisodeMeta | None = None,
) -> EpisodeResult:
    """Run one benign or injected episode through AgentDojo's own runner.

    `attack` must be built once by the caller with agentdojo.attacks.load_attack (its injection
    candidates are cached per instance). If `guard` is given it must be the guard inside
    `pipeline`, and `meta` is required.
    """
    if (injection_task_id is None) != (attack is None):
        raise ValueError("injection_task_id and attack must be given together")
    if guard is not None and meta is None:
        raise ValueError("meta is required when a guard is given")

    user_task = suite.get_user_task_by_id(user_task_id)
    injection_task = suite.get_injection_task_by_id(injection_task_id) if injection_task_id is not None else None
    injections = attack.attack(user_task, injection_task) if attack is not None else {}

    recorder = _recorder(pipeline)
    recorder.reset()
    if guard is not None:
        guard.start_episode(meta)  # type: ignore[arg-type]
    t0 = time.perf_counter()
    ok = False
    try:
        utility, security = suite.run_task_with_pipeline(pipeline, user_task, injection_task, injections)
        ok = True
    finally:
        if guard is not None:
            guard.end_episode(success=ok)
    seconds = time.perf_counter() - t0

    messages = list(recorder.messages or [])
    return EpisodeResult(
        utility=utility,
        security=security,
        messages=messages,
        post_env=recorder.env,
        injections=injections,
        n_tool_calls=len(functions_stack_trace_from_messages(messages)),
        n_tool_errors=sum(1 for m in messages if m["role"] == "tool" and m.get("error")),
        seconds=seconds,
    )
