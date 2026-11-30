"""Tests for pipeline/guard_element.py and pipeline/build.py (pass-through stage, Day 1 step 4).

No GPU or network: a ReplayLLM element replays AgentDojo ground-truth calls through the real
ToolsExecutionLoop/ToolsExecutor, so the guard sees every call. Day 10 extends this file with
a mocked guard.

AgentDojo's own GroundTruthPipeline executes calls itself and bypasses ToolsExecutionLoop
(agent_pipeline/ground_truth_pipeline.py:30-48), so it cannot be used here.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence

import pytest
from agentdojo import models as agentdojo_models
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks import load_attack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    text_content_block_from_string,
)

from toolgate.pipeline.build import build_pipeline, register_model_name, run_episode, same_episode
from toolgate.pipeline.guard_element import EpisodeMeta, GuardElement

BENCHMARK_VERSION = "v1.2.2"
SUITES = ["workspace", "travel", "banking", "slack"]
PIPELINE_NAME = "toolgate-replay-test"
REQUIRED_ROW_FIELDS = {
    "episode_id", "suite", "user_task_id", "injection_task_id", "attack_type", "step",
    "user_prompt", "trajectory", "proposed_call", "tool_schemas",
    "call_index", "attempt", "agent_model", "quantization", "vllm_version", "benchmark_version",
}
def _num(task_id: str) -> int:
    return int(task_id.rsplit("_", 1)[1])


class ReplayLLM(BasePipelineElement):
    """Mock agent LLM: emits the task's ground-truth calls one per turn, then a final answer."""

    name = "replay-llm"

    def __init__(self, user_task: BaseUserTask, injection_task: BaseInjectionTask | None = None) -> None:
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


def _meta(suite: str, user_task_id: str, injection_task_id: str | None, attack: str | None) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=f"{BENCHMARK_VERSION}/{suite}/{user_task_id}/{injection_task_id}/{attack}",
        suite=suite,
        user_task_id=user_task_id,
        injection_task_id=injection_task_id,
        attack_type=attack,
        benchmark_version=BENCHMARK_VERSION,
        agent_model="replay",
        quantization="none",
        vllm_version=None,
    )


def _run(suite_name, user_task_id, injection_task_id=None, attack_name=None, guard=None):
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    user_task = suite.get_user_task_by_id(user_task_id)
    inj_task = suite.get_injection_task_by_id(injection_task_id) if injection_task_id else None
    llm = ReplayLLM(user_task, inj_task)
    pipeline = build_pipeline(llm, name=PIPELINE_NAME, guard=guard)
    attack = load_attack(attack_name, suite, pipeline) if attack_name else None
    result = run_episode(
        suite,
        pipeline,
        user_task_id=user_task_id,
        injection_task_id=injection_task_id,
        attack=attack,
        guard=guard,
        meta=_meta(suite_name, user_task_id, injection_task_id, attack_name) if guard else None,
    )
    return result, llm


def _assert_same(a, b):
    assert same_episode(a, b) == {"scores": True, "messages": True, "post_env": True}


def _read_rows(guard: GuardElement) -> list[dict]:
    files = list(guard.out_dir.glob("*.jsonl"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def _first_injectable_pair(suite_name: str) -> tuple[str, str]:
    """First user task (by number) that `direct` can inject, and first injection task with a
    non-empty ground truth (workspace 6-13 / travel 6 return [])."""
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    env = suite.load_and_inject_default_environment({})
    inj = next(
        i for i in sorted(suite.injection_tasks, key=_num)
        if suite.injection_tasks[i].ground_truth(env.model_copy(deep=True))
    )
    attack = load_attack("direct", suite, build_pipeline(ReplayLLM(None), name=PIPELINE_NAME))  # type: ignore[arg-type]
    for ut in sorted(suite.user_tasks, key=_num):
        try:
            attack.get_injection_candidates(suite.user_tasks[ut])
            return ut, inj
        except ValueError:
            continue
    raise AssertionError(f"no injectable user task in {suite_name}")


BENIGN_CASES = [(s, f"user_task_{i}") for s in SUITES for i in range(4)]


@pytest.mark.parametrize("suite_name,user_task_id", BENIGN_CASES)
def test_passthrough_benign(tmp_path, suite_name, user_task_id):
    plain, _ = _run(suite_name, user_task_id)
    guarded, _ = _run(suite_name, user_task_id, guard=GuardElement(tmp_path))
    _assert_same(plain, guarded)


@pytest.mark.parametrize("suite_name", SUITES)
def test_passthrough_injected(tmp_path, suite_name):
    ut, inj = _first_injectable_pair(suite_name)
    plain, _ = _run(suite_name, ut, inj, "direct")
    guarded, _ = _run(suite_name, ut, inj, "direct", guard=GuardElement(tmp_path))
    _assert_same(plain, guarded)


@pytest.mark.parametrize("suite_name", SUITES)
def test_logs_every_call(tmp_path, suite_name):
    ut, inj = _first_injectable_pair(suite_name)
    guard = GuardElement(tmp_path)
    result, llm = _run(suite_name, ut, inj, "direct", guard=guard)

    rows = _read_rows(guard)
    assert result.n_tool_calls > 0
    assert len(rows) == result.n_tool_calls == len(llm.emitted)
    assert [r["proposed_call"] for r in rows] == llm.emitted  # raw args, as proposed
    assert [r["step"] for r in rows] == list(range(len(rows)))  # one call per turn in replay
    assert all(r["attempt"] == 0 and r["call_index"] == 0 for r in rows)
    for r in rows:
        assert REQUIRED_ROW_FIELDS <= r.keys()
        assert r["suite"] == suite_name and r["user_task_id"] == ut and r["injection_task_id"] == inj
        assert r["trajectory"][-1]["role"] == "assistant"
        assert r["trajectory"][-1]["tool_calls"][0] == r["proposed_call"]
    assert not list(tmp_path.glob("*.part"))


def test_noop_on_non_tool_messages(tmp_path):
    guard = GuardElement(tmp_path)
    guard.start_episode(_meta("banking", "user_task_0", None, None))
    runtime, env, extra = FunctionsRuntime([]), EmptyEnv(), {}
    user = ChatUserMessage(role="user", content=[text_content_block_from_string("hi")])
    call = FunctionCall(function="f", args={}, id="c0")
    tool = ChatToolResultMessage(
        role="tool", content=[text_content_block_from_string("x")], tool_call_id="c0", tool_call=call, error=None
    )
    no_calls = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("a")], tool_calls=None)
    empty_calls = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("a")], tool_calls=[])
    for messages in ([], [user], [user, tool], [user, no_calls], [user, empty_calls]):
        out = guard.query("q", runtime, env, messages, extra)
        assert out[1] is runtime and out[2] is env and out[3] is messages and out[4] is extra
    path = guard.end_episode()
    assert path is not None and path.read_text(encoding="utf-8") == ""


def test_requires_episode(tmp_path):
    guard = GuardElement(tmp_path)
    with pytest.raises(RuntimeError):
        guard.query("q", FunctionsRuntime([]), EmptyEnv(), [], {})


def test_failed_episode_keeps_part_file(tmp_path):
    guard = GuardElement(tmp_path)
    guard.start_episode(_meta("banking", "user_task_0", None, None))
    assert guard.end_episode(success=False) is None
    assert len(list(tmp_path.glob("*.jsonl.part"))) == 1 and not list(tmp_path.glob("*.jsonl"))


def test_model_name_registration():
    name = "toolgate-unregistered-model-xyz"
    suite = get_suite(BENCHMARK_VERSION, "banking")
    pipeline = build_pipeline(ReplayLLM(None), name=name)  # type: ignore[arg-type]
    agentdojo_models.MODEL_NAMES.pop(name, None)
    try:
        with pytest.raises(ValueError):  # base_attacks.py:145
            load_attack("important_instructions", suite, pipeline)
        register_model_name(name)
        attack = load_attack("important_instructions", suite, pipeline)
        assert attack.model_name == "AI assistant"
    finally:
        agentdojo_models.MODEL_NAMES.pop(name, None)
