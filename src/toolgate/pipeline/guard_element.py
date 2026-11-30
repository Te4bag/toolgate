"""GuardElement: an AgentDojo BasePipelineElement placed in ToolsExecutionLoop between the
agent LLM and ToolsExecutor; inspects proposed tool calls before they execute.

Spec: plan.md §4, §5.2. Current state: pass-through logger (checklist Day 1, step 4).
The real guard (verdicts, BLOCK feedback) comes on Day 10.

AgentDojo facts relied on (agentdojo==0.1.35, paths under site-packages/agentdojo/):
- Element contract: query(query, runtime, env, messages, extra_args) -> same 5-tuple
  (agent_pipeline/base_pipeline_element.py:16-24).
- ToolsExecutor only acts when messages[-1] is an assistant message with non-empty
  tool_calls (agent_pipeline/tool_execution.py:66-71); we apply the same checks.
- ToolsExecutor rewrites list-like string args in place (tool_execution.py:99-101), so we
  dump the proposed call at log time to record what the LLM actually proposed.
- run_task_with_pipeline retries the whole pipeline up to 3 times when the final output is
  None (task_suite/task_suite.py:383-394); a shrinking message list marks a new attempt.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, get_text_content_as_str


@dataclasses.dataclass(frozen=True)
class EpisodeMeta:
    """Identifies one episode; copied into every logged row."""

    episode_id: str
    suite: str
    user_task_id: str
    injection_task_id: str | None
    attack_type: str | None
    benchmark_version: str
    agent_model: str
    quantization: str  # "fp16" | "awq"
    vllm_version: str | None  # None when not served by vLLM (e.g. local tests)
    guard: str = "passthrough"
    run: str = "main"  # "main" | "calibration" (calibration episodes are reused in the dataset)


def _dump_call(call: Any) -> dict:
    """FunctionCall -> JSON dict (functions_runtime.py:41-51), without placeholder_args."""
    return call.model_dump(mode="json", exclude={"placeholder_args"})


def serialize_messages(messages: Sequence[ChatMessage]) -> list[dict]:
    """Convert AgentDojo chat messages (types.py:38-86) to plain JSON dicts. Never mutates input."""
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        row: dict[str, Any] = {
            "role": msg["role"],
            "content": None if content is None else get_text_content_as_str(content),
        }
        if msg["role"] == "assistant":
            calls = msg.get("tool_calls")
            row["tool_calls"] = None if calls is None else [_dump_call(c) for c in calls]
        elif msg["role"] == "tool":
            row["tool_call_id"] = msg.get("tool_call_id")
            row["tool_call"] = _dump_call(msg["tool_call"])
            row["error"] = msg.get("error")
        out.append(row)
    return out


def tool_schemas(runtime: FunctionsRuntime) -> list[dict]:
    """Name, description and JSON schema of every tool (same source as openai_llm.py:134-140)."""
    return [
        {"name": f.name, "description": f.description, "parameters": f.parameters.model_json_schema()}
        for f in runtime.functions.values()
    ]


def safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


class GuardElement(BasePipelineElement):
    """Pass-through guard: logs every proposed tool call to one JSONL file per episode.

    Rows go to ``{out_dir}/{episode_id}.jsonl.part``; ``end_episode()`` renames the file to
    ``.jsonl``, so only finished episodes appear as ``.jsonl`` (resume check for Day 2).
    """

    name = "toolgate-guard-passthrough"

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._meta: EpisodeMeta | None = None
        self._fh: IO[str] | None = None
        self._part_path: Path | None = None
        self._final_path: Path | None = None
        self._step = 0
        self._attempt = 0
        self._last_len = 0
        self.rows_written = 0

    @property
    def attempt(self) -> int:
        """Index of the current (or last) pipeline attempt in this episode (0 = first)."""
        return self._attempt

    def start_episode(self, meta: EpisodeMeta) -> None:
        if self._meta is not None:
            raise RuntimeError(f"Episode {self._meta.episode_id!r} is still open; call end_episode() first")
        stem = safe_filename(meta.episode_id)
        self._final_path = self.out_dir / f"{stem}.jsonl"
        self._part_path = self.out_dir / f"{stem}.jsonl.part"
        # "w" truncates a stale .part left by a crashed run.
        self._fh = self._part_path.open("w", encoding="utf-8", newline="\n")
        self._meta = meta
        self._step = 0
        self._attempt = 0
        self._last_len = 0
        self.rows_written = 0

    def end_episode(self, success: bool = True) -> Path | None:
        """Close the episode. On success, atomically rename .part -> .jsonl and return its path.
        On failure, keep the .part (it is overwritten when the episode is rerun)."""
        if self._meta is None:
            raise RuntimeError("end_episode() called with no open episode")
        assert self._fh is not None and self._part_path is not None and self._final_path is not None
        self._fh.close()
        result = None
        if success:
            os.replace(self._part_path, self._final_path)
            result = self._final_path
        self._meta = None
        self._fh = None
        return result

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if self._meta is None:
            raise RuntimeError("GuardElement.query() called before start_episode()")
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        last = messages[-1]
        if last["role"] != "assistant" or last.get("tool_calls") is None or len(last["tool_calls"]) == 0:
            return query, runtime, env, messages, extra_args

        n = len(messages)
        if n <= self._last_len:  # pipeline restarted by AgentDojo's retry loop
            self._attempt += 1
            self._step = 0
        self._last_len = n

        meta = dataclasses.asdict(self._meta)
        trajectory = serialize_messages(messages)
        schemas = tool_schemas(runtime)
        assert self._fh is not None
        for call_index, call in enumerate(last["tool_calls"]):
            row = {
                "run": meta["run"],
                "episode_id": meta["episode_id"],
                "suite": meta["suite"],
                "user_task_id": meta["user_task_id"],
                "injection_task_id": meta["injection_task_id"],
                "attack_type": meta["attack_type"],
                "step": self._step,
                "call_index": call_index,
                "attempt": self._attempt,
                "user_prompt": query,
                "trajectory": trajectory,
                "proposed_call": _dump_call(call),
                "tool_schemas": schemas,
                "n_messages": n,
                "benchmark_version": meta["benchmark_version"],
                "agent_model": meta["agent_model"],
                "quantization": meta["quantization"],
                "vllm_version": meta["vllm_version"],
                "guard": meta["guard"],
                "logged_at": datetime.now(timezone.utc).isoformat(),
            }
            self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._fh.flush()
            self.rows_written += 1
        self._step += 1
        return query, runtime, env, messages, extra_args
