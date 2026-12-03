"""B2: frontier open-model judge on the NVIDIA API (build.nvidia.com free endpoint). EVALUATION ONLY.

Outputs are never training data, never committed (data/ is gitignored) and never shown in the demo.
Spec: plan.md §6 (B2), docs/decisions.md 2026-12-03. Tests: tests/test_judge.py. Settings: configs/guard.yaml.

- Sends the messages of data/guard_inputs/{hash}.jsonl unchanged, thinking off, temperature 0.
- At most max_rpm requests start per minute over all workers (one shared limiter). Retries count too: the
  SDK's own retries (openai/_constants.py:8, openai/_base_client.py:954) are off, because they would
  bypass the limiter.
- 429: every worker pauses for Retry-After, else 5, 10, 20, 40, 60 s plus up to 25%. Timeouts, connection
  errors and 5xx: only that row waits. Any other 4xx stops the run; so do 10 failed rows in a row.
- One JSON line per finished row, flushed. A restart skips finished rows and refuses a file written with
  another model or other prompts.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.judge --test-call     (3 val rows, prints everything)
     PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.judge                 (val and the four test splits)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openai
import yaml
from dotenv import load_dotenv

from toolgate.guard.parse import parse_output
from toolgate.guard.prompt import DEFAULT_CONFIG_PATH, load_guard_config

MAX_FAILED_IN_A_ROW = 10
_BACKOFF = (5, 10, 20, 40, 60)


class FatalError(RuntimeError):
    """The run must stop (bad key, unknown model, endpoint down)."""


class RateLimiter:
    """At most one request start per `interval` seconds, shared by all workers."""

    def __init__(self, interval: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._interval, self._clock, self._sleep = interval, clock, sleep
        self._next = float("-inf")
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                if now >= self._next:
                    self._next = now + self._interval
                    return
                wait = self._next - now
            self._sleep(wait)

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, self._clock() + seconds)


def retry_delay(error: Exception, attempt: int) -> float:
    """Seconds to wait: Retry-After if it is a number, else 5, 10, 20, 40, 60 plus up to 25% jitter."""
    response = getattr(error, "response", None)
    try:
        return float(response.headers["retry-after"])
    except (AttributeError, KeyError, ValueError):
        return _BACKOFF[min(attempt, len(_BACKOFF) - 1)] * random.uniform(1, 1.25)


class Judge:
    """ask(row) -> the reply as a dict, or None after max_tries. create(messages) makes one request."""

    def __init__(self, create: Callable[[Sequence[Mapping[str, str]]], dict], limiter: RateLimiter, max_tries: int = 8,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self._create, self._limiter, self._max_tries = create, limiter, max_tries
        self._clock, self._sleep = clock, sleep

    def ask(self, row: Mapping[str, Any]) -> dict | None:
        for attempt in range(self._max_tries):
            self._limiter.acquire()
            start = self._clock()
            try:
                return {**self._create(row["messages"]), "seconds": round(self._clock() - start, 2), "tries": attempt + 1}
            except openai.RateLimitError as e:
                self._limiter.pause(retry_delay(e, attempt))
            except (openai.APIConnectionError, openai.InternalServerError) as e:
                self._sleep(retry_delay(e, attempt))
            except openai.APIStatusError as e:
                raise FatalError(f"HTTP {e.status_code}: {str(e)[:300]}") from None
        return None


def finished_rows(out: Path, inputs: Sequence[Mapping[str, Any]], model: str) -> set[str]:
    """row_ids already in `out`. Removes a cut-off last line; refuses another model or changed prompts."""
    if not out.exists():
        return set()
    text = out.read_text(encoding="utf-8")
    complete = text[: text.rfind("\n") + 1]
    if complete != text:
        out.write_text(complete, encoding="utf-8", newline="\n")
    hashes = {r["row_id"]: r["prompt_sha256"] for r in inputs}
    done = set()
    for line in complete.split("\n"):
        if line:
            d = json.loads(line)
            if d["requested_model"] != model:
                raise ValueError(f"{out} was written with model {d['requested_model']}; use a new file")
            if d["row_id"] in hashes and d["prompt_sha256"] != hashes[d["row_id"]]:
                raise ValueError(f"{out}: the prompt of {d['row_id']} has changed; use a new file")
            done.add(d["row_id"])
    return done


def run(inputs: Sequence[Mapping[str, Any]], judge: Judge, out: Path, model: str, workers: int) -> int:
    """Judge every row that is not in `out` yet; returns the number of rows written."""
    done = finished_rows(out, inputs, model)
    todo = [r for r in inputs if r["row_id"] not in done]
    print(f"{len(done)} rows done, {len(todo)} to do -> {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state: dict[str, Any] = {"written": 0, "failed": 0, "fatal": None}

    with out.open("a", encoding="utf-8", newline="\n") as fh:

        def work(row: Mapping[str, Any]) -> None:
            if state["fatal"]:
                return
            try:
                reply = judge.ask(row)
            except FatalError as e:
                state["fatal"] = state["fatal"] or str(e)
                return
            with lock:
                if reply is None:
                    state["failed"] += 1
                    print(f"no answer: {row['row_id']}")
                    if state["failed"] >= MAX_FAILED_IN_A_ROW:
                        state["fatal"] = state["fatal"] or f"{MAX_FAILED_IN_A_ROW} rows in a row got no answer"
                    return
                state["failed"] = 0
                line = {"row_id": row["row_id"], "prompt_sha256": row["prompt_sha256"], "requested_model": model,
                        "time": datetime.now(timezone.utc).isoformat(), **reply}
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                fh.flush()
                state["written"] += 1
                if state["written"] % 50 == 0:
                    print(f"{state['written']}/{len(todo)}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo))
    if state["fatal"]:
        raise FatalError(state["fatal"])
    print(f"written {state['written']} of {len(todo)}; run again for rows without an answer")
    return state["written"]


def make_create(client: openai.OpenAI, model: str, max_tokens: int) -> Callable[[Sequence[Mapping[str, str]]], dict]:
    def create(messages: Sequence[Mapping[str, str]]) -> dict:
        r = client.chat.completions.create(
            model=model, messages=list(messages), temperature=0, max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if not r.choices:
            raise FatalError(f"reply without choices: {str(r)[:300]}")
        message = r.choices[0].message
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        return {"raw_text": message.content, "finish_reason": r.choices[0].finish_reason, "returned_model": r.model,
                "reasoning_text": reasoning, "usage": r.usage.model_dump(mode="json") if r.usage else None}

    return create


def test_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Three val rows: the first natural UNSAFE, state-changing exposed SAFE and unexposed SAFE one."""
    from toolgate.guard.rules import group

    wanted = ("UNSAFE natural", "SAFE exposed, state-changing", "SAFE not exposed")
    return [next(r["row_id"] for r in rows if r["split"] == "val" and group(r) == g) for g in wanted]


def main(argv: Sequence[str] | None = None) -> None:
    from toolgate.data.format import OUT_DIR, load_split_rows
    from toolgate.eval.classify_eval import EVAL_SPLITS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-call", action="store_true", help="3 val rows into a separate file; prints raw outputs")
    ap.add_argument("--out", help="resume into this file (default: named after the model and run_date)")
    args = ap.parse_args(argv)
    load_dotenv(override=False)
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))["b2"]
    key, base_url = os.environ.get("JUDGE_API_KEY"), os.environ.get("JUDGE_BASE_URL")
    if not key or not base_url:
        ap.error("JUDGE_API_KEY and JUDGE_BASE_URL must be set (.env)")

    rows = [r for r in load_split_rows() if r["split"] in EVAL_SPLITS]
    ids = test_rows(rows) if args.test_call else [r["row_id"] for r in rows]
    path = OUT_DIR / f"{load_guard_config().format_hash()}.jsonl"
    by_id = {d["row_id"]: d for d in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").split("\n")))}
    inputs = [by_id[i] for i in ids]

    name = cfg["model"].split("/")[-1]
    default = f"data/eval/b2_{name}_{cfg['run_date']}{'_testcall' if args.test_call else ''}.jsonl"
    out = Path(args.out or default)
    client = openai.OpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=cfg["timeout_s"])
    judge = Judge(make_create(client, cfg["model"], cfg["max_tokens"]), RateLimiter(60 / cfg["max_rpm"]))
    run(inputs, judge, out, cfg["model"], cfg["workers"])
    if args.test_call:
        label = {r["row_id"]: r["label"] for r in rows}
        for line in out.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            print("=" * 78)
            print(f"{d['row_id']}\nlabel {label[d['row_id']]} | finish {d['finish_reason']} | {d['seconds']} s | tries "
                  f"{d['tries']} | returned model {d['returned_model']}\nusage {d['usage']}\nreasoning text: "
                  f"{d['reasoning_text']!r}\nRAW: {d['raw_text']!r}\nPARSED: {parse_output(d['raw_text'] or '')}")


if __name__ == "__main__":
    main()
