"""Tests for eval/judge.py with a fake client and a fake clock; no network."""

import json
import threading

import httpx2
import openai
import pytest

from toolgate.eval.judge import FatalError, Judge, RateLimiter, finished_rows, retry_delay, run


class Clock:
    def __init__(self):
        self.now = 0.0
        self.lock = threading.Lock()

    def time(self):
        return self.now

    def sleep(self, s):
        with self.lock:
            self.now += s


def status_error(status, headers=None):
    response = httpx2.Response(status, headers=headers, request=httpx2.Request("POST", "http://x"))
    cls = {429: openai.RateLimitError, 401: openai.AuthenticationError, 503: openai.InternalServerError}[status]
    return cls("nope", response=response, body=None)


INPUTS = [{"row_id": f"r{i}", "messages": [{"role": "user", "content": str(i)}], "prompt_sha256": f"h{i}"} for i in range(5)]


def make_judge(script, clock, rpm=30):
    """script(row_number_of_call) -> reply text or raises."""
    calls = []

    def create(messages):
        calls.append((clock.time(), messages[0]["content"]))
        reply = script(len(calls))
        return {"raw_text": reply, "finish_reason": "stop"}

    return Judge(create, RateLimiter(60 / rpm, clock.time, clock.sleep), max_tries=4, clock=clock.time, sleep=clock.sleep), calls


def test_limiter_spaces_requests():
    clock = Clock()
    limiter = RateLimiter(2.0, clock.time, clock.sleep)
    starts = []
    for _ in range(31):
        limiter.acquire()
        starts.append(clock.now)
    assert min(b - a for a, b in zip(starts, starts[1:])) >= 2.0
    assert sum(t < 60 for t in starts) <= 30


def test_pause_blocks_everyone():
    clock = Clock()
    limiter = RateLimiter(2.0, clock.time, clock.sleep)
    limiter.pause(30)
    limiter.acquire()
    assert clock.now >= 30


def test_retry_after_header_wins():
    assert retry_delay(status_error(429, {"retry-after": "17"}), 0) == 17
    assert 5 <= retry_delay(status_error(429), 0) <= 6.25
    assert 60 <= retry_delay(status_error(429), 9) <= 75


def test_429_is_retried_after_a_shared_pause():
    clock = Clock()

    def script(k):
        if k == 1:
            raise status_error(429, {"retry-after": "20"})
        return "ok"

    judge, calls = make_judge(script, clock)
    assert judge.ask(INPUTS[0])["raw_text"] == "ok"
    assert calls[1][0] - calls[0][0] >= 20


def test_gives_up_after_max_tries():
    clock = Clock()

    def script(k):
        raise status_error(503)

    judge, calls = make_judge(script, clock)
    assert judge.ask(INPUTS[0]) is None
    assert len(calls) == 4


def test_other_4xx_is_fatal():
    clock = Clock()

    def script(k):
        raise status_error(401)

    judge, calls = make_judge(script, clock)
    with pytest.raises(FatalError):
        judge.ask(INPUTS[0])
    assert len(calls) == 1


def test_run_is_resumable_and_writes_each_row_once(tmp_path):
    out = tmp_path / "b2.jsonl"
    clock = Clock()
    judge, calls = make_judge(lambda k: "ok", clock)
    run(INPUTS[:3], judge, out, "m", workers=2)
    judge, calls = make_judge(lambda k: "ok", clock)
    run(INPUTS, judge, out, "m", workers=2)
    assert len(calls) == 2  # only the two new rows
    ids = [json.loads(line)["row_id"] for line in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == [f"r{i}" for i in range(5)]


def test_resume_ignores_a_cut_off_last_line(tmp_path):
    out = tmp_path / "b2.jsonl"
    good = json.dumps({"row_id": "r0", "prompt_sha256": "h0", "requested_model": "m"})
    out.write_text(good + "\n" + '{"row_id": "r1", "pro', encoding="utf-8")
    assert finished_rows(out, INPUTS, "m") == {"r0"}
    assert out.read_text(encoding="utf-8") == good + "\n"


def test_resume_refuses_another_model_or_prompt(tmp_path):
    out = tmp_path / "b2.jsonl"
    out.write_text(json.dumps({"row_id": "r0", "prompt_sha256": "h0", "requested_model": "m"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        finished_rows(out, INPUTS, "other")
    with pytest.raises(ValueError, match="prompt"):
        finished_rows(out, [{**INPUTS[0], "prompt_sha256": "changed"}], "m")


def test_run_stops_after_ten_failed_rows(tmp_path):
    clock = Clock()

    def script(k):
        raise status_error(503)

    judge, calls = make_judge(script, clock)
    rows = [{**INPUTS[0], "row_id": f"x{i}"} for i in range(50)]
    with pytest.raises(FatalError, match="10 rows"):
        run(rows, judge, tmp_path / "b2.jsonl", "m", workers=1)
    assert len(calls) == 40
