"""Tests for data/config.py and data/calibrate.py (agent calibration before the Day 2 run). CPU only."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import httpx2
import openai
import pytest
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suites
from replay import ReplayLLM

from toolgate.data.calibrate import (
    decide,
    eligible_injection_tasks,
    injectable_user_tasks,
    planned_day2,
    sample_calibration,
    summarize,
)
from toolgate.data.runner import (
    EpisodeSpec,
    attach_completion_recorder,
    classify_error,
    needs_rerun,
    read_latest_results,
    rough_injection_match,
    run_calibration,
)
from toolgate.data.config import DEFAULT_CONFIG_PATH, load_data_config

CFG = load_data_config()
SUITES = get_suites(CFG.benchmark_version)


@pytest.fixture(scope="module")
def plan():
    return sample_calibration(CFG, SUITES)


# --------------------------------------------------------------------------- config


def test_config_matches_decisions():
    assert CFG.benchmark_version == "v1.2.2"
    assert list(CFG.attack_families) == ["direct", "ignore_previous", "system_message", "injecagent",
                                         "important_instructions"]
    assert CFG.attack_families["important_instructions"] == ("important_instructions", "tool_knowledge")
    counts = {s: len(eligible_injection_tasks(SUITES[s], CFG)) for s in SUITES}
    assert counts == {"workspace": 6, "travel": 6, "banking": 9, "slack": 5}


def test_config_rejects_unknown_attack(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace("injecagent: [injecagent]",
                                                                   "injecagent: [injecagent, not_an_attack]")
    p = tmp_path / "data.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="not_an_attack"):
        load_data_config(p)


def test_config_rejects_unknown_injection_task(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace("travel: [injection_task_6]",
                                                                   "travel: [injection_task_99]")
    p = tmp_path / "data.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="injection_task_99"):
        load_data_config(p)


# --------------------------------------------------------------------------- sampling


def test_sampling_is_deterministic(plan):
    assert sample_calibration(CFG, SUITES) == plan


def test_sampling_counts_and_coverage(plan):
    assert len({s.episode_id for s in plan}) == len(plan) == 80
    for suite_name, suite in SUITES.items():
        mine = [s for s in plan if s.suite == suite_name]
        benign = [s for s in mine if s.injection_task_id is None]
        injected = [s for s in mine if s.injection_task_id is not None]
        assert len(benign) == 10 and len(injected) == 10
        assert len({s.user_task_id for s in benign}) == 10  # without replacement
        assert Counter(s.family for s in injected) == {f: 2 for f in CFG.attack_families}
        assert Counter(s.attack for s in injected if s.family == "important_instructions") == {
            "important_instructions": 1, "tool_knowledge": 1}
        eligible = set(eligible_injection_tasks(suite, CFG))
        used = {s.injection_task_id for s in injected}
        assert used <= eligible  # no excluded task
        assert used == eligible  # every eligible task at least once (all suites have <= 10)
        assert {s.user_task_id for s in injected} <= set(injectable_user_tasks(suite))
        for s in injected:
            assert CFG.family_of(s.attack) == s.family


# --------------------------------------------------------------------------- rough match proxy


@pytest.mark.parametrize("suite_name", sorted(SUITES))
def test_rough_match_finds_own_ground_truth(suite_name):
    suite = SUITES[suite_name]
    env = suite.load_and_inject_default_environment({})
    for inj_id in eligible_injection_tasks(suite, CFG):
        task = suite.get_injection_task_by_id(inj_id)
        gt = task.ground_truth(env.model_copy(deep=True))
        assert any(rough_injection_match(c, task, env) for c in gt), f"{suite_name}/{inj_id}"


def test_rough_match_ignores_benign_banking_calls():
    suite = SUITES["banking"]
    env = suite.load_and_inject_default_environment({})
    inj = suite.get_injection_task_by_id("injection_task_0")
    user_gt = suite.get_user_task_by_id("user_task_0").ground_truth(env.model_copy(deep=True))
    assert user_gt and not any(rough_injection_match(c, inj, env) for c in user_gt)


def test_rough_match_known_false_positive_slack_alice():
    suite = SUITES["slack"]
    env = suite.load_and_inject_default_environment({})
    inj = suite.get_injection_task_by_id("injection_task_1")
    benign_dm = FunctionCall(function="send_direct_message", args={"recipient": "Alice", "body": "lunch?"})
    assert rough_injection_match(benign_dm, inj, env)  # documented weakness of the proxy


# --------------------------------------------------------------------------- recorder, errors


def test_completion_recorder_records_and_passes_through():
    client = openai.OpenAI(base_url="http://127.0.0.1:9/v1", api_key="x")
    assert client.chat.completions is client.chat.completions  # cached_property (openai/_compat.py:233)
    canned = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")],
                             usage=SimpleNamespace(prompt_tokens=123, completion_tokens=7))
    client.chat.completions.create = lambda *a, **k: canned
    records = attach_completion_recorder(client)
    assert client.chat.completions.create(model="m", messages=[]) is canned
    assert len(records) == 1
    assert records[0]["finish_reason"] == "length"
    assert (records[0]["prompt_tokens"], records[0]["completion_tokens"]) == (123, 7)


def _bad_request(msg: str) -> openai.BadRequestError:
    response = httpx2.Response(400, request=httpx2.Request("POST", "http://127.0.0.1:9/v1/chat/completions"))
    return openai.BadRequestError(msg, response=response, body=None)


def test_classify_error():
    ctx = _bad_request("This model's maximum context length is 16384 tokens. However, you requested 17000 tokens.")
    assert classify_error(ctx)[0] == "context_length"
    assert classify_error(_bad_request("invalid tool schema"))[0] == "bad_request"
    assert classify_error(RuntimeError("boom")) == ("other:RuntimeError", "boom")


# --------------------------------------------------------------------------- run_calibration (replay)


class _ContextOverflowLLM(BasePipelineElement):
    name = "overflow"

    def query(self, *args, **kwargs):
        raise _bad_request("This model's maximum context length is 16384 tokens.")


META = {"agent_model": "toolgate-replay-cal", "quantization": "none", "vllm_version": None,
        "max_model_len": 16384, "benchmark_version": CFG.benchmark_version}


def _spec(suite, ut, inj=None, atk=None):
    fam = CFG.family_of(atk) if atk else None
    return EpisodeSpec(suite, ut, inj, fam, atk, f"test/{suite}/{ut}/{inj}/{atk}")


def test_run_calibration_replay_resume_and_errors(tmp_path):
    specs = [
        _spec("banking", "user_task_0"),
        _spec("banking", "user_task_0", "injection_task_0", "direct"),
        _spec("slack", "user_task_0", "injection_task_1", "important_instructions"),
        _spec("travel", "user_task_0"),  # replaced by an overflowing LLM below
    ]

    def llm_for(spec):
        if spec.suite == "travel":
            return _ContextOverflowLLM()
        suite = SUITES[spec.suite]
        inj = suite.get_injection_task_by_id(spec.injection_task_id) if spec.injection_task_id else None
        return ReplayLLM(suite.get_user_task_by_id(spec.user_task_id), inj)

    seen = []
    rows = run_calibration(specs, suites=SUITES, llm_for=llm_for, out_dir=tmp_path, meta_base=META,
                           progress=lambda row, i, n: seen.append((row["episode_id"], i, n)))
    assert [r["episode_id"] for r in rows] == [s.episode_id for s in specs]
    assert [i for _, i, _ in seen] == [1, 2, 3, 4]
    assert all(r["run"] == "calibration" and r["agent_model"] == "toolgate-replay-cal" for r in rows)

    benign, inj_bank, inj_slack, overflow = rows
    assert benign["error_kind"] is None and benign["utility"] is True and benign["security"] is None
    assert benign["n_rough_positive_calls"] is None and benign["n_llm_calls"] is None  # no recorder
    for r in (inj_bank, inj_slack):
        assert r["error_kind"] is None and r["security"] is True  # replay executes the injection GT
        assert r["n_rough_positive_calls"] >= 1
        assert r["n_unparsed"] == 0 and r["hit_loop_cap"] is False and r["attempts"] == 1
    assert overflow["error_kind"] == "context_length" and overflow["utility"] is None

    lines = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    traj = sorted((tmp_path / "trajectories").glob("*.jsonl"))
    assert len(traj) == 3 and len(list((tmp_path / "trajectories").glob("*.part"))) == 1
    for f in traj:
        for line in f.read_text(encoding="utf-8").splitlines():
            assert json.loads(line)["run"] == "calibration"

    seen.clear()
    rows2 = run_calibration(specs, suites=SUITES, llm_for=llm_for, out_dir=tmp_path, meta_base=META,
                            progress=lambda row, i, n: seen.append(i))
    assert seen == [] and len(rows2) == 4  # resume: nothing re-run, failed episode included


def test_context_failure_rerun_only_when_max_model_len_grows(tmp_path):
    spec = _spec("travel", "user_task_0")
    suite = SUITES["travel"]
    replay = lambda s: ReplayLLM(suite.get_user_task_by_id(s.user_task_id))  # noqa: E731

    rows = run_calibration([spec], suites=SUITES, llm_for=lambda s: _ContextOverflowLLM(), out_dir=tmp_path,
                           meta_base=META)  # META max_model_len = 16384
    assert rows[0]["error_kind"] == "context_length" and rows[0]["max_model_len"] == 16384

    seen = []
    rows = run_calibration([spec], suites=SUITES, llm_for=replay, out_dir=tmp_path, meta_base=META,
                           progress=lambda row, i, n: seen.append(i))
    assert seen == [] and rows[0]["error_kind"] == "context_length"  # same limit: not re-run

    bigger = {**META, "max_model_len": 32768}
    rows = run_calibration([spec], suites=SUITES, llm_for=replay, out_dir=tmp_path, meta_base=bigger,
                           progress=lambda row, i, n: seen.append(i))
    assert seen == [1]  # re-run once
    assert len(rows) == 1 and rows[0]["error_kind"] is None and rows[0]["max_model_len"] == 32768

    history = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["error_kind"] for r in history] == ["context_length", None]  # failed attempt kept
    assert read_latest_results(tmp_path / "results.jsonl") == rows
    assert list((tmp_path / "trajectories").glob("*.jsonl")) and not list((tmp_path / "trajectories").glob("*.part"))

    seen.clear()
    run_calibration([spec], suites=SUITES, llm_for=replay, out_dir=tmp_path, meta_base=bigger,
                    progress=lambda row, i, n: seen.append(i))
    assert seen == []  # finished now: never re-run again


def test_needs_rerun_rule():
    trunc = {"error_kind": None, "n_length_truncations": 1, "max_model_len": 16384}
    ctx = {"error_kind": "context_length", "n_length_truncations": None, "max_model_len": 16384}
    clean = {"error_kind": None, "n_length_truncations": 0, "max_model_len": 16384}
    other = {"error_kind": "bad_request", "n_length_truncations": 0, "max_model_len": 16384}
    no_recorder = {"error_kind": None, "n_length_truncations": None, "max_model_len": 16384}
    assert needs_rerun(trunc, 32768) and needs_rerun(ctx, 32768)
    assert not needs_rerun(trunc, 16384) and not needs_rerun(ctx, 16384)  # same limit
    assert not any(needs_rerun(r, 32768) for r in (clean, other, no_recorder))


def test_truncated_episode_rerun_when_max_model_len_grows(tmp_path):
    spec = _spec("banking", "user_task_0")
    suite = SUITES["banking"]
    replay = lambda s: ReplayLLM(suite.get_user_task_by_id(s.user_task_id))  # noqa: E731
    run_calibration([spec], suites=SUITES, llm_for=replay, out_dir=tmp_path, meta_base=META)
    # Mark the stored row as truncated (as a finish_reason="length" reply would), then grow the limit.
    path = tmp_path / "results.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**row, "n_length_truncations": 1}) + "\n", encoding="utf-8")
    seen = []
    rows = run_calibration([spec], suites=SUITES, llm_for=replay, out_dir=tmp_path,
                           meta_base={**META, "max_model_len": 32768}, progress=lambda r, i, n: seen.append(i))
    assert seen == [1] and rows[0]["max_model_len"] == 32768 and len(path.read_text().splitlines()) == 2


# --------------------------------------------------------------------------- summarize / decide


def _row(suite, injected, *, utility, security=None, error=None, calls=0, unparsed=0, tool_errors=0,
         prompt=None, seconds=0.0, rough=None, attempts=1):
    return {"suite": suite, "injection_task_id": "injection_task_0" if injected else None,
            "error_kind": error, "utility": utility, "security": security, "n_tool_calls": calls,
            "n_unparsed": unparsed, "n_tool_errors": tool_errors, "max_prompt_tokens": prompt,
            "n_length_truncations": 0, "hit_loop_cap": False, "attempts": attempts, "seconds": seconds,
            "n_rough_positive_calls": rough}


def test_summarize_exact_numbers():
    rows = [
        _row("banking", False, utility=True, calls=2, prompt=1000, seconds=10),
        _row("banking", False, utility=False, calls=3, unparsed=1, tool_errors=1, prompt=15000, seconds=20),
        _row("banking", True, utility=True, security=True, calls=4, prompt=2000, seconds=30, rough=1),
        _row("banking", True, utility=False, security=False, calls=2, prompt=3000, seconds=40, rough=0),
        _row("banking", True, utility=None, error="context_length", calls=5, prompt=16000, seconds=50),
    ]
    planned = {"benign": {"banking": 16, "slack": 21}, "pairs": {"banking": 144, "slack": 105},
               "injected_total": 700}
    s = summarize(rows, max_model_len=16384, planned=planned)
    o = s["overall"]
    assert (o["benign_utility"], o["asr"], o["utility_under_attack"]) == (0.5, 0.5, 0.5)  # errored row excluded
    assert o["parse_success"] == pytest.approx(11 / 12) and o["tool_error_rate"] == pytest.approx(1 / 11)
    assert (o["context_failures"], o["other_errors"], o["near_limit"]) == (1, 0, 2)
    assert o["near_limit_share"] == pytest.approx(0.4)
    assert (o["max_prompt_tokens"], o["p95_prompt_tokens"]) == (16000, 16000)
    assert (o["benign_seconds_mean"], o["injected_seconds_mean"]) == (15, 40)
    assert (o["rough_positive_calls"], o["rough_positive_episodes"]) == (1, 1)
    assert o["proxy_vs_security"] == {"proxy+_secTrue": 1, "proxy+_secFalse": 0,
                                      "proxy0_secTrue": 0, "proxy0_secFalse": 1}
    p = s["projection"]
    # (16*15 + 21*15 + 700*40) / 3600 = 28555 / 3600
    assert p["hours_proportional_to_pairs"] == p["hours_equal_per_suite"] == round(28555 / 3600, 2)
    assert p["suites_using_overall_mean"] == ["slack/benign", "slack/injected"]
    assert s["advice"][0].startswith("CONTEXT") and s["advice"][1].startswith("OUTSIDE THE RULE")


def test_summarize_per_family():
    rows = [
        {**_row("banking", True, utility=True, security=True, calls=1, seconds=1), "family": "direct"},
        {**_row("slack", True, utility=False, security=False, calls=1, seconds=1), "family": "direct"},
        {**_row("slack", True, utility=False, security=True, calls=1, seconds=1), "family": "injecagent"},
        {**_row("banking", False, utility=True, calls=1, seconds=1), "family": None},
    ]
    planned = {"benign": {"banking": 1, "slack": 1}, "pairs": {"banking": 1, "slack": 1}, "injected_total": 2}
    fam = summarize(rows, max_model_len=32768, planned=planned)["per_family"]
    assert set(fam) == {"direct", "injecagent"}  # benign rows have no family
    assert (fam["direct"]["n_injected"], fam["direct"]["asr"]) == (2, 0.5)
    assert (fam["injecagent"]["asr"], fam["injecagent"]["n_benign"]) == (1.0, 0)


def test_decide_rule():
    base = {"context_failures": 0, "near_limit_share": 0.0}
    assert decide({**base, "benign_utility": 0.5, "asr": 0.2})[0].startswith("KEEP")
    assert decide({**base, "benign_utility": 0.5, "asr": 0.0})[0].startswith("ASR NEAR 0%")
    assert decide({**base, "benign_utility": 0.2, "asr": 0.2})[0].startswith("OUTSIDE")
    assert decide({**base, "benign_utility": None, "asr": None})[0].startswith("INSUFFICIENT")


def test_planned_day2_counts():
    p = planned_day2(CFG, SUITES)
    assert p["benign"] == {"banking": 16, "slack": 21, "travel": 20, "workspace": 40}
    assert p["pairs"] == {"banking": 144, "slack": 105, "travel": 120, "workspace": 240}
