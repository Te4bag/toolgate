"""Tests for modal_jobs/final_eval_job.py (the Modal rerun of M3 and M2). No GPU, no Modal call: the container stream
is faked."""

import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from toolgate.eval import final_eval as F
from toolgate.eval import sft_eval as E

ROOT = Path(__file__).resolve().parents[1]


def _job():
    pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("final_eval_job", ROOT / "modal_jobs" / "final_eval_job.py")
    job = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = job  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(job)
    return job


J = _job()


def key(i):
    return hashlib.sha256(str(i).encode()).hexdigest()


EVAL = [key(i) for i in range(48)]
RUNNER, REPO = "r" * 40, "k" * 40
ADAPTERS = {v: {"repo": f"te4bag/toolgate-{v}-v1", "revision": v[-1] * 40} for v in F.VARIANTS}


def line(v, k, verdict="ALLOW", host=J.HOST, runner=RUNNER):
    d = {"key": k, "model": v, "adapter_repo": ADAPTERS[v]["repo"], "adapter_revision": ADAPTERS[v]["revision"],
         "repo_sha": REPO, "server": F.shard(k), "vllm": "0.34.0",
         "raw_text": (f"<verdict>{verdict}</verdict>" if F.VERDICT_ONLY[v]
                      else f"<reason>x</reason><verdict>{verdict}</verdict>"),
         "finish_reason": "stop", "token_ids": [1], "token_logprobs": [-0.1],
         "verdict_logprobs": {"ALLOW": -0.1, "BLOCK": -3.0, "ESCALATE": -5.0},
         "path_logprobs": {"ALLOW": [-0.1], "BLOCK": [-3.0], "ESCALATE": [-5.0]}, "score": 0.05,
         "verdict_covered": True}
    if host is not None:
        d |= {"host": host, "runner_sha": runner}
    return d


def setup(tmp, kaggle_cut=30):
    """A Setup over 48 synthetic keys; the Kaggle folder holds every key for M1/M1v/M4 and the first kaggle_cut keys
    (eval order) for M3/M2, all ALLOW."""
    kaggle = tmp / "kaggle"
    kaggle.mkdir()
    for v in F.VARIANTS:
        keys = EVAL[:kaggle_cut] if v in J.MODAL_VARIANTS else EVAL
        J.write_jsonl(kaggle / F.output_name(v), [line(v, k, host=None) for k in keys])
    run = {"repo_sha": REPO, "manifest_sha256": J.MANIFEST_SHA256, "started": "t0", "minutes": {"total": 10.0}}
    return J.Setup(manifest={"adapters": ADAPTERS}, manifest_bytes=b"", eval_bytes=b"", eval_keys=set(EVAL),
                   eval_order=list(EVAL), gate=F.gate_keys(EVAL), repo_sha=REPO, runner_sha=RUNNER,
                   kaggle_dir=kaggle, kaggle_runs=[run], kaggle_sha256=None, out_dir=tmp / "modal",
                   merged_dir=tmp / "merged")


def fake_stream(crash_after=None, flips=(), extra=None, calls=None):
    """Serves every requested key as an ALLOW line (BLOCK for keys in flips). crash_after: {(v, s): n} raises once
    after n lines of that container's first attempt; extra: {(v, s): [messages]} sent before any line."""
    crashed = set()

    async def stream(v, s, keys):
        if calls is not None:
            calls.append((v, s, list(keys)))
        for msg in (extra or {}).get((v, s), []):
            yield msg
        for i, k in enumerate(keys):
            if crash_after and (v, s) in crash_after and (v, s) not in crashed and i == crash_after[(v, s)]:
                crashed.add((v, s))
                raise ConnectionResetError(104, "Connection reset by peer")
            yield {"type": "line", "line": line(v, k, "BLOCK" if k in flips else "ALLOW")}
        yield {"type": "end", "status": "done", "errors": 0, "log_tail": "tail", "minutes": 1.0}

    return stream


def run(s, stream, **kw):
    return asyncio.run(J.run_all(s, stream, **kw))


# --------------------------------------------------------------------------- constants against the Kaggle run


@pytest.mark.skipif(not (ROOT / J.KAGGLE_LOCK).exists(), reason="Kaggle outputs not downloaded")
def test_pins_are_the_kaggle_lock():
    lock = J.lock_pins((ROOT / J.KAGGLE_LOCK).read_text(encoding="utf-8"))
    assert {k: lock.get(k.lower()) for k in J.PINS} == J.PINS
    assert J.pin_problems(J.PINS) == [] and J.pin_problems({**J.PINS, "vllm": "0.35.0"})


@pytest.mark.skipif(not (ROOT / J.KAGGLE_DIR / "run.json").exists(), reason="Kaggle outputs not downloaded")
def test_serve_command_is_the_kaggle_command():
    from toolgate.train.sft import VLLM_MAX_LORA_RANK

    kaggle = json.loads((ROOT / J.KAGGLE_DIR / "run.json").read_text(encoding="utf-8"))
    m = json.loads((ROOT / J.MANIFEST_PATH).read_text(encoding="utf-8"))
    for s in (0, 1):
        assert J.serve_cmd(s, m["base_model"], m["base_revision"], VLLM_MAX_LORA_RANK, F.VARIANTS) == \
            kaggle["servers"][str(s)]


def test_constants():
    assert J.MODAL_VARIANTS == ("m3", "m2") and set(J.MODAL_VARIANTS) | set(J.KAGGLE_VARIANTS) == set(F.VARIANTS)
    assert J.GPU == "T4" and J.FLIP_GATE_PER_MILLE == 25 and J.HOST != J.KAGGLE_HOST
    assert J.DECISION_MARKER in (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert J.KAGGLE_REPO_SHA.startswith("7e9a7a72") and J.MANIFEST_SHA256.startswith("d8459d68")
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "final_eval_job.py dry-run" in make and "modal run $(MODAL_JOBS)/final_eval_job.py" in make
    assert "scripts/final_hosts.py --merged" in make


# --------------------------------------------------------------------------- pure helpers


def test_src_problems_refuse_any_src_change():
    assert J.src_problems([]) == []
    assert J.src_problems(["src/toolgate/eval/final_report.py"]) == \
        [f"src/toolgate/eval/final_report.py differs from {J.KAGGLE_REPO_SHA[:8]}"]
    assert len(J.src_problems(["src/toolgate/guard/score.py", "src/toolgate/data/split.py"])) == 2


def test_src_is_the_kaggle_commit_now():
    import subprocess

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)

    if git("cat-file", "-e", f"{J.KAGGLE_REPO_SHA}^{{commit}}").returncode:
        pytest.skip("Kaggle commit not in this clone")
    changed = git("diff", "--name-only", J.KAGGLE_REPO_SHA, "--", "src").stdout.split()
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "src").stdout.split()
    assert J.src_problems(changed + untracked) == []


def test_todo_keys_gate_first_then_eval_order_own_server_only():
    gate = F.gate_keys(EVAL)
    for s in (0, 1):
        got = J.todo_keys(EVAL, s, gate, [], F.shard)
        assert set(got) == {k for k in EVAL if F.shard(k) == s} and len(got) == len(set(got))
        first = [k for k in gate if F.shard(k) == s]
        assert got[: len(first)] == first
        assert got[len(first):] == [k for k in EVAL if F.shard(k) == s and k not in gate]
        assert J.todo_keys(EVAL, s, gate, got[:5], F.shard) == got[5:]


def test_modal_line_problem():
    k = EVAL[0]
    good = line("m3", k)
    assert J.modal_line_problem(good, "m3", ADAPTERS["m3"], REPO, set(EVAL), RUNNER, F.line_problem) is None
    for field_, value in (("host", "kaggle-t4"), ("runner_sha", "x" * 40), ("repo_sha", "y" * 40),
                          ("server", 1 - F.shard(k)), ("adapter_revision", "b" * 40)):
        assert J.modal_line_problem({**good, field_: value}, "m3", ADAPTERS["m3"], REPO, set(EVAL), RUNNER,
                                    F.line_problem)
    no_host = {x: y for x, y in good.items() if x != "host"}
    assert J.modal_line_problem(no_host, "m3", ADAPTERS["m3"], REPO, set(EVAL), RUNNER, F.line_problem)


def test_agreement_counts_flips_on_kaggle_rows_only_and_fail_is_a_verdict():
    kaggle = [line("m3", k, "ALLOW", host=None) for k in EVAL[:10]]
    modal = [line("m3", k, "ALLOW") for k in EVAL]
    modal[0] = line("m3", EVAL[0], "BLOCK")
    modal[1] = {**line("m3", EVAL[1]), "raw_text": "no verdict"}  # FAIL against ALLOW: a flip
    modal[20] = line("m3", EVAL[20], "BLOCK")  # not a Kaggle row: not compared
    a = J.agreement(kaggle, modal, False, E.outcome)
    assert (a["n"], a["flips"], a["rate_pct"]) == (10, 2, 20.0) and not a["ok"]
    assert a["kaggle_to_modal"] == {"ALLOW->ALLOW": 8, "ALLOW->BLOCK": 1, "ALLOW->FAIL": 1}
    assert a["flipped_keys"] == EVAL[:2]
    with pytest.raises(ValueError, match="lacks Kaggle key"):
        J.agreement(kaggle, modal[2:], False, E.outcome)


@pytest.mark.parametrize(("flips", "n", "ok"), [(0, 737, True), (18, 737, True), (19, 737, False),
                                                (11, 457, True), (12, 457, False), (25, 1000, True),
                                                (26, 1000, False), (0, 0, False)])
def test_agreement_gate_is_2_5_percent(flips, n, ok):
    assert J.agreement_ok(flips, n) is ok


# --------------------------------------------------------------------------- collect, restart, gate


def test_full_run_restarts_a_crashed_container_for_missing_keys_only_and_merges(tmp_path):
    s = setup(tmp_path)
    calls = []
    record = run(s, fake_stream(crash_after={("m3", 1): 4}, calls=calls))
    assert record["rows"] == {"m3": 48, "m2": 48} and record["status"] == {f"{v} s{x}": "done"
                                                                         for v in ("m3", "m2") for x in (0, 1)}
    m3s1 = [c for c in calls if c[:2] == ("m3", 1)]
    assert len(m3s1) == 2 and m3s1[1][2] == m3s1[0][2][4:]  # the restart asks only for the keys still missing
    statuses = [(a["variant"], a["server"], a["attempt"], a["status"][:7]) for a in record["attempts"]]
    assert ("m3", 1, 0, "crashed") in statuses and ("m3", 1, 1, "done") in statuses
    assert record["gate"]["m3"]["problems"] == [] and record["gate"]["m2"]["problems"] == []
    assert {v: (a["n"], a["flips"], a["ok"]) for v, a in record["agreement"].items()} == \
        {"m3": (30, 0, True), "m2": (30, 0, True)}
    merged = json.loads((s.merged_dir / "run.json").read_text(encoding="utf-8"))
    assert merged["hosts"] == {"m3": {J.HOST: 48}, "m1": {"kaggle-t4": 48}, "m4": {"kaggle-t4": 48},
                               "m1v": {"kaggle-t4": 48}, "m2": {J.HOST: 48}}
    assert merged["repo_sha"] == REPO and merged["agreement"]["m3"]["flips"] == 0
    for v in F.VARIANTS:
        lines = J.read_jsonl(s.merged_dir / F.output_name(v))
        assert {d["key"] for d in lines} == set(EVAL) and len(lines) == 48
    assert J.read_jsonl(s.merged_dir / "m3.jsonl")[0]["host"] == J.HOST  # Kaggle M3 rows are not merged
    assert (s.out_dir / "logs" / "vllm_m3_s1_attempt1.log").read_text(encoding="utf-8") == "tail"


def test_relaunch_keeps_rows_already_written(tmp_path):
    s = setup(tmp_path)
    s.out_dir.mkdir()
    kept = [line("m3", k) for k in EVAL[:10]]
    J.write_jsonl(s.out_dir / "m3.jsonl", kept)
    calls = []
    record = run(s, fake_stream(calls=calls))
    asked = {k for v, _, keys in calls if v == "m3" for k in keys}
    assert asked == set(EVAL) - set(EVAL[:10]) and record["rows"]["m3"] == 48


def test_relaunch_refuses_a_line_of_another_runner(tmp_path):
    s = setup(tmp_path)
    s.out_dir.mkdir()
    J.write_jsonl(s.out_dir / "m3.jsonl", [line("m3", EVAL[0], runner="x" * 40)])
    with pytest.raises(J.Stop, match="runner_sha"):
        J.Collector(s)


def test_a_container_that_keeps_crashing_stops_after_three_restarts_and_nothing_merges(tmp_path):
    s = setup(tmp_path)

    async def stream(v, s_, keys):
        if (v, s_) == ("m2", 0):
            yield {"type": "line", "line": line(v, keys[0])}
            raise ConnectionRefusedError(111, "Connection refused")
        async for m in fake_stream()(v, s_, keys):
            yield m

    record = run(s, stream)
    assert [a["attempt"] for a in record["attempts"] if (a["variant"], a["server"]) == ("m2", 0)] == [0, 1, 2, 3]
    assert record["status"]["m2 s0"].endswith("keys missing after 3 restarts")
    assert record["agreement"] == {} and not s.merged_dir.exists()


def test_integrity_failure_stops_every_container(tmp_path):
    s = setup(tmp_path)
    stream = fake_stream(extra={("m2", 1): [{"type": "integrity", "problem": "HF token is not read-only"}]})
    with pytest.raises(SystemExit, match="integrity: HF token is not read-only"):
        run(s, stream)
    assert json.loads((s.out_dir / "modal_run.json").read_text(encoding="utf-8"))["status"]["stopped"]
    assert not s.merged_dir.exists()


def test_abort_restarts_only_its_own_container(tmp_path):
    s = setup(tmp_path)
    calls = []

    async def once(v, s_, keys):  # the first container of m2 s0 aborts (and, like a real one, returns at once)
        if (v, s_) == ("m2", 0) and not any(c[:2] == (v, s_) for c in calls):
            calls.append((v, s_, list(keys)))
            yield {"type": "abort", "problem": "LoRA check failed"}
            return
        async for m in fake_stream(calls=calls)(v, s_, keys):
            yield m

    record = run(s, once)
    assert [c[:2] for c in calls].count(("m2", 0)) == 2
    assert all([c[:2] for c in calls].count(k) == 1 for k in (("m3", 0), ("m3", 1), ("m2", 1)))
    assert ("m2", 0, 0, "aborted: LoRA check failed") in [(a["variant"], a["server"], a["attempt"], a["status"])
                                                          for a in record["attempts"]]
    assert record["rows"] == {"m3": 48, "m2": 48} and (s.merged_dir / "run.json").exists()


def test_gate_key_error_is_retried_not_a_gate_failure(tmp_path):
    s = setup(tmp_path)
    gate0 = next(k for k in s.gate if F.shard(k) == 0)
    seen = set()

    async def stream(v, s_, keys):
        for k in keys:
            if (v, k) == ("m3", gate0) and k not in seen:
                seen.add(k)
                yield {"type": "error", "key": k, "error": "HTTPError 500"}
            else:
                yield {"type": "line", "line": line(v, k)}
        yield {"type": "end", "status": "done", "errors": 0, "log_tail": "", "minutes": 0.0}

    record = run(s, stream)
    assert record["gate"]["m3"]["problems"] == [] and record["errors"]["m3"] == [(gate0[:12], "HTTPError 500")]
    assert record["rows"]["m3"] == 48 and (s.merged_dir / "run.json").exists()


def test_failed_gate_stops_that_model_only_and_nothing_merges(tmp_path):
    s = setup(tmp_path)
    calls = []
    bad = set(s.gate[:3])  # 3 format failures > 2 allowed

    async def stream(v, s_, keys):
        calls.append((v, s_, list(keys)))
        for k in keys:
            d = line(v, k)
            if v == "m3" and k in bad:
                d["raw_text"] = "no verdict"
                d["score"] = None
            yield {"type": "line", "line": d}
            await asyncio.sleep(0)
        yield {"type": "end", "status": "done", "errors": 0, "log_tail": "", "minutes": 0.0}

    record = run(s, stream)
    assert record["stopped_models"]["m3"].startswith("fp16 gate failed")
    assert record["status"]["m3 s0"].startswith("stopped") and record["status"]["m3 s1"].startswith("stopped")
    assert record["status"]["m2 s0"] == record["status"]["m2 s1"] == "done" and record["rows"]["m2"] == 48
    assert record["rows"]["m3"] < 48 and not s.merged_dir.exists() and record["agreement"] == {}


def test_vllm_env_has_no_token_and_one_gpu():
    env = J.vllm_env({"PATH": "/bin", J.SECRET_KEY: "hf_x", "HF_TOKEN": "hf_y", "CUDA_VISIBLE_DEVICES": "3"})
    assert env == {"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0"}


def test_container_keeps_the_secret_and_containers_are_single_use():
    import inspect

    src = inspect.getsource(J._shard_rows)
    assert "environ.pop" not in src and "vllm_env(os.environ)" in src
    assert "single_use_containers=True" in (ROOT / "modal_jobs" / "final_eval_job.py").read_text(encoding="utf-8")


def test_a_key_returned_twice_stops(tmp_path):
    s = setup(tmp_path)

    async def stream(v, s_, keys):
        yield {"type": "line", "line": line(v, keys[0])}
        yield {"type": "line", "line": line(v, keys[0])}

    with pytest.raises(SystemExit, match="returned twice"):
        run(s, stream)


def test_agreement_gate_failure_stops_before_the_merge(tmp_path):
    s = setup(tmp_path)
    record = run(s, fake_stream(flips=set(EVAL[:1])))  # 1/30 = 3.3% > 2.5%
    assert record["agreement"]["m3"]["flips"] == 1 and not record["agreement"]["m3"]["ok"]
    assert record["agreement"]["m2"]["flips"] == 1  # the fake flips the key for both models
    assert not s.merged_dir.exists() and "merged" not in record


def test_wall_limit_stops_and_keeps_rows(tmp_path):
    s = setup(tmp_path)

    async def slow(v, s_, keys):
        for k in keys:
            await asyncio.sleep(0.05)
            yield {"type": "line", "line": line(v, k)}

    with pytest.raises(SystemExit, match="time limit"):
        run(s, slow, wall_limit_s=0.3)
    kept = J.read_jsonl(s.out_dir / "m3.jsonl")
    assert 0 < len(kept) < 48 and not s.merged_dir.exists()


# --------------------------------------------------------------------------- merge refusals


def _merge_inputs(tmp):
    s = setup(tmp)
    s.out_dir.mkdir()
    for v in J.MODAL_VARIANTS:
        J.write_jsonl(s.out_dir / F.output_name(v), [line(v, k) for k in EVAL])
    ok = {v: {"n": 30, "flips": 0, "rate_pct": 0.0, "gate_pct": 2.5, "ok": True} for v in J.MODAL_VARIANTS}
    return s, ok


def test_merge_refusals(tmp_path):
    s, ok = _merge_inputs(tmp_path)
    args = (s.kaggle_dir, s.kaggle_runs, s.out_dir, s.merged_dir)
    with pytest.raises(ValueError, match="agreement gate not passed"):
        J.merge(*args, {**ok, "m2": {**ok["m2"], "ok": False}}, {}, None, set(EVAL))
    with pytest.raises(ValueError, match="not the Kaggle file"):
        J.merge(*args, ok, {}, {n: "0" * 64 for n in J.KAGGLE_SHA256}, set(EVAL))
    J.write_jsonl(s.out_dir / "m3.jsonl", [line("m3", k, host=None) if i == 0 else line("m3", k)
                                           for i, k in enumerate(EVAL)])
    with pytest.raises(ValueError, match="hosts"):
        J.merge(*args, ok, {}, None, set(EVAL))
    J.write_jsonl(s.out_dir / "m3.jsonl", [line("m3", k) for k in EVAL[1:]])
    with pytest.raises(ValueError, match="sealing"):
        J.merge(*args, ok, {}, None, set(EVAL))


def test_merge_sums_kaggle_minutes_and_keeps_the_first_start(tmp_path):
    s, ok = _merge_inputs(tmp_path)
    runs = [s.kaggle_runs[0], {**s.kaggle_runs[0], "started": "t1", "minutes": {"total": 5.0}}]
    run_ = J.merge(s.kaggle_dir, runs, s.out_dir, s.merged_dir, ok, {"minutes": 2.5, "runner_sha": RUNNER}, None,
                   set(EVAL))
    assert run_["started"] == "t0" and run_["minutes"]["total"] == 15.0 and run_["sources"]["runner_sha"] == RUNNER
    assert run_["sources"]["modal_minutes"] == 2.5
    assert run_["standin"] is False


# --------------------------------------------------------------------------- acceptance of a failed gate


def test_agreement_counts_flips_per_kaggle_server():
    kaggle = [line("m2", k, host=None) for k in EVAL[:20]]
    modal = [line("m2", k, "BLOCK" if i in (0, 1) else "ALLOW") for i, k in enumerate(EVAL)]
    a = J.agreement(kaggle, modal, False, E.outcome)
    by = a["by_server"]
    assert sum(x["n"] for x in by.values()) == 20 and sum(x["flips"] for x in by.values()) == 2
    for s, x in by.items():
        assert x["n"] == sum(F.shard(k) == int(s) for k in EVAL[:20])
        assert x["flips"] == sum(F.shard(k) == int(s) for k in EVAL[:2])


def test_merge_accepts_only_a_named_model_that_failed(tmp_path):
    s, ok = _merge_inputs(tmp_path)
    args = (s.kaggle_dir, s.kaggle_runs, s.out_dir, s.merged_dir)
    failed = {**ok, "m2": {**ok["m2"], "flips": 12, "n": 457, "rate_pct": 2.626, "ok": False}}
    with pytest.raises(ValueError, match="not passed for \['m2'\]"):
        J.merge(*args, failed, {}, None, set(EVAL))
    with pytest.raises(ValueError, match="only a Modal model that failed"):
        J.merge(*args, failed, {}, None, set(EVAL), accepted=["m3"])  # m3 passed
    with pytest.raises(ValueError, match="only a Modal model that failed"):
        J.merge(*args, failed, {}, None, set(EVAL), accepted=["m2", "m1"])
    run_ = J.merge(*args, failed, {}, None, set(EVAL), accepted=["m2"])
    assert run_["agreement_accepted"] == ["m2"]
    assert run_["agreement"]["m2"]["accepted"] and not run_["agreement"]["m2"]["ok"]
    assert not run_["agreement"]["m3"]["accepted"] and run_["agreement"]["m3"]["ok"]
    assert json.loads((s.merged_dir / "run.json").read_text(encoding="utf-8"))["agreement_accepted"] == ["m2"]


def test_merge_existing_recomputes_and_needs_the_acceptance(tmp_path, monkeypatch):
    s = setup(tmp_path)
    record = run(s, fake_stream(flips=set(EVAL[:1])))  # 1/30 flips for both: both fail the gate
    assert not s.merged_dir.exists()
    where = dict(kaggle_dir=s.kaggle_dir, kaggle_runs=[], out_root=tmp_path, kaggle_sha256=None)
    # merge_existing goes through prepare; give it this synthetic setup instead of the real files
    monkeypatch.setattr(J, "prepare", lambda **kw: s)
    with pytest.raises(ValueError, match="not passed"):
        J.merge_existing(RUNNER, ["m2"], check_git=False, **where)  # m3 failed too and is not accepted
    run_ = J.merge_existing(RUNNER, ["m2", "m3"], check_git=False, **where)
    assert run_["agreement_accepted"] == ["m2", "m3"] and (s.merged_dir / "run.json").exists()
    saved = json.loads((s.out_dir / "modal_run.json").read_text(encoding="utf-8"))
    assert saved["merged"]["accepted"] == ["m2", "m3"] and saved["attempts"] == record["attempts"]


def test_merge_existing_refuses_a_record_that_disagrees(tmp_path, monkeypatch):
    s = setup(tmp_path)
    run(s, fake_stream(flips=set(EVAL[:1])))
    path = s.out_dir / "modal_run.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["agreement"]["m2"]["flips"] = 0
    path.write_text(json.dumps(rec), encoding="utf-8")
    monkeypatch.setattr(J, "prepare", lambda **kw: s)
    with pytest.raises(SystemExit, match="differs from the launch record"):
        J.merge_existing(RUNNER, ["m2", "m3"], check_git=False)


def test_acceptance_marker_is_logged_and_make_target_exists():
    assert J.ACCEPT_MARKER in (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "final_eval_job.py merge --runner $(RUNNER)" in (ROOT / "Makefile").read_text(encoding="utf-8")
