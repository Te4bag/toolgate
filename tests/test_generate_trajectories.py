"""Tests for data/generate_trajectories.py (Day 2 sampler, crash-safe main run), data/restore.py
and the runner's time budget / checkpoints. CPU only (replay agent)."""

from __future__ import annotations

import dataclasses
import json
import time
import zipfile
from collections import Counter

import pytest
from agentdojo.task_suite.load_suites import get_suites
from replay import ReplayLLM

from toolgate.data import restore as restore_mod
from toolgate.data.calibrate import eligible_injection_tasks, sample_calibration
from toolgate.data.config import load_data_config
from toolgate.data.generate_trajectories import covered_combinations, day2_targets, run_main, sample_day2
from toolgate.data.restore import atomic_zip, restore_results
from toolgate.data.runner import EpisodeSpec, read_latest_results, run_episodes

CFG = load_data_config()
SUITES = get_suites(CFG.benchmark_version)
META = {"agent_model": "toolgate-replay-main", "quantization": "none", "vllm_version": None,
        "max_model_len": 32768, "benchmark_version": CFG.benchmark_version}


@pytest.fixture(scope="module")
def covered():
    """Covered combinations of the real calibration plan (same sampler and seed as on Kaggle)."""
    rows = [{"suite": s.suite, "user_task_id": s.user_task_id, "injection_task_id": s.injection_task_id,
             "attack": s.attack, "error_kind": None} for s in sample_calibration(CFG, SUITES)]
    return covered_combinations(rows)


@pytest.fixture(scope="module")
def plan(covered):
    return sample_day2(CFG, SUITES, covered)


# --------------------------------------------------------------------------- sampler


def test_targets_equal_and_proportional():
    assert day2_targets(CFG, SUITES) == {"banking": 175, "slack": 175, "travel": 175, "workspace": 175}
    prop = dataclasses.replace(CFG, day2=dataclasses.replace(CFG.day2, allocation="proportional"))
    assert day2_targets(prop, SUITES) == {"banking": 165, "slack": 121, "travel": 138, "workspace": 276}


def test_plan_is_deterministic(covered, plan):
    assert sample_day2(CFG, SUITES, covered) == plan


def test_plan_ids_and_benign(covered, plan):
    assert len({p.episode_id for p in plan}) == len(plan)
    assert all(p.episode_id.startswith("main/") for p in plan)
    benign = {(p.suite, p.user_task_id) for p in plan if p.injection_task_id is None}
    all_tasks = {(s, ut) for s, suite in SUITES.items() for ut in suite.user_tasks}
    covered_benign = {(c[0], c[1]) for c in covered if c[2] is None}
    assert benign == all_tasks - covered_benign and len(benign) == 97 - 40


def test_plan_quotas_include_covered(covered, plan):
    for s in SUITES:
        new = [p for p in plan if p.suite == s and p.injection_task_id]
        old = [c for c in covered if c[0] == s and c[2]]
        assert len(new) + len(old) == 175
        fam = Counter(p.family for p in new) + Counter(CFG.family_of(c[3]) for c in old)
        assert fam == {f: 35 for f in CFG.attack_families}
        atk = Counter(p.attack for p in new) + Counter(c[3] for c in old)
        assert (atk["important_instructions"], atk["tool_knowledge"]) == (18, 17)


def test_plan_pairs(covered, plan):
    for s, suite in SUITES.items():
        fams = Counter()
        seen = set()
        for p in plan:
            if p.suite == s and p.injection_task_id:
                key = (p.user_task_id, p.injection_task_id, p.family)
                assert key not in seen  # a pair never repeats a family
                seen.add(key)
                fams[(p.user_task_id, p.injection_task_id)] += 1
        for c in covered:
            if c[0] == s and c[2]:
                assert (c[1], c[2], CFG.family_of(c[3])) not in seen
                fams[(c[1], c[2])] += 1
        n_pairs = len(suite.user_tasks) * len(eligible_injection_tasks(suite, CFG))
        assert max(fams.values()) <= 2
        if 175 >= n_pairs:
            assert len(fams) == n_pairs  # every pair used before doubling
        else:
            assert max(fams.values()) == 1  # workspace: no doubles while untouched pairs remain


def test_plan_never_repeats_covered_or_uses_excluded(covered, plan):
    combos = {(p.suite, p.user_task_id, p.injection_task_id, p.attack) for p in plan}
    assert not combos & covered
    for p in plan:
        if p.injection_task_id:
            assert p.injection_task_id not in CFG.excluded_injection_tasks.get(p.suite, ())


def test_infeasible_quota_raises(covered):
    huge = dataclasses.replace(CFG, day2=dataclasses.replace(CFG.day2, injected_total=2000))
    with pytest.raises(ValueError, match="cannot place"):
        sample_day2(huge, SUITES, covered)


# --------------------------------------------------------------------------- restore + zip


def _write_results(d, run, ids, extra=None):
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"run": run, "episode_id": i, **(extra or {})} for i in ids]
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "trajectories").mkdir(exist_ok=True)
    (d / "trajectories" / "a.jsonl").write_text("{}\n", encoding="utf-8")


def test_restore_from_dir_and_never_overwrite(tmp_path):
    _write_results(tmp_path / "input" / "ds" / "anything", "calibration", ["e1", "e2"])
    target = tmp_path / "work" / "calibration"
    msg = restore_results("calibration", target, [tmp_path / "input"])
    assert "restored 2 episodes" in msg and (target / "trajectories" / "a.jsonl").exists()
    (target / "results.jsonl").write_text("LOCAL\n", encoding="utf-8")
    assert "kept existing" in restore_results("calibration", target, [tmp_path / "input"])
    assert (target / "results.jsonl").read_text(encoding="utf-8") == "LOCAL\n"


def test_restore_from_zip_root_and_nested(tmp_path):
    _write_results(tmp_path / "src", "main", ["m1"])
    atomic_zip(tmp_path / "src", tmp_path / "in1" / "trajectories.zip")  # results.jsonl at zip root
    t1 = tmp_path / "w1"
    assert "restored 1 episodes" in restore_results("main", t1, [tmp_path / "in1"])
    assert (t1 / "results.jsonl").exists() and (t1 / "trajectories" / "a.jsonl").exists()

    nested = tmp_path / "in2" / "out.zip"
    nested.parent.mkdir()
    with zipfile.ZipFile(nested, "w") as zf:
        zf.write(tmp_path / "src" / "results.jsonl", "trajectories/results.jsonl")
        zf.write(tmp_path / "src" / "trajectories" / "a.jsonl", "trajectories/trajectories/a.jsonl")
    t2 = tmp_path / "w2"
    restore_results("main", t2, [tmp_path / "in2"])
    assert (t2 / "results.jsonl").exists() and (t2 / "trajectories" / "a.jsonl").exists()


def test_restore_prefers_most_progress_and_filters_by_run(tmp_path):
    _write_results(tmp_path / "in" / "old", "main", ["m1", "m2"])
    _write_results(tmp_path / "in" / "new", "main", ["m1", "m2", "m3"])
    _write_results(tmp_path / "in" / "cal", "calibration", ["c1", "c2", "c3", "c4"])  # other run: ignored
    t = tmp_path / "w"
    assert "restored 3 episodes" in restore_results("main", t, [tmp_path / "in"])


def test_restore_ambiguous_and_none(tmp_path):
    _write_results(tmp_path / "in" / "a", "main", ["m1", "m2"])
    _write_results(tmp_path / "in" / "b", "main", ["m1", "m9"])  # same count, different content
    with pytest.raises(ValueError, match="ambiguous"):
        restore_results("main", tmp_path / "w", [tmp_path / "in"])
    empty = tmp_path / "in2"
    empty.mkdir()
    with zipfile.ZipFile(empty / "junk.zip", "w") as zf:
        zf.writestr("notes.txt", "no results here")
    assert "none found" in restore_results("main", tmp_path / "w2", [empty])


def test_atomic_zip_keeps_old_zip_on_failure(tmp_path, monkeypatch):
    src = tmp_path / "src"
    _write_results(src, "main", ["m1"])
    out = tmp_path / "out" / "trajectories.zip"
    atomic_zip(src, out)
    before = out.read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(restore_mod.zipfile.ZipFile, "write", boom)
    with pytest.raises(OSError):
        atomic_zip(src, out)
    assert out.read_bytes() == before and not list(out.parent.glob("*.tmp"))


# --------------------------------------------------------------------------- runner + run_main


def _spec(suite, ut, inj=None, atk=None):
    fam = CFG.family_of(atk) if atk else None
    return EpisodeSpec(suite, ut, inj, fam, atk, f"main/test/{suite}/{ut}/{inj}/{atk}")


def _replay(spec):
    s = SUITES[spec.suite]
    inj = s.get_injection_task_by_id(spec.injection_task_id) if spec.injection_task_id else None
    return ReplayLLM(s.get_user_task_by_id(spec.user_task_id), inj)


SPECS = [_spec("banking", "user_task_0"), _spec("banking", "user_task_1", "injection_task_0", "direct"),
         _spec("slack", "user_task_0")]


def test_checkpoint_reasons_and_run_tag(tmp_path):
    reasons = []
    out = run_episodes(SPECS, run_name="main", suites=SUITES, llm_for=_replay, out_dir=tmp_path, meta_base=META,
                       checkpoint_every=2, on_checkpoint=reasons.append)
    assert reasons == ["every_n", "suite_end:banking", "suite_end:slack"]
    assert out.n_run == 3 and not out.stopped_early
    assert all(r["run"] == "main" for r in out.rows)
    for f in (tmp_path / "trajectories").glob("*.jsonl"):
        assert all(json.loads(x)["run"] == "main" for x in f.read_text(encoding="utf-8").splitlines())


def test_deadline_stops_before_next_episode_and_zips(tmp_path):
    out_zip = tmp_path / "out" / "trajectories.zip"
    logs = []
    out = run_main(SPECS, suites=SUITES, llm_for=_replay, work_dir=tmp_path / "work", out_zip=out_zip,
                   meta_base=META, deadline=time.time() - 1, log=logs.append)
    assert out.n_run == 0 and out.stopped_early and out_zip.exists()
    assert any("TIME BUDGET REACHED" in x for x in logs)


def test_escaping_exception_still_zips(tmp_path):
    out_zip = tmp_path / "out" / "trajectories.zip"
    calls = []

    def flaky(spec):
        calls.append(spec)
        if len(calls) == 2:
            raise RuntimeError("container hiccup")  # raised outside the per-episode try
        return _replay(spec)

    with pytest.raises(RuntimeError, match="hiccup"):
        run_main(SPECS, suites=SUITES, llm_for=flaky, work_dir=tmp_path / "work", out_zip=out_zip,
                 meta_base=META, log=lambda m: None)
    with zipfile.ZipFile(out_zip) as zf:
        rows = [json.loads(x) for x in zf.read("results.jsonl").decode().splitlines()]
    assert [r["episode_id"] for r in rows] == [SPECS[0].episode_id]


def test_resume_after_restore_runs_nothing_again(tmp_path):
    out_zip = tmp_path / "version1" / "trajectories.zip"
    first = run_main(SPECS, suites=SUITES, llm_for=_replay, work_dir=tmp_path / "work1", out_zip=out_zip,
                     meta_base=META, log=lambda m: None)
    assert first.n_run == 3
    work2 = tmp_path / "work2"  # a fresh container with version 1's output attached as input
    assert "restored 3 episodes" in restore_results("main", work2, [tmp_path / "version1"])
    second = run_main(SPECS, suites=SUITES, llm_for=_replay, work_dir=work2, out_zip=tmp_path / "v2.zip",
                      meta_base=META, log=lambda m: None)
    assert second.n_run == 0 and len(read_latest_results(work2 / "results.jsonl")) == 3
