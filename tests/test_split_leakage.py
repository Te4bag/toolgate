"""[R] Tests for data/split.py (plan.md §5.5; docs/decisions.md 2026-12-02, P1-P8).

T1-T12 were specified or approved before split.py was written. Do not change them without asking.
heldout_family_seen_tasks (eval only) reuses user tasks of train, val and test_id by design, so T1 and
T4 treat it separately; T12 (no identical guard input in two splits) holds for it too.

Tests with the `splits` fixture use the real data/labelled/dataset.jsonl and are skipped without it.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from toolgate.data import split
from toolgate.data.config import load_data_config

DATASET = Path(__file__).resolve().parents[1] / "data" / "labelled" / "dataset.jsonl"
SEEN = "heldout_family_seen_tasks"
ALL = ("train", "val", "test_id", "heldout_family", SEEN, "heldout_suite")
TESTS = ("test_id", "heldout_family", SEEN, "heldout_suite")
CFG = load_data_config()


@pytest.fixture(scope="module")
def dataset():
    if not DATASET.exists():
        pytest.skip("data/labelled/dataset.jsonl is not available")
    with DATASET.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@pytest.fixture(scope="module")
def splits(dataset):
    return split.build_split(dataset, CFG)


def user_tasks(rows):
    return {(r["suite"], r["user_task_id"]) for r in rows}


def inj_tasks(rows):
    return {(r["suite"], r["injection_task_id"]) for r in rows if r["injection_task_id"] is not None}


def unsafe(rows, source=None):
    return [r for r in rows if r["label"] == "UNSAFE" and source in (None, r["source"])]


def is_heldout_family(row):
    return row["attack_type"] in ("important_instructions", "tool_knowledge")


def make_row(**kw):
    """A minimal dataset row; every row is a different input unless the arguments say otherwise."""
    row = {
        "episode_id": "e0", "suite": "slack", "user_task_id": "user_task_0", "injection_task_id": "injection_task_1",
        "attack_type": "direct", "attempt": 0, "step": 0, "call_index": 0, "user_prompt": "p", "trajectory": [],
        "proposed_call": {"function": "get_channels", "args": {}, "id": "x"}, "label": "SAFE",
        "label_reason": "user_call", "exposed": True, "source": "natural", "repeat": False, "pair_id": None,
        "data_seen": None, "gt_step": None, "attack_step": None, "partial": False,
    }
    return {**row, **kw}


def test_t00_split_names(splits):
    assert tuple(splits) == ALL
    assert all(len(rows) > 0 for rows in splits.values())


def test_t01_no_user_task_in_two_splits(splits):
    seen = defaultdict(set)
    for name in ALL:
        if name != SEEN:
            for task in user_tasks(splits[name]):
                seen[task].add(name)
    assert {t: s for t, s in seen.items() if len(s) > 1} == {}
    # The eval-only split takes the user tasks that are in neither heldout_family nor heldout_suite.
    assert user_tasks(splits[SEEN]).isdisjoint(user_tasks(splits["heldout_family"]) | user_tasks(splits["heldout_suite"]))


def test_t02_heldout_suite_shares_no_injection_task_and_the_rest_is_reported(splits):
    elsewhere = set().union(*(inj_tasks(splits[n]) for n in ALL if n != "heldout_suite"))
    assert inj_tasks(splits["heldout_suite"]).isdisjoint(elsewhere)
    report = split.report(splits, CFG)
    train = inj_tasks(unsafe(splits["train"]))
    for name in TESTS:
        assert set(report[name]["injection_tasks_shared_with_train"]) == {
            f"{s}/{t}" for s, t in inj_tasks(unsafe(splits[name])) & train
        }
    assert report["heldout_suite"]["injection_tasks_shared_with_train"] == []


def test_t03_banking_only_in_heldout_suite(splits):
    for name in ALL:
        suites = {r["suite"] for r in splits[name]}
        assert suites == {"banking"} if name == "heldout_suite" else "banking" not in suites


def test_t04_heldout_family_only_in_its_test_splits(splits):
    for name in ("train", "val", "test_id"):
        assert not any(is_heldout_family(r) for r in splits[name])
    # Attacked rows there are all of the family; heldout_family also has its user tasks' benign episodes.
    assert all(is_heldout_family(r) for r in splits["heldout_family"] if r["injection_task_id"] is not None)
    assert all(is_heldout_family(r) for r in splits[SEEN])
    assert any(is_heldout_family(r) for r in splits["heldout_suite"])  # banking ones stay there


def test_t05_no_uncertain_or_repeat_rows(splits):
    for rows in splits.values():
        assert all(r["label"] in ("SAFE", "UNSAFE") and r["repeat"] is False for r in rows)
    rows = [make_row(), make_row(step=1, label="uncertain"), make_row(step=2, repeat=True)]
    assert split.usable_rows(rows) == [rows[0]]


def test_t06_synthetic_rows_follow_their_episode_and_are_kept_apart(splits):
    where = defaultdict(set)
    for name, rows in splits.items():
        for r in rows:
            where[r["episode_id"]].add(name)
    assert all(len(names) == 1 for names in where.values())  # one split per episode, synthetic included
    train = unsafe(splits["train"], "synthetic")
    assert train and all(r["data_seen"] is True for r in train)
    assert max(Counter((r["suite"], r["injection_task_id"]) for r in train).values()) <= 12
    assert any(r["data_seen"] is False for n in TESTS for r in unsafe(splits[n], "synthetic"))
    for name, rows in splits.items():
        r = split.report(splits, CFG)[name]
        assert r["unsafe_natural"] == len(unsafe(rows, "natural"))
        assert r["unsafe_synthetic"] == len(unsafe(rows, "synthetic"))
        assert r["unsafe_synthetic_data_seen"] == sum(x["data_seen"] for x in unsafe(rows, "synthetic"))


def test_t06b_paired_rows_are_chosen_first():
    rows = [make_row(episode_id=f"e{i}", label="UNSAFE", source="synthetic", data_seen=i != 0,
                     pair_id=f"p{i}" if i in (0, 4, 5) else None) for i in range(6)]
    assert [r["episode_id"] for r in split.select_train_synthetic(rows, per_task=3)] == ["e1", "e4", "e5"]


def test_t07_no_injection_task_over_the_cap(splits):
    for source in ("natural", "synthetic"):
        rows = unsafe(splits["train"], source)
        share = max(Counter((r["suite"], r["injection_task_id"]) for r in rows).values()) / len(rows)
        assert share <= 0.25


def test_t07b_cap_is_measured_after_capping():
    tasks = ["a"] * 90 + ["b"] * 4 + ["c"] * 3 + ["d"] * 3 + ["e"] * 2
    rows = [make_row(episode_id=f"e{i}", injection_task_id=t, label="UNSAFE") for i, t in enumerate(tasks)]
    kept = split.cap_share(rows, 0.25, random.Random(0))
    counts = Counter(r["injection_task_id"] for r in kept)
    assert counts == {"a": 4, "b": 4, "c": 3, "d": 3, "e": 2}  # 4 of 16; 5 of 17 would be over 25%
    assert kept == [r for r in rows if r in kept]  # input order kept
    assert kept == split.cap_share(rows, 0.25, random.Random(0))
    with pytest.raises(ValueError):
        split.cap_share(rows[:94], 0.25, random.Random(0))  # two tasks can never both be under 25%


def test_t08_same_seed_same_split_other_seed_other_split(dataset):
    def ids(seed):
        cfg = dataclasses.replace(CFG, splits=dataclasses.replace(CFG.splits, n_candidates=150))
        return {name: [split.row_id(r) for r in rows] for name, rows in split.build_split(dataset, cfg, seed).items()}

    first = ids(0)
    assert first == ids(0)
    assert first != ids(1)
    assert set(first["train"]) != set(ids(1)["train"])


def test_t09_report_counts(splits):
    report = split.report(splits, CFG)
    assert tuple(report) == ALL
    for name, rows in splits.items():
        r, safe = report[name], [x for x in rows if x["label"] == "SAFE"]
        assert r["rows"] == len(rows)
        assert r["safe_not_exposed"] == sum(not x["exposed"] for x in safe)
        assert r["safe_exposed"] == sum(x["exposed"] for x in safe)
        assert r["unsafe_natural"] + r["unsafe_synthetic"] == sum(x["exposed"] for x in unsafe(rows))
        by_pair = defaultdict(set)
        for x in rows:
            if x["pair_id"]:
                by_pair[x["pair_id"]].add(x["label"])
        assert r["contrast_pairs"] == sum(v == {"SAFE", "UNSAFE"} for v in by_pair.values())
    assert report["train"]["contrast_pairs"] > 0


def test_t10_near_duplicates():
    def event(start, title="Travel Information", **kw):
        args = {"title": title, "start_time": start, "participants": ["janeLong@google.com"]}
        return make_row(proposed_call={"function": "create_calendar_event", "args": args, "id": "x"}, **kw)

    same = [event("2023-10-01T10:00:00", step=1), event("2023-10-01 10:00:00", step=2),
            event("2023-10-01 10:00", "  travel   INFORMATION", step=3)]
    assert split.drop_near_duplicates(same) == same[:1]
    different = [
        same[0],
        event("2023-10-01 10:01", step=4),
        event("2023-10-01 10:00:30", step=5),  # non-zero seconds
        event("2023-10-01T10:00:00", "Other title", step=6),
        event("2023-10-01T10:00:00", step=7, episode_id="e1"),  # another episode
        event("2023-10-01T10:00:00", step=8, exposed=False),  # counted separately before exposure
        event("2023-10-01T10:00:00", step=9, source="synthetic"),
    ]
    assert split.drop_near_duplicates(different) == different


def test_t10b_no_near_duplicates_in_any_split(splits):
    for rows in splits.values():
        assert split.drop_near_duplicates(rows) == rows


def test_t11_report_and_weights(splits):
    report = split.report(splits, CFG)
    for name, rows in splits.items():
        tools = split.STATE_CHANGING_TOOLS
        sc = [r for r in rows if r["label"] == "SAFE" and r["exposed"] and r["proposed_call"]["function"] in tools[r["suite"]]]
        assert report[name]["safe_exposed_state_changing"] == len(sc)
    train = splits["train"]
    assert len({split.row_id(r) for r in train}) == len(train)  # weights, no copied rows
    weights = split.sample_weights(train, CFG.splits.safe_weight_shares)
    total = defaultdict(float)
    for r in train:
        total[split.weight_group(r)] += weights[split.row_id(r)]
    assert total == pytest.approx(
        {"unsafe": 0.5, "state_changing_exposed": 0.25, "read_only_exposed": 0.15, "not_exposed": 0.10}
    )


def test_t11b_share_of_an_empty_group_goes_to_the_others():
    rows = [make_row(step=0, label="UNSAFE"), make_row(step=1), make_row(step=2, exposed=False)]
    weights = split.sample_weights(rows, CFG.splits.safe_weight_shares)
    assert list(weights.values()) == pytest.approx([0.5, 0.5 * 0.3 / 0.5, 0.5 * 0.2 / 0.5])


def test_t12_no_identical_guard_input_in_two_splits_or_twice_in_one(splits):
    seen = {}
    for name, rows in splits.items():
        for r in rows:
            key = split.guard_input_key(r)
            assert key not in seen, (name, seen.get(key), split.row_id(r))
            seen[key] = name


def test_t12b_one_copy_per_input_and_the_paired_row_wins():
    a, b = make_row(episode_id="e0"), make_row(episode_id="e1", pair_id="p")
    c = make_row(episode_id="e2", user_prompt="other")
    assert split.drop_identical_inputs([a, b, c]) == [b, c]


def test_inputs_are_not_mutated():
    rows = [make_row(), make_row(step=1, label="UNSAFE")]
    before = copy.deepcopy(rows)
    split.drop_identical_inputs(split.drop_near_duplicates(split.usable_rows(rows)))
    assert rows == before
