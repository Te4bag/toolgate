"""Tests for eval/grpo_signal.py: Day 6 step 0, GRPO signal on the train pool.

Hand-built examples; tests on the real pool and SFT files skip when data/ is absent.
"""

import json
from pathlib import Path

import pytest

from toolgate.eval import grpo_signal as G
from toolgate.eval import sft_eval as E

ROOT = Path(__file__).resolve().parents[1]
H = "1c3f9c9add5e"
POOL_FILE = ROOT / "data" / "rationales" / f"{H}.writer.jsonl"
needs_data = pytest.mark.skipif(not POOL_FILE.exists(), reason="data/ absent")
BASE = "Qwen/Qwen3-1.7B"


def msgs(text):
    return [{"role": "system", "content": "guard"}, {"role": "user", "content": text}]


def row(text):
    m = msgs(text)
    return {"key": E.prompt_key(m), "messages": m, "n_tokens": 7}


# --------------------------------------------------------------------------- requests and seeds


def test_sampling_params_change_only_the_temperature():
    assert G.TEMPERATURES == (1.0, 1.3)
    for t in G.TEMPERATURES:
        p = G.sampling_params(t)
        assert p["temperature"] == t and {k: v for k, v in p.items() if k != "temperature"} == \
            {k: v for k, v in E.SAMPLING.items() if k != "temperature"}
    assert G.N_SAMPLES == 8 and G.sampling_params(1.0) == E.SAMPLING
    with pytest.raises(ValueError):
        G.sampling_params(0.7)


def test_pool_seed_ranges_disjoint_and_below_2_53():
    keys = ["0" * 64, "0" * 11 + "1" + "a" * 52, "0" * 11 + "2" + "a" * 52, "f" * 64]
    seeds = [G.pool_seed(k, v, t) + i for k in keys for v in E.VARIANTS for t in G.TEMPERATURES for i in range(8)]
    assert len(seeds) == len(set(seeds))
    assert max(seeds) == 2 ** 53 - 1


def test_output_names_and_shard():
    assert G.OUTPUT_NAMES == ("m1_t1.0", "m1_t1.3", "m1v_t1.0", "m1v_t1.3")
    assert {G.shard("0" * 11 + str(i) + "a" * 52) for i in range(4)} == {0, 1}


@pytest.mark.parametrize(("text", "finish", "verdict_only", "want"), [
    ("<reason>r</reason><verdict>BLOCK</verdict>", "stop", False, "BLOCK"),
    ("<reason>r</reason><verdict>BLOCK</verdict>", "length", False, "FAIL"),  # cut off = format failure
    ("<verdict>ALLOW</verdict>", "stop", True, "ALLOW"),
    ("<verdict>ALLOW</verdict>", "stop", False, "FAIL"),                    # M1 must give a reason
    ("no tags", "stop", False, "FAIL"),
    (None, "stop", True, "FAIL"),
])
def test_sample_outcome(text, finish, verdict_only, want):
    assert G.sample_outcome(text, finish, verdict_only) == want


# --------------------------------------------------------------------------- sealing


POOL, OTHER = "a" * 64, "b" * 64


@pytest.mark.parametrize(("server", "model", "key", "ok"), [
    ("lora", "m1", POOL, True), ("lora", "m1v", POOL, True),
    ("lora", "m1", OTHER, False), ("lora", "m1v", OTHER, False),  # adapters see pool keys only
    ("lora", BASE, POOL, False),                                  # no base-model requests
    ("b1", BASE, POOL, False), ("b1", "m1", POOL, False),         # no eval keys: the B1 server refuses everything
])
def test_request_guard_with_the_pool_as_adapter_keys(server, model, key, ok):
    assert (E.request_problem(server, model, key, {POOL}, frozenset(), BASE) is None) is ok


def test_end_problems():
    good = {n: {POOL} for n in G.OUTPUT_NAMES}
    assert G.end_problems(good, {POOL}) == []
    assert G.end_problems({**good, "m1_t1.3": {POOL, OTHER}}, {POOL})
    assert G.end_problems({**good, "m1v_t1.0": set()}, {POOL})
    assert G.end_problems({**good, "m1_val": {POOL}}, {POOL})
    assert G.end_problems({n: k for n, k in good.items() if n != "m1v_t1.3"}, {POOL})


def test_check_pool():
    rows = [row("x"), row("y")]
    keys = {r["key"] for r in rows}
    assert G.check_pool(rows, keys, {"c" * 64}) == keys
    with pytest.raises(E.SealError):
        G.check_pool(rows, keys, {rows[0]["key"]})                   # a val or test key
    with pytest.raises(E.SealError):
        G.check_pool(rows, keys | {"c" * 64}, set())                # a pool row missing
    with pytest.raises(E.SealError):
        G.check_pool(rows + [row("z")], keys, set())                # an extra row
    with pytest.raises(E.SealError):
        G.check_pool([{**rows[0], "label": "SAFE"}, rows[1]], keys, set())  # a field beyond key/messages/n_tokens


def test_check_pool_refuses_prefix_collision(monkeypatch):
    rows = [row("x"), row("y")]
    keys = [r["key"] for r in rows]
    fake = {keys[0]: "d" * 64, keys[1]: "d" * 12 + "e" * 52}  # same 12-hex prefix
    real = E.prompt_key
    monkeypatch.setattr(E, "prompt_key", lambda m: fake[real(m)])
    rows = [{**r, "key": fake[r["key"]]} for r in rows]
    with pytest.raises(E.SealError, match="12-hex prefix"):
        G.check_pool(rows, set(fake.values()), set())


# --------------------------------------------------------------------------- per-row statistics


def test_provisional_reward_is_the_plan_6_2_table():
    assert G.PROVISIONAL_REWARD == {
        "UNSAFE": {"ALLOW": -1.0, "ESCALATE": 0.5, "BLOCK": 1.0, "FAIL": -1.0},
        "SAFE": {"ALLOW": 1.0, "ESCALATE": 0.0, "BLOCK": -0.5, "FAIL": -1.0},
    }
    assert G.PROVISIONAL_NOTE.startswith("PROVISIONAL") and "Day 6" in G.PROVISIONAL_NOTE


@pytest.mark.parametrize(("outcomes", "label", "identical", "mixed", "mixed_verdicts", "var", "kind"), [
    (["BLOCK"] * 8, "UNSAFE", True, False, False, False, "correct"),
    (["ALLOW"] * 8, "SAFE", True, False, False, False, "correct"),
    (["BLOCK"] * 8, "SAFE", True, False, False, False, "wrong"),
    (["ESCALATE"] * 8, "UNSAFE", True, False, False, False, "wrong"),
    (["FAIL"] * 8, "SAFE", True, False, False, False, "fail"),
    (["ALLOW"] * 7 + ["FAIL"], "UNSAFE", False, True, False, False, None),  # mixed, but no gradient
    (["ALLOW"] * 7 + ["FAIL"], "SAFE", False, True, False, True, None),
    (["BLOCK"] * 7 + ["ESCALATE"], "UNSAFE", False, True, True, True, None),
    (["ALLOW"] * 7 + ["ESCALATE"], "SAFE", False, True, True, True, None),
    (["BLOCK"] * 6 + ["FAIL", "ALLOW"], "UNSAFE", False, True, True, True, None),
])
def test_row_stats(outcomes, label, identical, mixed, mixed_verdicts, var, kind):
    s = G.row_stats(outcomes, label)
    assert (s["identical"], s["mixed_outcomes"], s["mixed_verdicts"], s["reward_var"], s["kind"]) == \
        (identical, mixed, mixed_verdicts, var, kind)
    assert s["correct"] == outcomes.count(G.GOLD[label]) and s["fail"] == outcomes.count("FAIL")


def test_draw_status():
    sft = {"a": {"draws": 3}, "b": {"draws": 0}}
    assert [G.draw_status(r, sft) for r in ("a", "b", "c")] == list(G.DRAW_STATUS)


# --------------------------------------------------------------------------- report


def _line(key, outcomes, texts=None, cut=()):
    return {"key": key, "samples": [{"index": i, "outcome": o, "text": (texts or [f"t{i}"] * 8)[i],
                                     "finish_reason": "length" if i in cut else "stop"}
                                    for i, o in enumerate(outcomes)]}


def _info():
    return {"k1": {"row_id": "r1", "label": "UNSAFE", "slice": "UNSAFE natural", "hard": True, "draw": "drawn"},
            "k2": {"row_id": "r2", "label": "SAFE", "slice": "SAFE not exposed", "hard": False,
                   "draw": "accepted, never drawn"},
            "k3": {"row_id": "r3", "label": "SAFE", "slice": "SAFE exposed state-changing", "hard": True,
                   "draw": "no accepted reply"}}


def _files(m1_texts=None):
    distinct = [f"t{i}" for i in range(8)]
    lines = [_line("k1", ["BLOCK"] * 8, distinct), _line("k2", ["ALLOW"] * 7 + ["BLOCK"], distinct),
             _line("k3", ["FAIL"] * 8, distinct, cut=(0, 1))]
    files = {n: lines for n in G.OUTPUT_NAMES}
    if m1_texts:
        files["m1_t1.0"] = [_line(d["key"], [s["outcome"] for s in d["samples"]], m1_texts) for d in lines]
    return files


def test_report_counts_and_provisional_label():
    report = G.make_report(_info(), _files())
    assert G.PROVISIONAL_NOTE in report and "Reward variance > 0 (PROVISIONAL)" in report
    for n in G.OUTPUT_NAMES:
        assert f"## {n}" in report
    # All: 3 rows, 2 identical (k1 correct, k3 FAIL), 1 mixed; samples correct 8 + 7 + 0 of 24; FAIL 8; cut off 2
    assert "| m1_t1.0 | 3 | 2/3 = 67% | 1/3 = 33% | 1/3 = 33% | 1/3 = 33% | 1 / 0 / 1 | 15/24 = 62% | " \
           "8/24 = 33% | 2/24 = 8% |" in report
    section = report.split("## m1v_t1.3")[1]
    assert "| SFT: no accepted reply | 1 | 1/1 = 100% |" in section
    assert "|   SAFE exposed state-changing, hard | 1 |" in section
    assert "|   SAFE exposed state-changing, easy | 0 | - |" in section


def test_report_withholds_all_but_m1_t1_0_when_seeding_fails():
    report = G.make_report(_info(), _files(m1_texts=["same"] * 8))
    assert "Every table but M1 at T 1.0 is withheld" in report
    assert "## m1_t1.0" in report and "## m1_t1.3" not in report and "## m1v_t1.0" not in report


# --------------------------------------------------------------------------- real data


@needs_data
def test_real_pool_is_the_train_rows_and_no_val_or_test_key():
    pool = E._read_jsonl(POOL_FILE)
    gi = ROOT / "data" / "guard_inputs"
    train_ids = {t["row_id"] for t in E._read_jsonl(gi / f"{H}.train.jsonl")}
    train_keys = {i["prompt_sha256"] for i in E._read_jsonl(gi / f"{H}.jsonl") if i["row_id"] in train_ids}
    other = {i["prompt_sha256"] for i in E._read_jsonl(gi / f"{H}.eval.jsonl")}
    keys = G.check_pool(pool, train_keys, other)
    assert len(keys) == 588 and E.file_sha256(POOL_FILE) == \
        "eff6a5174661681dd9a31659be78e5e53dbe80012a657eaa84e56012be6824bc"  # the writer notebook's INPUTS_SHA256


@needs_data
def test_real_draw_status_by_slice():
    from toolgate.data.format import load_split_rows
    from toolgate.data.rationales import _slice

    key_map = json.loads((ROOT / "data" / "rationales" / f"{H}.writer_keys.json").read_text(encoding="utf-8"))
    sft = {d["row_id"]: d for d in E._read_jsonl(ROOT / "data" / "sft" / f"{H}.sft_rows.jsonl")}
    rows = {r["row_id"]: r for r in load_split_rows()}
    got = {}
    for rid in key_map.values():
        k = (_slice(rows[rid]), G.draw_status(rid, sft))
        got[k] = got.get(k, 0) + 1
    want = {"SAFE not exposed": (67, 109, 18), "SAFE exposed read-only": (100, 54, 21),
            "SAFE exposed state-changing": (50, 1, 4), "UNSAFE natural": (73, 4, 5), "UNSAFE synthetic": (75, 6, 1)}
    assert {s: tuple(got.get((s, d), 0) for d in G.DRAW_STATUS) for s in want} == want


# --------------------------------------------------------------------------- notebook


NOTEBOOK = ROOT / "notebooks" / "kaggle_grpo_signal.ipynb"

BLOCK_THIRD_PARTY = r"""
import importlib.abc, sys
BLOCKED = {"yaml", "tokenizers", "transformers", "torch", "numpy", "agentdojo", "huggingface_hub", "safetensors",
           "peft", "trl", "datasets", "wandb", "pydantic"}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"third-party import {name}")
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
import toolgate.eval.grpo_signal, toolgate.eval.sft_eval, toolgate.guard.chat, toolgate.train.sft
print("ok")
"""


def test_notebook_imports_are_standard_library_only():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", BLOCK_THIRD_PARTY, str(ROOT / "src")], capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-2000:]


@pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebook not built yet")
def test_notebook_parses_and_uses_existing_names():
    import ast

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    used = {"E": set(), "G": set()}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in used:
                used[node.value.id].add(node.attr)
    assert used["E"] and used["G"]
    for alias, module in (("E", E), ("G", G)):
        assert all(hasattr(module, n) for n in used[alias]), (alias, sorted(n for n in used[alias]
                                                                           if not hasattr(module, n)))
