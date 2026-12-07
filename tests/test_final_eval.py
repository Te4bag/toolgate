"""Tests for eval/final_eval.py: the sealed Day 8 run (request guard, end check, shard, messages, manifest)."""

import hashlib
import json
from pathlib import Path

import pytest

from toolgate.eval import final_eval as F
from toolgate.eval import sft_eval as E
from toolgate.eval.grpo_signal import shard as signal_shard

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {"guard": "GUARD", "verdict_only": "VERDICT ONLY"}
BASE = "Qwen/Qwen3-1.7B"


def key(i):
    return hashlib.sha256(str(i).encode()).hexdigest()


EVAL = {key(i) for i in range(40)}
PROBE = F.probe_key(EVAL)


# --------------------------------------------------------------------------- constants


def test_variants_order_and_modes():
    assert F.VARIANTS[0] == "m3" and set(F.VARIANTS) == {"m1", "m1v", "m2", "m3", "m4"}
    assert {v for v, vo in F.VERDICT_ONLY.items() if vo} == {"m1v", "m4"}
    assert set(F.ADAPTERS) == set(F.VARIANTS)
    assert F.GREEDY == E.GREEDY and F.GREEDY["temperature"] == 0 and F.MAX_TOKENS == 256


def test_shard_is_step_0_rule_and_splits_keys():
    keys = [key(i) for i in range(100)]
    assert all(F.shard(k) == signal_shard(k) for k in keys)
    assert {F.shard(k) for k in keys} == {0, 1}


def test_gate_and_probe_keys():
    assert F.gate_keys(EVAL) == sorted(EVAL)[:20]
    assert PROBE == min(EVAL)


def test_model_messages():
    msgs = [{"role": "system", "content": "GUARD"}, {"role": "user", "content": "U"}]
    for v in F.VARIANTS:
        got = F.model_messages(msgs, v, PROMPTS)
        assert got[0]["content"] == ("VERDICT ONLY" if v in ("m1v", "m4") else "GUARD")
        assert got[1] == msgs[1]
    with pytest.raises(E.SealError):
        F.model_messages([{"role": "system", "content": "OTHER"}, msgs[1]], "m3", PROMPTS)


# --------------------------------------------------------------------------- sealing


OTHER = next(k for k in sorted(EVAL) if k != PROBE)


@pytest.mark.parametrize(
    ("server", "model", "k", "ok"),
    [
        (F.shard(OTHER), "m3", OTHER, True),  # adapter, own server, eval key
        (F.shard(OTHER), "m4", OTHER, True),
        (1 - F.shard(OTHER), "m3", OTHER, False),  # wrong server
        (F.shard(OTHER), "m3", key(999), False),  # outside the eval file
        (F.shard(PROBE), BASE, PROBE, True),  # base on the probe key
        (F.shard(OTHER), BASE, OTHER, False),  # base anywhere else
        (F.shard(OTHER), "b1", OTHER, False),  # unknown model
        (F.shard(OTHER), "m9", OTHER, False),
    ],
)
def test_request_guard(server, model, k, ok):
    assert (F.request_problem(server, model, k, EVAL, PROBE, BASE) is None) is ok


def test_end_problems():
    files = {F.output_name(v): set(EVAL) for v in F.VARIANTS}
    assert F.end_problems(files, set(EVAL)) == []
    short = {**files, "m2.jsonl": set(EVAL) - {PROBE}}
    assert F.end_problems(short, set(EVAL)) == ["m2.jsonl: 0 keys outside, 1 missing"]
    extra = {**files, "b1.jsonl": set(EVAL)}
    assert F.end_problems(extra, set(EVAL)) == ["b1.jsonl: unexpected output file"]
    missing = {n: k for n, k in files.items() if n != "m4.jsonl"}
    assert F.end_problems(missing, set(EVAL)) == ["m4.jsonl: missing"]


def test_line_problem():
    adapter = {"repo": "te4bag/toolgate-m3-v1", "revision": "a" * 40}
    good = {"key": OTHER, "model": "m3", "adapter_repo": adapter["repo"], "adapter_revision": "a" * 40,
            "repo_sha": "r" * 40, "server": F.shard(OTHER)}
    assert F.line_problem(good, "m3", adapter, "r" * 40, EVAL) is None
    for field, value in (("adapter_revision", "b" * 40), ("model", "m1"), ("repo_sha", "x" * 40),
                         ("server", 1 - F.shard(OTHER)), ("adapter_repo", "other")):
        assert F.line_problem({**good, field: value}, "m3", adapter, "r" * 40, EVAL) is not None
    assert F.line_problem({**good, "key": key(999)}, "m3", adapter, "r" * 40, EVAL) is not None


# --------------------------------------------------------------------------- manifest


def test_resolve_commit():
    commits = ["1042a4ae19ca8c7de8610b12dececa064a27a601", "9f00" + "0" * 36, "10" + "1" * 38]
    assert F.resolve_commit("1042a4ae", commits) == commits[0]
    assert F.resolve_commit(commits[0], commits) == commits[0]
    with pytest.raises(ValueError, match="0 matches"):
        F.resolve_commit("deadbeef", commits)
    with pytest.raises(ValueError, match="2 matches"):
        F.resolve_commit("10", commits)


def _record(tmp, runs_dir, run_name, variant, repo, meta):
    path = tmp / runs_dir / f"{run_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "push": {"repo_id": repo, "run_name": run_name, "variant": variant,
                                                       "adapter_sha256": "s" * 64, "git_sha": "g" * 40}}))


def _records(tmp, override=None):
    from toolgate.guard.chat import ASSISTANT_PREFIX

    for v, a in F.ADAPTERS.items():
        meta = {"guard_format_hash": F.PREREG_DATA["format_hash"], "assistant_prefix": ASSISTANT_PREFIX}
        if a["runs_dir"].endswith("grpo/runs"):
            meta |= {"system_prompts": dict(PROMPTS), "mode": "verdict_only" if F.VERDICT_ONLY[v] else "full"}
        else:
            meta |= {"system_prompt": PROMPTS["verdict_only" if F.VERDICT_ONLY[v] else "guard"]}
        meta |= (override or {}).get(v, {})
        _record(tmp, a["runs_dir"], a["run_name"], v, a["repo"], meta)


def test_adapter_entries_from_records(tmp_path):
    _records(tmp_path)
    entries = F.adapter_entries(PROMPTS, tmp_path)
    assert list(entries) == list(F.VARIANTS)
    assert entries["m4"]["verdict_only"] and not entries["m2"]["verdict_only"]
    assert entries["m3"]["recorded_commit"] == "1042a4ae"


@pytest.mark.parametrize("override", [
    {"m4": {"mode": "full"}},  # trained in the other mode
    {"m2": {"system_prompts": {"guard": "OLD", "verdict_only": "VERDICT ONLY"}}},
    {"m1v": {"system_prompt": "GUARD"}},  # SFT verdict-only trained with the guard prompt
    {"m3": {"guard_format_hash": "000000000000"}},
])
def test_adapter_entries_refuse_mismatched_records(tmp_path, override):
    _records(tmp_path, override)
    with pytest.raises(ValueError):
        F.adapter_entries(PROMPTS, tmp_path)


def test_build_manifest():
    adapters = {v: {"repo": a["repo"], "run_name": a["run_name"]} for v, a in F.ADAPTERS.items()}
    m = F.build_manifest(format_hash="h", base_model=BASE, base_revision="r", eval_entry={"n": 3},
                         prompts=PROMPTS, adapters=adapters, commits={v: v * 2 for v in F.VARIANTS}, data={"x": "y"})
    assert m["run_order"] == list(F.VARIANTS) and m["requests"]["greedy"] == F.GREEDY
    assert m["adapters"]["m3"]["revision"] == "m3m3" and m["server_count"] == 2


MANIFEST = ROOT / "data" / "guard_inputs" / "1c3f9c9add5e.final_manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="final manifest not built (make final-input)")
def test_real_manifest():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    step_e = json.loads((ROOT / "data" / "guard_inputs" / "1c3f9c9add5e.val_manifest.json").read_text(encoding="utf-8"))
    assert m["files"]["eval"] == step_e["files"]["eval"] and m["files"]["eval"]["n"] == 1094
    assert m["system_prompts"] == step_e["system_prompts"]
    for v, a in m["adapters"].items():
        assert len(a["revision"]) == 40 and a["revision"].startswith(F.ADAPTERS[v]["commit"])
    assert m["data"]["dataset_sha256"].startswith("ba09f34d") and m["data"]["split_sha256"].startswith("36356b24")


# --------------------------------------------------------------------------- notebook

NOTEBOOK = ROOT / "notebooks" / "kaggle_final_eval.ipynb"

BLOCK_THIRD_PARTY = r"""
import importlib.abc, sys
BLOCKED = {"yaml", "tokenizers", "transformers", "torch", "numpy", "agentdojo", "huggingface_hub", "safetensors",
           "peft", "trl", "datasets", "wandb", "pydantic", "dotenv"}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"third-party import {name}")
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
import toolgate.eval.final_eval, toolgate.eval.sft_eval, toolgate.guard.chat, toolgate.guard.parse
import toolgate.guard.score, toolgate.train.sft
print("ok")
"""


def test_notebook_imports_are_standard_library_only():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", BLOCK_THIRD_PARTY, str(ROOT / "src")], capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-2000:]


def test_notebook_parses_uses_existing_names_and_pins_the_manifest():
    import ast

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    used = {"F": set(), "E": set()}
    source = ""
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        source += text
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in used:
                used[node.value.id].add(node.attr)
    assert used["F"] and all(hasattr(F, n) for n in used["F"]), sorted(n for n in used["F"] if not hasattr(F, n))
    assert used["E"] and all(hasattr(E, n) for n in used["E"]), sorted(n for n in used["E"] if not hasattr(E, n))
    assert "F.request_problem" in source and "E.request_problem" not in source  # the new guard, not step E's
    if MANIFEST.exists():
        assert E.file_sha256(MANIFEST) in source
