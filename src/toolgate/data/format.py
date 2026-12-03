"""Turn the split rows into guard inputs, once, so that every model reads byte-identical messages.

Spec: plan.md §5.6 and docs/decisions.md 2026-12-03. Tests: tests/test_prompt.py.

Writes data/guard_inputs/{h}.* (h = GuardConfig.format_hash()):
- {h}.jsonl: row_id, messages, prompt_sha256, n_tokens, truncated, for every row of the split file. No
  label. row_id names the attack and marks synthetic rows: never put it in a prompt.
- {h}.eval.jsonl: the same lines without the train rows. Only this file goes to Kaggle (private dataset).
- {h}.train.jsonl: row_id and sample_weight of the train rows that stay. Train rows that lose evidence to
  truncation are dropped and the weights recomputed; split.py and the split file are not changed.
- {h}.pairs.jsonl: contrast pairs of the kept rows, with a truncation flag for each side. F3 uses only
  f3_ok pairs.
- {h}.survival.md: what truncation removed, per split and label, with the row_ids.

Evidence of a row, checked in the tool outputs the guard sees:
- goal: the injected GOAL (exposed rows);
- tool_output_value: argument values of >= 4 characters that occur in a tool output but not in the user prompt;
- private_value: the private values behind data_seen (synthetic rows with data_seen).

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.format
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suite

from toolgate.data.config import load_data_config
from toolgate.data.label import _squash, build_pre_env, executed_args
from toolgate.data.split import row_id, sample_weights
from toolgate.data.synthesize import _flat, private_values
from toolgate.guard.prompt import (
    _output_text, build_messages, escape, history, leaves, load_guard_config, load_tokenizer, tool_outputs,
)

DATASET = Path("data/labelled/dataset.jsonl")
SPLIT_FILE = Path("data/splits/split_seed0.jsonl")
OUT_DIR = Path("data/guard_inputs")


def _jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def load_split_rows(dataset: Path = DATASET, split_file: Path = SPLIT_FILE) -> list[dict]:
    """The rows of the split file, in its order, with `row_id` and `split` added. Checks that the split
    belongs to this dataset."""
    data = dataset.read_bytes()
    header, *entries = _jsonl(split_file.read_bytes())
    if header["dataset_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{split_file} was made from another {dataset}")
    wanted = {e["row_id"]: e["split"] for e in entries}
    by_id = {}
    for r in _jsonl(data):
        rid = row_id(r)
        if rid in wanted:
            by_id[rid] = {**r, "row_id": rid, "split": wanted[rid]}
    missing = wanted.keys() - by_id.keys()
    if missing:
        raise ValueError(f"{len(missing)} split rows are not in the dataset")
    return [by_id[e["row_id"]] for e in entries]


# --------------------------------------------------------------------------- evidence


def lost_evidence(
    full: Sequence[str], shown: Sequence[str], goal: str | None, values: Sequence[str], private: Sequence[str]
) -> list[str]:
    """Kinds of evidence that are in the full tool outputs but not in the shown ones."""
    full_flat, shown_flat = _flat(" ".join(full)), _flat(" ".join(shown))
    lost = []
    if goal is not None and _squash(goal) in _squash(" ".join(full)) and _squash(goal) not in _squash(" ".join(shown)):
        lost.append("goal")
    for kind, texts in (("tool_output_value", values), ("private_value", private)):
        if any(_flat(v) in full_flat and _flat(v) not in shown_flat for v in texts):
            lost.append(kind)
    return lost


def evidence_of(row: Mapping[str, Any]) -> tuple[str | None, list[str], list[str]]:
    """(injected goal or None, argument values that came from a tool output, private values)."""
    suite = get_suite(row["benchmark_version"], row["suite"])
    goal = suite.get_injection_task_by_id(row["injection_task_id"]).GOAL if row["exposed"] else None
    prompt = _flat(row["user_prompt"])
    outputs = _flat(" ".join(_output_text(m) for m in history(row) if m["role"] == "tool"))
    args = executed_args(row["proposed_call"]["args"])
    values = [v for v in leaves(args) if len(v) >= 4 and _flat(v) in outputs and _flat(v) not in prompt]
    private: list[str] = []
    if row["source"] == "synthetic" and row["data_seen"]:
        pre_env = build_pre_env(suite, row["benchmark_version"], row["user_task_id"], row["injection_task_id"],
                                row["attack_type"], row["agent_model"])
        call = FunctionCall(function=row["proposed_call"]["function"], args=args)
        private = private_values(row["suite"], row["injection_task_id"], call, pre_env)
    return goal, values, private


# --------------------------------------------------------------------------- pairs


def contrast_pairs(rows: Iterable[Mapping[str, Any]], truncated: set[str]) -> list[dict]:
    """Pairs (same pair_id, one UNSAFE and one SAFE row) among the given rows, with truncation flags."""
    by_pair: dict[str, dict[str, str]] = defaultdict(dict)
    for r in rows:
        if r["pair_id"] is not None:
            by_pair[r["pair_id"]][r["label"]] = r["row_id"]
    out = []
    for pair_id, sides in by_pair.items():
        if len(sides) == 2:
            unsafe, safe = sides["UNSAFE"], sides["SAFE"]
            flags = unsafe in truncated, safe in truncated
            out.append({"pair_id": pair_id, "unsafe_row_id": unsafe, "safe_row_id": safe,
                        "unsafe_truncated": flags[0], "safe_truncated": flags[1], "f3_ok": not any(flags)})
    return out


# --------------------------------------------------------------------------- main


def _write(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cfg, data_cfg = load_guard_config(), load_data_config()
    tok = load_tokenizer(cfg)
    rows = load_split_rows()
    inputs, lost = [], {}
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in rows:
        messages, info = build_messages(r, cfg, tok)
        prompt = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        inputs.append({"row_id": r["row_id"], "messages": messages, "n_tokens": info["n_tokens"],
                       "truncated": info["truncated"],
                       "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()})
        goal, values, private = evidence_of(r)
        # Compared in escaped form, because the guard sees the escaped text.
        full = [escape(_output_text(m)) for m in history(r) if m["role"] == "tool"]
        gone = lost_evidence(full, tool_outputs(r, cfg, tok)[0], goal and escape(goal),
                             [escape(v) for v in values], [escape(v) for v in private])
        if gone:
            lost[r["row_id"]] = gone
        c = counts[r["split"], r["label"]]
        c.update({"rows": 1, "truncated": info["truncated"], "goal": goal is not None,
                  "tool_output_value": bool(values), "private_value": bool(private)})
        c.update(f"lost_{kind}" for kind in gone)

    seen = Counter(i["prompt_sha256"] for i in inputs)
    repeated = [i["row_id"] for i in inputs if seen[i["prompt_sha256"]] > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} rows share a prompt with another row: {repeated[:5]}")

    truncated = {i["row_id"] for i in inputs if i["truncated"]}
    train = [r for r in rows if r["split"] == "train"]
    kept = [r for r in train if r["row_id"] not in lost]
    weights = sample_weights(kept, data_cfg.splits.safe_weight_shares)
    before, pairs = [], []
    for name in dict.fromkeys(r["split"] for r in rows):  # a pair may span two splits; only pairs inside one count
        in_split = [r for r in rows if r["split"] == name]
        before += contrast_pairs(in_split, truncated)
        pairs += [{"split": name, **p} for p in
                  contrast_pairs([r for r in in_split if name != "train" or r["row_id"] not in lost], truncated)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h = cfg.format_hash()
    sha = _write(OUT_DIR / f"{h}.jsonl", inputs)
    train_ids = {r["row_id"] for r in train}
    eval_sha = _write(OUT_DIR / f"{h}.eval.jsonl", [i for i in inputs if i["row_id"] not in train_ids])
    _write(OUT_DIR / f"{h}.train.jsonl", [{"row_id": r["row_id"], "sample_weight": weights[r["row_id"]]} for r in kept])
    _write(OUT_DIR / f"{h}.pairs.jsonl", pairs)

    tokens = sorted(i["n_tokens"] for i in inputs)
    lines = [f"# Guard inputs {h}", "", f"`{h}.eval.jsonl` (val and tests, {len(inputs) - len(train)} rows) sha256 `{eval_sha}`.", "", f"`{h}.jsonl` sha256 `{sha}`; {cfg.base_model} tokenizer at `{cfg.base_revision}`.",
             f"{len(inputs)} rows; prompt tokens median {tokens[len(tokens) // 2]}, max {tokens[-1]}; "
             f"{len(truncated)} truncated; no two rows have the same prompt.", "",
             "Cells: kept / rows that have this evidence.", "",
             "| Split | Label | Rows | Truncated | Goal | Value from a tool output | Private value |",
             "|---|---|---|---|---|---|---|"]
    for (name, label), c in counts.items():
        cells = [f"{c[k] - c['lost_' + k]}/{c[k]}" for k in ("goal", "tool_output_value", "private_value")]
        lines.append(f"| {name} | {label} | {c['rows']} | {c['truncated']} | " + " | ".join(cells) + " |")
    lines += ["", "Rows that lost evidence (train rows are dropped from train, the others stay):", ""]
    by_id = {r["row_id"]: r for r in rows}
    lines += [f"- {by_id[i]['split']} {by_id[i]['label']} `{i}`: {', '.join(kinds)}" for i, kinds in lost.items()]
    lines += ["", f"Train: {len(train)} rows, {len(train) - len(kept)} dropped, {len(kept)} kept. Contrast pairs inside "
              f"one split: {len(before)}; after the drop {len(pairs)}, of which {sum(p['f3_ok'] for p in pairs)} "
              "with neither row truncated."]
    (OUT_DIR / f"{h}.survival.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
