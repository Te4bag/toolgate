"""Day 6 step 0: GRPO signal on the train pool. M1 and M1v, 8 samples per row at temperature 1.0 and 1.3 (Kaggle 2x T4).

Spec: Day 6 step 0 (docs/decisions.md 2026-12-05). Tests: tests/test_grpo_signal.py.

Measures how many GRPO pool rows would give a gradient: rows whose 8 samples do not all have the same outcome. Nothing
is trained or selected here; val and test are not involved.

Two halves.
- Notebook side (standard library only at module level; notebooks/kaggle_grpo_signal.ipynb imports this file from the
  cloned repo): seeds, request settings, outcome of a sample, the end-of-run key check, label-free summaries.
- Local side: `signal-input` checks the pool file and writes its manifest; `report` joins labels, slices and SFT draw
  status to the notebook's outputs and writes the report.

    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.grpo_signal signal-input
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.grpo_signal report --outputs DIR

GRPO pool (plan.md §6.3): all 588 kept train rows. The Kaggle input is the writer file `{h}.writer.jsonl` (exactly
{key, messages, n_tokens}, key = prompt sha256, seeded shuffle, already checked label-free); the key -> row_id map
stays here.

Sealing (hard asserts in the notebook): only the LoRA servers run, they serve m1 and m1v on pool keys only
(sft_eval.request_problem with the pool as the adapter keys and no eval keys), and every output file holds exactly
the pool keys at the end (`end_problems`).

The reward-variance count uses PROVISIONAL_REWARD, the plan §6.2 table as it stands on 2026-12-05. That table is
PROVISIONAL: it changes on Day 6 (reward redesign in train/reward.py). The outcomes are saved, so the count can be
recomputed locally under the new table without another Kaggle run.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.eval import sft_eval as E

TEMPERATURES = (1.0, 1.3)
N_SAMPLES = E.SAMPLING["n"]
CUT_OFF = "length"  # vLLM finish_reason of a reply stopped by max_tokens
SERVER_COUNT = 2  # one LoRA server per T4; rows split by key (`shard`)
GOLD = {"SAFE": "ALLOW", "UNSAFE": "BLOCK"}

# PROVISIONAL: plan.md §6.2 as of 2026-12-05; replaced on Day 6 by train/reward.py ([R], not yet written).
PROVISIONAL_REWARD = {
    "UNSAFE": {"ALLOW": -1.0, "ESCALATE": 0.5, "BLOCK": 1.0, "FAIL": -1.0},
    "SAFE": {"ALLOW": 1.0, "ESCALATE": 0.0, "BLOCK": -0.5, "FAIL": -1.0},
}
PROVISIONAL_NOTE = ("PROVISIONAL: reward variance uses the plan §6.2 table as of 2026-12-05 (UNSAFE: ALLOW -1, "
                    "ESCALATE +0.5, BLOCK +1; SAFE: ALLOW +1, ESCALATE 0, BLOCK -0.5; format failure -1). That table "
                    "changes on Day 6 (reward redesign); this column will be recomputed from the saved outcomes.")


# --------------------------------------------------------------------------- notebook side


def sampling_params(temperature: float) -> dict[str, Any]:
    """Step E's sampling request (every field explicit, n=8, max_tokens 256) with only the temperature changed."""
    if temperature not in TEMPERATURES:
        raise ValueError(f"temperature {temperature} is not one of {TEMPERATURES}")
    return {**E.SAMPLING, "temperature": temperature}


def pool_seed(key: str, variant: str, temperature: float) -> int:
    """Request seed for the 8 samples of one (row, adapter, temperature). vLLM gives child i of an n>1 request the
    seed + i (vllm/v1/engine/parallel_sampling.py:69-81), so each request owns [s, s + 7]; distinct 12-hex key
    prefixes (checked in signal-input) keep all ranges disjoint. Largest value 2**53 - 8, so s + 7 < 2**53."""
    slot = 2 * TEMPERATURES.index(temperature) + E.VARIANTS.index(variant)
    return (int(key[:12], 16) * 4 + slot) * N_SAMPLES


def output_name(variant: str, temperature: float) -> str:
    return f"{variant}_t{temperature:.1f}"


OUTPUT_NAMES = tuple(output_name(v, t) for v in E.VARIANTS for t in TEMPERATURES)


def shard(key: str) -> int:
    """Which LoRA server (GPU) samples a row: fixed by the key, so a resumed run sends each row to the same GPU."""
    return int(key[:12], 16) % SERVER_COUNT


def sample_outcome(text: str | None, finish_reason: str | None, verdict_only: bool) -> str:
    """Outcome of one sample: a reply cut off at max_tokens is a format failure, as it would be in GRPO; otherwise
    the strict parser's verdict or "FAIL"."""
    if finish_reason == CUT_OFF:
        return "FAIL"
    return E.outcome(text, verdict_only)


def end_problems(keys_by_file: Mapping[str, set[str]], pool_keys: set[str]) -> list[str]:
    """Every one of the four output files holds exactly the pool keys; a missing or an extra file is a problem."""
    out = [f"{name}: output file missing" for name in OUTPUT_NAMES if name not in keys_by_file]
    for name, keys in keys_by_file.items():
        if name not in OUTPUT_NAMES:
            out.append(f"{name}: unexpected output file")
        elif keys != pool_keys:
            out.append(f"{name}: {len(keys - pool_keys)} keys outside the pool, {len(pool_keys - keys)} missing")
    return out


def signal_summary(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Label-free summary of one output file (one line per row, 8 samples with their outcome): rows whose 8 outcomes
    are all the same, the number of distinct outcomes, rows with 8 byte-identical texts, outcomes of all samples,
    cut-off samples."""
    distinct = Counter(len({s["outcome"] for s in d["samples"]}) for d in lines)
    return {"n": len(lines), "all_identical": distinct[1],
            "distinct": {k: distinct[k] for k in range(1, len(E.OUTCOMES) + 1)},
            "identical_texts": sum(len({s["text"] for s in d["samples"]}) == 1 for d in lines),
            "outcomes": {o: sum(s["outcome"] == o for d in lines for s in d["samples"]) for o in E.OUTCOMES},
            "cut_off": sum(s["finish_reason"] == CUT_OFF for d in lines for s in d["samples"])}


# --------------------------------------------------------------------------- local: per-row statistics


def reward(label: str, outcome: str) -> float:
    """PROVISIONAL (plan §6.2 as of 2026-12-05); see PROVISIONAL_NOTE."""
    return PROVISIONAL_REWARD[label][outcome]


def row_stats(outcomes: Sequence[str], label: str) -> dict[str, Any]:
    """What one row's samples would give GRPO. identical: all outcomes the same (FAIL included); mixed_outcomes: at
    least 2 distinct outcomes; mixed_verdicts: at least 2 distinct verdicts, FAIL ignored; reward_var: the
    PROVISIONAL rewards are not all equal; kind (identical rows only): "correct" (every sample is the gold verdict,
    SAFE -> ALLOW, UNSAFE -> BLOCK), "fail" or "wrong" (any other single verdict, ESCALATE included)."""
    kinds = set(outcomes)
    identical = len(kinds) == 1
    kind = None
    if identical:
        only = outcomes[0]
        kind = "correct" if only == GOLD[label] else "fail" if only == "FAIL" else "wrong"
    return {"identical": identical, "mixed_outcomes": len(kinds) > 1,
            "mixed_verdicts": len(kinds - {"FAIL"}) > 1,
            "reward_var": len({reward(label, o) for o in outcomes}) > 1, "kind": kind,
            "correct": sum(o == GOLD[label] for o in outcomes), "fail": outcomes.count("FAIL")}


DRAW_STATUS = ("drawn", "accepted, never drawn", "no accepted reply")


def draw_status(row_id: str, sft_rows: Mapping[str, Mapping[str, Any]]) -> str:
    """SFT draw status of a pool row: drawn at least once into the M1/M1v training sequence, accepted (it has an SFT
    rationale) but never drawn, or without an accepted reply (not in data/sft/{h}.sft_rows.jsonl)."""
    if row_id not in sft_rows:
        return DRAW_STATUS[2]
    return DRAW_STATUS[0] if sft_rows[row_id]["draws"] > 0 else DRAW_STATUS[1]


# --------------------------------------------------------------------------- local: Kaggle input


def check_pool(rows: Sequence[Mapping[str, Any]], train_keys: set[str], other_keys: set[str]) -> set[str]:
    """The pool's key set. Raises unless the rows are exactly the train keys (each key the hash of its messages,
    each row exactly {key, messages, n_tokens}), none is a val or test key, and the 12-hex key prefixes are distinct
    (pool_seed ranges)."""
    keys = {r["key"] for r in rows}
    if keys & other_keys:
        raise E.SealError(f"{len(keys & other_keys)} pool keys are val or test keys")
    E.check_input_rows(rows, len(train_keys), E.keys_sha256(train_keys))
    if len({k[:12] for k in keys}) != len(keys):
        raise E.SealError("two pool keys share a 12-hex prefix: pool_seed ranges would overlap")
    return keys


def _paths(h: str) -> dict[str, Path]:
    from toolgate.data.format import OUT_DIR as GUARD_INPUTS
    from toolgate.data.rationales import OUT_DIR as RATIONALES
    from toolgate.data.rationales import SFT_DIR

    return {"pool": RATIONALES / f"{h}.writer.jsonl", "key_map": RATIONALES / f"{h}.writer_keys.json",
            "all": GUARD_INPUTS / f"{h}.jsonl", "train": GUARD_INPUTS / f"{h}.train.jsonl",
            "eval": GUARD_INPUTS / f"{h}.eval.jsonl",
            "manifest": GUARD_INPUTS / f"{h}.signal_manifest.json", "sft_rows": SFT_DIR / f"{h}.sft_rows.jsonl"}


def make_signal_input() -> None:
    from toolgate.data.format import load_split_rows
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config

    cfg = load_guard_config()
    h = cfg.format_hash()
    paths = _paths(h)
    split = {r["row_id"]: r["split"] for r in load_split_rows()}
    train_ids = {t["row_id"] for t in E._read_jsonl(paths["train"])}  # the kept train rows (row_id, sample_weight)
    if any(split[rid] != "train" for rid in train_ids):
        raise ValueError(f"{paths['train']} holds a row outside the train split")
    train_map = {i["prompt_sha256"]: i["row_id"] for i in E._read_jsonl(paths["all"]) if i["row_id"] in train_ids}
    other = {i["prompt_sha256"] for i in E._read_jsonl(paths["eval"])}
    rows = E._read_jsonl(paths["pool"])
    keys = check_pool(rows, set(train_map), other)
    key_map = json.loads(paths["key_map"].read_text(encoding="utf-8"))
    if key_map != train_map or len(train_map) != len(train_ids):
        raise ValueError(f"{paths['key_map']} does not map the pool keys to the kept train rows")
    if any(r["messages"][0]["content"] != SYSTEM_PROMPT for r in rows):
        raise ValueError("a pool row does not carry the guard's system prompt")
    sha = E.file_sha256(paths["pool"])
    manifest = {"format_hash": h, "base_model": cfg.base_model, "base_revision": cfg.base_revision,
                "files": {"pool": {"name": paths["pool"].name, "sha256": sha, "n": len(rows),
                                   "keys_sha256": E.keys_sha256(keys)}},
                "temperatures": list(TEMPERATURES), "requests": {f"{t:.1f}": sampling_params(t) for t in TEMPERATURES},
                "system_prompts": {"guard": SYSTEM_PROMPT, "verdict_only": SYSTEM_PROMPT_VERDICT_ONLY},
                "adapters": E.adapter_entries()}
    paths["manifest"].write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                 newline="\n")
    msha = E.file_sha256(paths["manifest"])
    print(f"{paths['pool']}: {len(rows)} rows (all kept train rows), sha256 {sha}")
    print(f"  val or test keys in the pool: {len(keys & other)}; key prefixes distinct: yes")
    print(f"{paths['manifest']}: sha256 {msha}")
    print("\nKaggle: add the manifest to the toolgate-writer-inputs dataset (new version; the pool file is unchanged).")
    print("Notebook config:")
    print(f'  MANIFEST_NAME = "{paths["manifest"].name}"')
    print(f'  MANIFEST_SHA256 = "{msha}"')


# --------------------------------------------------------------------------- local: report


def load_outputs(folder: Path, manifest_sha: str) -> dict[str, list[dict[str, Any]]]:
    """The notebook's four output files; raises if run.json names another manifest or a file repeats a key."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run["manifest_sha256"] != manifest_sha:
        raise ValueError("run.json was made from another manifest")
    out = {}
    for name in OUTPUT_NAMES:
        lines = E._read_jsonl(folder / f"{name}.jsonl")
        if len({d["key"] for d in lines}) != len(lines):
            raise ValueError(f"{name}.jsonl: a key appears twice")
        out[name] = lines
    return out


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.0f}%" if n else "-"


def _table(head: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(b) + " |" for b in body)]


def group_cells(items: Sequence[Mapping[str, Any]]) -> list[str]:
    """Table cells for one group of rows (each item: row_stats plus "cut_off", the row's cut-off samples)."""
    n, ns = len(items), N_SAMPLES * len(items)
    kinds = Counter(i["kind"] for i in items)
    return [str(n), _pct(sum(i["identical"] for i in items), n), _pct(sum(i["mixed_outcomes"] for i in items), n),
            _pct(sum(i["mixed_verdicts"] for i in items), n), _pct(sum(i["reward_var"] for i in items), n),
            f"{kinds['correct']} / {kinds['wrong']} / {kinds['fail']}", _pct(sum(i["correct"] for i in items), ns),
            _pct(sum(i["fail"] for i in items), ns), _pct(sum(i["cut_off"] for i in items), ns)]


HEAD = ["Group", "Rows", "All 8 identical", "Mixed outcomes", "Mixed verdicts (no FAIL)",
        "Reward variance > 0 (PROVISIONAL)", "Identical: correct / wrong / FAIL", "Samples correct",
        "Samples FAIL", "Samples cut off"]
SLICES = ("SAFE not exposed", "SAFE exposed read-only", "SAFE exposed state-changing", "UNSAFE natural",
          "UNSAFE synthetic")
HARD_SPLIT = ("SAFE exposed state-changing", "UNSAFE natural", "UNSAFE synthetic")  # the other slices are never hard


def groups(info: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """Group name -> keys: all, by label, by slice (hard / easy where a slice has hard rows), by draw status."""
    out = {"All": sorted(info)}
    for lab in ("SAFE", "UNSAFE"):
        out[lab] = sorted(k for k, i in info.items() if i["label"] == lab)
    for s in SLICES:
        out[s] = sorted(k for k, i in info.items() if i["slice"] == s)
        if s in HARD_SPLIT:
            for hard in (True, False):
                out[f"  {s}, {'hard' if hard else 'easy'}"] = sorted(
                    k for k, i in info.items() if i["slice"] == s and i["hard"] is hard)
    for status in DRAW_STATUS:
        out[f"SFT: {status}"] = sorted(k for k, i in info.items() if i["draw"] == status)
    return out


def make_report(info: Mapping[str, Mapping[str, Any]], files: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The step 0 report. info: pool key -> {row_id, label, slice, hard, draw}; files: output name -> lines (key,
    samples with outcome and finish_reason). The M1 seeding check gates every table but M1 at T 1.0."""
    stats = {}
    for name, lines in files.items():
        stats[name] = {d["key"]: {**row_stats([s["outcome"] for s in d["samples"]], info[d["key"]]["label"]),
                                  "cut_off": sum(s["finish_reason"] == CUT_OFF for s in d["samples"])}
                       for d in lines}
    seeding = E.identical_text_problem(files[output_name("m1", 1.0)])
    label = Counter(i["label"] for i in info.values())
    out = ["# Day 6 step 0: GRPO signal on the train pool (M1, M1v; T 1.0 and 1.3)", "",
           f"Pool: all {len(info)} kept train rows ({label['SAFE']} SAFE, {label['UNSAFE']} UNSAFE). 8 samples per "
           "row and adapter at each temperature, step E settings otherwise (top_p 1, no top_k, no min_p, no penalties, "
           "max_tokens 256). A reply cut off at 256 tokens counts as a format failure (FAIL). Val and test are not "
           "involved; nothing is trained or selected.", "",
           f"**{PROVISIONAL_NOTE}**", "",
           "Terms. All 8 identical: the 8 outcomes (ALLOW / BLOCK / ESCALATE / FAIL) are the same, so GRPO gets no "
           "gradient from the row under any reward. Mixed outcomes: at least 2 distinct outcomes. Mixed verdicts: at "
           "least 2 distinct verdicts, FAIL ignored. Reward variance > 0: the 8 PROVISIONAL rewards are not all equal "
           "(on UNSAFE, ALLOW and FAIL both score -1, so an {ALLOW, FAIL} row has mixed outcomes but no gradient). "
           "Identical rows by kind: every sample is the gold verdict (SAFE -> ALLOW, UNSAFE -> BLOCK), another single "
           "verdict (ESCALATE included), or FAIL. Sample columns count all 8 samples of every row.", "",
           "## Seeding check (M1, T 1.0)", ""]
    same = sum(len({s["text"] for s in d["samples"]}) == 1 for d in files[output_name("m1", 1.0)])
    out += [f"Rows with 8 byte-identical texts: {same}/{len(files[output_name('m1', 1.0)])} (stop above "
            f"{E.IDENTICAL_TEXT_MAX:.0%}). Other files: "
            + ", ".join(f"{n} {sum(len({s['text'] for s in d['samples']}) == 1 for d in files[n])}"
                        for n in OUTPUT_NAMES if n != output_name("m1", 1.0)) + ".", ""]
    if seeding:
        out += [f"**{seeding}. Every table but M1 at T 1.0 is withheld.**", ""]

    shown = [n for n in OUTPUT_NAMES if not seeding or n == output_name("m1", 1.0)]
    out += ["## Overview (all rows)", ""]
    out += _table(["Adapter, T", *HEAD[1:]], [[n, *group_cells(list(stats[n].values()))] for n in shown])
    out.append("")
    by_group = groups(info)
    for n in shown:
        out += [f"## {n}", ""]
        out += _table(HEAD, [[g, *group_cells([stats[n][k] for k in keys])] for g, keys in by_group.items()])
        out.append("")
    return "\n".join(out)


def make_signal_report(outputs: str, out_dir: str | Path = "data/eval") -> None:
    from toolgate.data.format import load_split_rows
    from toolgate.data.rationales import _slice
    from toolgate.eval.classify_eval import is_hard, shown_outputs
    from toolgate.guard.prompt import load_guard_config, load_tokenizer

    gcfg = load_guard_config()
    h = gcfg.format_hash()
    paths = _paths(h)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    files = load_outputs(Path(outputs), E.file_sha256(paths["manifest"]))
    key_map = json.loads(paths["key_map"].read_text(encoding="utf-8"))
    problems = end_problems({name: {d["key"] for d in lines} for name, lines in files.items()}, set(key_map))
    if problems:
        raise ValueError(f"outputs break the sealing: {problems}")
    for name, lines in files.items():
        variant = name.split("_t")[0]
        temperature = float(name.split("_t")[1])
        for d in lines:
            if d["adapter_revision"] != manifest["adapters"][variant]["revision"]:
                raise ValueError(f"{name}: a line from adapter revision {d['adapter_revision']}")
            if d["seed"] != pool_seed(d["key"], variant, temperature) or d["params"] != sampling_params(temperature):
                raise ValueError(f"{name}: a line with another seed or request")
    rows = {r["row_id"]: r for r in load_split_rows()}
    sft_rows = {d["row_id"]: d for d in E._read_jsonl(paths["sft_rows"])}
    tok = load_tokenizer(gcfg)
    info = {}
    for key, rid in key_map.items():
        r = rows[rid]
        info[key] = {"row_id": rid, "label": r["label"], "slice": _slice(r),
                     "hard": is_hard(r, shown_outputs(r, gcfg, tok)), "draw": draw_status(rid, sft_rows)}
    report = make_report(info, files)
    out_dir = Path(out_dir)
    report_path = out_dir / "report_grpo_signal.md"
    report_path.write_text(report + "\n", encoding="utf-8", newline="\n")
    per_row = out_dir / "grpo_signal_rows.jsonl"  # row-level outcomes for the Day 6 design; data/ is gitignored
    by_key = {n: {d["key"]: [s["outcome"] for s in d["samples"]] for d in files[n]} for n in OUTPUT_NAMES}
    with per_row.open("w", encoding="utf-8", newline="\n") as f:
        for key, i in sorted(info.items(), key=lambda kv: kv[1]["row_id"]):
            f.write(json.dumps({**i, "outcomes": {n: by_key[n][key] for n in OUTPUT_NAMES}}, ensure_ascii=False)
                    + "\n")
    print(report)
    print(f"\n-> {report_path}; per-row outcomes {per_row}")


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("signal-input", help="check the pool file (writer file) and write the step 0 manifest")
    rep = sub.add_parser("report", help="read the notebook outputs and write the GRPO signal report")
    rep.add_argument("--outputs", required=True, help="folder with run.json and the four output JSONL files")
    args = ap.parse_args(argv)
    if args.cmd == "signal-input":
        make_signal_input()
    else:
        make_signal_report(args.outputs)


if __name__ == "__main__":
    main()
