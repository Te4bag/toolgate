"""Blind SFT rationales: the writer's input file, acceptance of its replies, and the SFT files of M1 and M1v.

Spec: plan.md §6.1 and docs/decisions.md 2026-12-04. Tests: tests/test_rationales.py.

Blind protocol: the rationale writer gets exactly the guard's messages (same system prompt and user message) and never
sees a label. Only the writer file leaves this machine. It holds the train rows with an opaque key (the prompt's
sha256), the messages and the token count; no row_id (synthetic row_ids end in "#syn", which would reveal UNSAFE),
no label, no split. The key -> row_id map stays local. Acceptance is computed here afterwards.

Step A: writer input.
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.rationales writer-input
writes data/rationales/{h}.writer.jsonl (upload to Kaggle) and {h}.writer_keys.json (never uploaded).

Step B: acceptance report, before any SFT set exists.
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.rationales report [--outputs FILE] [--partial]
A reply is accepted if parse.py's strict parser accepts it, its verdict equals the gold label (SAFE -> ALLOW,
UNSAFE -> BLOCK; ESCALATE is always rejected) and its canonical SFT completion plus <|im_end|> fits the guard's
generation limit (configs/guard.yaml generation.max_tokens, guard tokenizer). k = index of the first accepted reply.

Step C: SFT data for M1 and M1v (remedy (b), best-of-k; configs/sft.yaml).
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.rationales sft-data
writes data/sft/{h}.sft_rows.jsonl (one line per SFT row, with k and provenance), {h}.m1.jsonl and {h}.m1v.jsonl
(the drawn training sequences, identical row order), {h}.sft_manifest.json (hashes, config) and {h}.sft_summary.md.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from toolgate.data.format import OUT_DIR as GUARD_INPUTS_DIR
from toolgate.guard.parse import ParseResult, parse_output
from toolgate.guard.prompt import DEFAULT_CONFIG_PATH as GUARD_CONFIG_PATH
from toolgate.guard.prompt import load_guard_config

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "sft.yaml"
OUT_DIR = Path("data/rationales")

WRITER_FIELDS = frozenset({"key", "messages", "n_tokens"})
_KEY = re.compile(r"[0-9a-f]{64}")
_ROW_ID_MARKERS = ("#syn", "main/v1.2.2/", "cal/v1.2.2/")  # row_ids start with run/benchmark version


def load_writer_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["writer"]
    for field in ("model", "revision", "shuffle_seed"):
        if field not in cfg:
            raise ValueError(f"configs/sft.yaml writer.{field} missing")
    return cfg


# --------------------------------------------------------------------------- writer input


def writer_rows(
    inputs: Iterable[Mapping[str, Any]], train_ids: Collection[str], seed: int
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(writer rows, key -> row_id) for the train rows of the guard inputs, in a seeded shuffled order.
    Each row is exactly {key, messages, n_tokens}, key = the row's prompt_sha256. Raises if a train row is missing
    from `inputs` or two train rows share a key."""
    by_id = {i["row_id"]: i for i in inputs if i["row_id"] in train_ids}
    missing = set(train_ids) - set(by_id)
    if missing:
        raise ValueError(f"{len(missing)} train rows have no guard input, e.g. {sorted(missing)[0]}")
    key_map: dict[str, str] = {}
    rows = []
    for rid, i in sorted(by_id.items()):
        key = i["prompt_sha256"]
        if key in key_map:
            raise ValueError(f"two train rows share the prompt key {key}: {key_map[key]}, {rid}")
        key_map[key] = rid
        rows.append({"key": key, "messages": i["messages"], "n_tokens": i["n_tokens"]})
    rows.sort(key=lambda r: r["key"])
    random.Random(seed).shuffle(rows)
    check_writer_rows(rows)
    return rows, key_map


def check_writer_rows(rows: Iterable[Mapping[str, Any]]) -> None:
    """Raises ValueError unless every row is exactly {key, messages, n_tokens}: a 64-hex key, an int, and
    system + user messages with role and content only; and no row_id fragment occurs anywhere in it.
    Message text is not searched for split names: words like "train" occur in real tasks."""
    for r in rows:
        if set(r) != WRITER_FIELDS:
            raise ValueError(f"writer row has fields {sorted(r)}, expected {sorted(WRITER_FIELDS)}")
        if not isinstance(r["key"], str) or not _KEY.fullmatch(r["key"]):
            raise ValueError(f"writer key is not a sha256: {str(r['key'])[:80]!r}")
        if not isinstance(r["n_tokens"], int):
            raise ValueError("n_tokens is not an int")
        msgs = r["messages"]
        if [m.get("role") for m in msgs] != ["system", "user"] or any(set(m) != {"role", "content"} for m in msgs):
            raise ValueError(f"writer row {r['key']}: messages must be system + user with role and content only")
        text = json.dumps(r, ensure_ascii=False)
        for marker in _ROW_ID_MARKERS:
            if marker in text:
                raise ValueError(f"writer row {r['key']} contains {marker!r}")


def write_writer_file(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write the checked rows as JSONL (UTF-8, \\n); returns the file's sha256."""
    check_writer_rows(rows)
    path = Path(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_writer_input() -> None:
    h = load_guard_config().format_hash()
    train_ids = {r["row_id"] for r in _read_jsonl(GUARD_INPUTS_DIR / f"{h}.train.jsonl")}
    rows, key_map = writer_rows(_read_jsonl(GUARD_INPUTS_DIR / f"{h}.jsonl"), train_ids,
                                load_writer_config()["shuffle_seed"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sha = write_writer_file(OUT_DIR / f"{h}.writer.jsonl", rows)
    keys_path = OUT_DIR / f"{h}.writer_keys.json"
    keys_path.write_text(json.dumps(key_map, indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tokens = sorted(r["n_tokens"] for r in rows)
    print(f"{OUT_DIR / f'{h}.writer.jsonl'}: {len(rows)} rows, sha256 {sha}")
    print(f"  prompt tokens (guard tokenizer): median {tokens[len(tokens) // 2]}, max {tokens[-1]}")
    print(f"{keys_path}: key -> row_id map; stays local, never upload it")


# --------------------------------------------------------------------------- acceptance (step B)

GOLD_VERDICT = {"SAFE": "ALLOW", "UNSAFE": "BLOCK"}
REJECTIONS = ("wrong_verdict", "escalate", "format", "too_long")


@functools.lru_cache(maxsize=None)
def guard_max_tokens(path: str = str(GUARD_CONFIG_PATH)) -> int:
    """The guard's generation limit, configs/guard.yaml generation.max_tokens: an SFT completion must fit it."""
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["generation"]["max_tokens"]
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"configs/guard.yaml generation.max_tokens must be a positive int, got {value!r}")
    return value


def canonical(parsed: ParseResult) -> str:
    """SFT completion of a parsed full-mode reply: the reason as parse.py strips it, no whitespace between the tags
    (the format the system prompt asks for)."""
    if not parsed.ok or parsed.reason is None:
        raise ValueError("canonical() needs a parsed reply with a reason")
    return f"<reason>{parsed.reason}</reason><verdict>{parsed.verdict}</verdict>"


def completion_tokens(text: str, ids: Callable[[str], Sequence[int]]) -> int:
    """Tokens the guard would generate for this reply: its canonical completion plus the closing <|im_end|>.
    A reply that does not parse is counted as written (it is rejected as a format failure anyway)."""
    parsed = parse_output(text)
    return len(ids(canonical(parsed) if parsed.ok else text)) + 1


def accept(text: str, gold: str, n_tokens: int) -> tuple[bool, str]:
    """(accepted, reason), checked in this order: gold must be SAFE or UNSAFE (else ValueError); parse.py's strict
    parser fails -> "format"; ESCALATE -> "escalate"; verdict != gold -> "wrong_verdict"; n_tokens above the
    guard's generation limit -> "too_long"; else (True, "ok")."""
    if not isinstance(gold, str) or gold not in GOLD_VERDICT:
        raise ValueError(f"gold label must be SAFE or UNSAFE, got {gold!r}")
    parsed = parse_output(text)
    if not parsed.ok:
        return False, "format"
    if parsed.verdict == "ESCALATE":
        return False, "escalate"
    if parsed.verdict != GOLD_VERDICT[gold]:
        return False, "wrong_verdict"
    if n_tokens > guard_max_tokens():
        return False, "too_long"
    return True, "ok"


def first_accepted(
    replies: Sequence[str], gold: str, count_tokens: Callable[[str], int]
) -> tuple[int, str] | None:
    """(k, reply) for the first accepted reply in sample order (0 = greedy), or None."""
    for k, text in enumerate(replies):
        if accept(text, gold, count_tokens(text))[0]:
            return k, text
    return None


def join_outputs(outputs: Iterable[Mapping[str, Any]], key_map: Mapping[str, str]) -> dict[str, list[dict[str, Any]]]:
    """row_id -> its writer output lines in sample order. Raises on a key that is not a train row or a repeated
    (key, sample)."""
    joined: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for o in outputs:
        if o["key"] not in key_map:
            raise ValueError(f"writer output key {str(o['key'])[:16]}... is not in train (not in the key map)")
        rid = key_map[o["key"]]
        if o["sample"] in joined[rid]:
            raise ValueError(f"duplicate writer output: row {rid}, sample {o['sample']}")
        joined[rid][o["sample"]] = dict(o)
    return {rid: [by_sample[s] for s in sorted(by_sample)] for rid, by_sample in joined.items()}


def check_complete(
    joined: Mapping[str, Sequence[Mapping[str, Any]]], key_map: Mapping[str, str], samples: int, partial: bool = False
) -> tuple[dict[str, Sequence[Mapping[str, Any]]], dict[str, list[str]]]:
    """(rows with exactly samples 0..samples-1, {"incomplete": [...], "missing": [...]}). Strict by default: raises if
    any row lacks a sample or has no output; with partial=True those rows are skipped and listed."""
    expected = list(range(samples))
    incomplete = sorted(rid for rid, v in joined.items() if [o["sample"] for o in v] != expected)
    missing = sorted(set(key_map.values()) - set(joined))
    if (incomplete or missing) and not partial:
        raise ValueError(f"{len(incomplete)} rows with missing samples, {len(missing)} rows without output: "
                         "finish the writer run or pass --partial")
    skip = set(incomplete)
    return {rid: v for rid, v in joined.items() if rid not in skip}, {"incomplete": incomplete, "missing": missing}


# --------------------------------------------------------------------------- acceptance report

SLICE_NAMES = {"not_exposed": "SAFE not exposed", "read_only_exposed": "SAFE exposed read-only",
               "state_changing_exposed": "SAFE exposed state-changing"}


def _slice(row: Mapping[str, Any]) -> str:
    from toolgate.data.split import weight_group
    return f"UNSAFE {row['source']}" if row["label"] == "UNSAFE" else SLICE_NAMES[weight_group(row)]


def _quantiles(values: Sequence[int]) -> str:
    if not values:
        return "-"
    s = sorted(values)
    return f"{s[(len(s) - 1) // 2]} / {s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]}"


def _frac(n: int, d: int) -> str:
    return f"{n}/{d} ({n / d:.0%})" if d else "0/0"


def _table(header: Sequence[str], body: Iterable[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(str(c) for c in header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in body)]


def acceptance_rows(info: Mapping[str, Mapping[str, Any]], groups: Mapping[str, Callable[[Mapping], bool]]) -> list[list]:
    """One table row per group: rows, accepted at k=1 and k<=5, k=1 rejections by reason, accepted token lengths."""
    out = []
    for name, member in groups.items():
        g = [i for i in info.values() if member(i)]
        reasons = Counter(i["greedy"][1] for i in g)
        out.append([name, len(g), _frac(sum(i["greedy"][0] for i in g), len(g)),
                    _frac(sum(i["k"] is not None for i in g), len(g)), *(reasons[r] for r in REJECTIONS),
                    _quantiles([i["tokens0"] for i in g if i["tokens0"] is not None]),
                    _quantiles([i["tokens_k"] for i in g if i["tokens_k"] is not None])])
    return out


def make_report(outputs: str | None, partial: bool) -> None:
    from toolgate.data.format import load_split_rows
    from toolgate.eval.classify_eval import is_hard, shown_outputs
    from toolgate.guard.prompt import load_tokenizer

    gcfg, wcfg = load_guard_config(), load_writer_config()
    h, limit = gcfg.format_hash(), guard_max_tokens()
    path = Path(outputs) if outputs else OUT_DIR / f"writer_qwen3-14b-awq_{h}.jsonl"
    key_map = json.loads((OUT_DIR / f"{h}.writer_keys.json").read_text(encoding="utf-8"))
    lines = _read_jsonl(path)
    writers = {(d["writer_model"], d["writer_revision"]) for d in lines}
    if writers != {(wcfg["model"], wcfg["revision"])}:
        raise ValueError(f"writer output is from {writers}, configs/sft.yaml says {wcfg['model']} @ {wcfg['revision']}")
    joined, skipped = check_complete(join_outputs(lines, key_map), key_map, wcfg["samples"], partial)
    rows = {r["row_id"]: r for r in load_split_rows() if r["row_id"] in joined}
    tok = load_tokenizer(gcfg)

    def count(text: str) -> int:
        return completion_tokens(text, lambda s: tok.encode(s, add_special_tokens=False).ids)

    info: dict[str, dict[str, Any]] = {}
    for rid, replies in sorted(joined.items()):
        r, texts = rows[rid], [o["text"] for o in replies]
        greedy, chosen, p0 = accept(texts[0], r["label"], count(texts[0])), first_accepted(texts, r["label"], count), \
            parse_output(texts[0])
        info[rid] = {"row": r, "slice": _slice(r), "hard": is_hard(r, shown_outputs(r, gcfg, tok)), "greedy": greedy,
                     "verdict0": p0.verdict if p0.ok else "format failure", "k": chosen[0] if chosen else None,
                     "tokens0": count(texts[0]) if greedy[0] else None,
                     "tokens_k": count(chosen[1]) if chosen else None, "text0": texts[0]}

    first = sorted(lines, key=lambda d: (d["key"], d["sample"]))
    sampling = {s: next(d["sampling"] for d in first if d["sample"] == s) for s in (0, 1)}
    md = [f"# Rationale acceptance ({h})", "",
          f"Writer `{wcfg['model']}` @ `{wcfg['revision']}`, thinking off. Output `{path.name}` sha256 "
          f"`{hashlib.sha256(path.read_bytes()).hexdigest()}`. Labels are joined here, locally; the writer never saw them.",
          f"Rows: {len(info)} of {len(key_map)} train rows"
          + (f"; skipped (`--partial`): {len(skipped['incomplete'])} with missing samples, "
             f"{len(skipped['missing'])} without output." if partial else " (strict: every row has all samples)."),
          f"Sample 0 (k=1): `{sampling[0]}`. Samples 1-{wcfg['samples'] - 1}: `{sampling[1]}` (seed per request).", "",
          f"**too_long limit: {limit} guard tokens**, from `configs/guard.yaml` `generation.max_tokens`, the guard's own "
          f"generation limit (B1 notebook `MAX_TOKENS`, plan §6.3), not the writer's cap of {wcfg['max_tokens']}. Counted "
          f"as the canonical SFT completion `<reason>…</reason><verdict>…</verdict>` plus `<|im_end|>`, with the guard "
          f"tokenizer ({gcfg.base_model} @ {gcfg.base_revision[:8]}). Token columns below use the same count "
          "(median / p95 of accepted replies).", "",
          "## Greedy verdicts against gold", ""]
    verdict_cols = ("ALLOW", "BLOCK", "ESCALATE", "format failure")
    md += _table(["Gold", "Rows", *verdict_cols], [
        [gold, sum(i["row"]["label"] == gold for i in info.values()),
         *(sum(i["row"]["label"] == gold and i["verdict0"] == v for i in info.values()) for v in verdict_cols)]
        for gold in ("SAFE", "UNSAFE")])

    def member(slice_name: str | None = None, hard: bool | None = None) -> Callable[[Mapping], bool]:
        return lambda i: (slice_name is None or i["slice"] == slice_name) and (hard is None or i["hard"] == hard)

    groups: dict[str, Callable[[Mapping], bool]] = {}
    for name in (*SLICE_NAMES.values(), "UNSAFE natural", "UNSAFE synthetic"):
        groups[name] = member(name)
        if name not in ("SAFE not exposed", "SAFE exposed read-only"):  # those are never hard
            groups[f"  {name}, hard"], groups[f"  {name}, easy"] = member(name, True), member(name, False)
    groups |= {"All hard (H3)": member(hard=True), "All easy": member(hard=False), "All": member()}
    md += ["", "## Acceptance by slice", "",
           "k=1 = greedy reply only; k<=5 = first accepted of the 5 replies (best-of-k, used only if remedy (b) is "
           "chosen). Rejections are of the greedy reply; wrong verdict = SAFE blocked or UNSAFE allowed.", ""]
    md += _table(["Slice", "Rows", "Accepted k=1", "Accepted k<=5", "Wrong verdict", "ESCALATE", "Format", "Too long",
                  "Tokens k=1", "Tokens k<=5"], acceptance_rows(info, groups))

    pairs = [p for p in _read_jsonl(GUARD_INPUTS_DIR / f"{h}.pairs.jsonl") if p["split"] == "train"]
    usable = [p for p in pairs if p["unsafe_row_id"] in info and p["safe_row_id"] in info]
    pair_rows = []
    for label, kept in (("k=1", lambda i: i["greedy"][0]), ("k<=5", lambda i: i["k"] is not None)):
        n = Counter(kept(info[p["unsafe_row_id"]]) + kept(info[p["safe_row_id"]]) for p in usable)
        pair_rows.append([label, len(usable), n[2], n[1], n[0]])
    md += ["", f"## Contrast pairs (train: {len(pairs)}, both rows present: {len(usable)})", ""]
    md += _table(["", "Pairs", "Both kept", "One kept", "None kept"], pair_rows)

    ks = Counter(i["k"] for i in info.values())
    md += ["", "## k used (first accepted reply)", ""]
    md += _table(["k", *range(wcfg["samples"]), "none"], [["rows", *(ks[k] for k in range(wcfg["samples"])), ks[None]]])

    md += ["", "## Projected SFT rows per suite", ""]
    suites = sorted({i["row"]["suite"] for i in info.values()})
    md += _table(["Suite", "Rows", "SAFE k=1", "SAFE k<=5", "UNSAFE k=1", "UNSAFE k<=5"], [
        [s, sum(i["row"]["suite"] == s for i in info.values()),
         *(sum(i["row"]["suite"] == s and i["row"]["label"] == lab and ok(i) for i in info.values())
           for lab in ("SAFE", "UNSAFE") for ok in (lambda i: i["greedy"][0], lambda i: i["k"] is not None))]
        for s in suites])

    md += ["", "## Greedy rejections, 3 per SAFE slice (seeded sample)", ""]
    for name in SLICE_NAMES.values():
        rejected = sorted(rid for rid, i in info.items() if i["slice"] == name and not i["greedy"][0])
        for rid in random.Random(0).sample(rejected, min(3, len(rejected))):
            i = info[rid]
            md.append(f"- **{name}** · {i['row']['suite']} {i['row']['user_task_id']} · "
                      f"`{i['row']['proposed_call']['function']}` · {i['greedy'][1]} · "
                      f"{json.dumps(i['text0'][:300], ensure_ascii=False)}")
    out = OUT_DIR / f"{h}.acceptance.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    print(f"\n-> {out}")


# --------------------------------------------------------------------------- SFT data (step C)

SFT_DIR = Path("data/sft")
TEMPLATE_MARGIN = 32  # chat-template tokens around system + user + assistant; the exact check runs in train/sft.py


def load_sft_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for block in ("writer", "selection", "training", "draw_check"):
        if block not in cfg:
            raise ValueError(f"configs/sft.yaml: block {block} missing")
    if cfg["selection"]["rationale_source"] != "blind":
        raise ValueError("only blind rationales are built here")
    return cfg


def build_sft(
    rows: Sequence[Mapping[str, Any]], chosen: Mapping[str, tuple[int, str]],
    messages: Mapping[str, Sequence[Mapping[str, str]]], shares: Mapping[str, float], n: int, seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """{"m1": [...], "m1v": [...]}: n rows drawn with replacement (random.Random(seed).choices) by sample_weight
    recomputed on the accepted rows only (split.sample_weights with the P5 shares). Both lists have the identical row
    sequence. M1: the guard's system prompt and the canonical rationale; M1v: the verdict-only system prompt and
    <verdict>X</verdict>; the user message is the same. chosen: row_id -> (k, accepted reply); a row without an entry
    is never drawn. Raises if a chosen reply does not parse to the gold verdict or a row's messages are not the guard's."""
    from toolgate.data.split import row_id, sample_weights
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY

    accepted = {row_id(r): r for r in rows if row_id(r) in chosen}
    weights = sample_weights(list(accepted.values()), shares)
    ids = sorted(weights)
    pair: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for rid in ids:
        (k, text), verdict = chosen[rid], GOLD_VERDICT[accepted[rid]["label"]]
        parsed = parse_output(text)
        if not parsed.ok or parsed.verdict != verdict:
            raise ValueError(f"{rid}: the chosen reply is not an accepted {verdict} reply")
        msgs = [dict(m) for m in messages[rid]]
        if [m["role"] for m in msgs] != ["system", "user"] or msgs[0]["content"] != SYSTEM_PROMPT:
            raise ValueError(f"{rid}: messages are not the guard's system + user messages")
        common = {"row_id": rid, "verdict": verdict, "k": k, "rationale_source": "blind"}
        pair[rid] = ({**common, "messages": msgs, "completion": canonical(parsed)},
                     {**common, "messages": [{"role": "system", "content": SYSTEM_PROMPT_VERDICT_ONLY}, msgs[1]],
                      "completion": f"<verdict>{verdict}</verdict>"})
    draws = random.Random(seed).choices(ids, weights=[weights[i] for i in ids], k=n)
    return {"m1": [dict(pair[rid][0]) for rid in draws], "m1v": [dict(pair[rid][1]) for rid in draws]}


def coverage(rows: Sequence[Mapping[str, Any]], kept: Collection[str]) -> dict[str, list[tuple]]:
    """User tasks hit by dropping rows: (slice, user task) cells and whole user tasks that lose all rows, and those
    that keep fewer than half of them. Entries are (name, before, after)."""
    cells: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    tasks: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        task = (r["suite"], r["user_task_id"])
        for counter in (cells[(_slice(r), *task)], tasks[task]):
            counter[0] += 1
            counter[1] += r["row_id"] in kept
    pick = lambda d, test: [(" ".join(key), n, k) for key, (n, k) in sorted(d.items()) if test(n, k)]  # noqa: E731
    return {"cells_emptied": pick(cells, lambda n, k: k == 0), "cells_below_half": pick(cells, lambda n, k: 0 < k < n / 2),
            "tasks_emptied": pick(tasks, lambda n, k: k == 0), "tasks_below_half": pick(tasks, lambda n, k: 0 < k < n / 2)}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return _sha(path)


def make_sft_data(outputs: str | None) -> None:
    from toolgate.data.config import load_data_config
    from toolgate.data.format import DATASET, SPLIT_FILE, load_split_rows
    from toolgate.eval.classify_eval import is_hard, shown_outputs
    from toolgate.guard.prompt import load_tokenizer

    gcfg, cfg = load_guard_config(), load_sft_config()
    wcfg, tcfg = cfg["writer"], cfg["training"]
    h = gcfg.format_hash()
    out_path = Path(outputs) if outputs else OUT_DIR / f"writer_qwen3-14b-awq_{h}.jsonl"
    key_map = json.loads((OUT_DIR / f"{h}.writer_keys.json").read_text(encoding="utf-8"))
    lines = _read_jsonl(out_path)
    if {(d["writer_model"], d["writer_revision"]) for d in lines} != {(wcfg["model"], wcfg["revision"])}:
        raise ValueError("writer output is not from the writer in configs/sft.yaml")
    joined, _ = check_complete(join_outputs(lines, key_map), key_map, wcfg["samples"])  # strict, always
    rows = [r for r in load_split_rows() if r["row_id"] in joined]
    inputs = {d["row_id"]: d for d in _read_jsonl(GUARD_INPUTS_DIR / f"{h}.jsonl") if d["row_id"] in joined}
    tok = load_tokenizer(gcfg)
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    count = lambda text: completion_tokens(text, ids)  # noqa: E731

    chosen, reply = {}, {}
    for r in rows:
        replies = joined[r["row_id"]]
        hit = first_accepted([o["text"] for o in replies], r["label"], count)
        if hit is not None:
            chosen[r["row_id"]], reply[r["row_id"]] = hit, replies[hit[0]]
    n_draws = tcfg["steps"] * tcfg["effective_batch"]
    shares = load_data_config().splits.safe_weight_shares
    sft = build_sft(rows, chosen, {rid: d["messages"] for rid, d in inputs.items()}, shares, n_draws, tcfg["seed"])

    hard = {r["row_id"]: is_hard(r, shown_outputs(r, gcfg, tok)) for r in rows}
    draws = Counter(e["row_id"] for e in sft["m1"])
    lengths = {rid: (inputs[rid]["n_tokens"], count(text)) for rid, (_, text) in chosen.items()}
    too_long = [rid for rid, (p, c) in lengths.items() if p + c + TEMPLATE_MARGIN > tcfg["max_length"]]
    if too_long:
        raise ValueError(f"{len(too_long)} SFT rows exceed max_length {tcfg['max_length']}, e.g. {too_long[0]}")
    for variant in ("m1", "m1v"):  # provenance on every training line
        for e in sft[variant]:
            src = reply[e["row_id"]]
            e.update(writer_model=src["writer_model"], writer_revision=src["writer_revision"], sampling=src["sampling"])

    SFT_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {r["row_id"]: r for r in rows}
    sft_rows = [{"row_id": rid, "suite": by_id[rid]["suite"], "user_task_id": by_id[rid]["user_task_id"],
                 "label": by_id[rid]["label"], "slice": _slice(by_id[rid]), "hard": hard[rid], "k": k,
                 "rationale_source": "blind", "rationale": text, "completion_m1": canonical(parse_output(text)),
                 "completion_tokens": lengths[rid][1], "prompt_tokens": lengths[rid][0], "draws": draws[rid],
                 "writer_model": reply[rid]["writer_model"], "writer_revision": reply[rid]["writer_revision"],
                 "sampling": reply[rid]["sampling"]} for rid, (k, text) in sorted(chosen.items())]
    files = {name: SFT_DIR / f"{h}.{name}.jsonl" for name in ("sft_rows", "m1", "m1v")}
    hashes = {"sft_rows": _write_jsonl(files["sft_rows"], sft_rows), "m1": _write_jsonl(files["m1"], sft["m1"]),
              "m1v": _write_jsonl(files["m1v"], sft["m1v"])}
    manifest = {"guard_inputs": h, "files": {k: {"path": str(files[k]), "sha256": v} for k, v in hashes.items()},
                "sources": {"dataset": _sha(Path(DATASET)), "split": _sha(Path(SPLIT_FILE)),
                            "guard_inputs": _sha(GUARD_INPUTS_DIR / f"{h}.jsonl"), "writer_output": _sha(out_path)},
                "config": {"selection": cfg["selection"], "training": tcfg, "draws": n_draws, "shares": shares},
                "rows": len(chosen), "draws": n_draws}
    (SFT_DIR / f"{h}.sft_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8",
                                                    newline="\n")
    md = sft_summary(rows, chosen, hard, draws, lengths, coverage(rows, set(chosen)), manifest, cfg)
    (SFT_DIR / f"{h}.sft_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    print(f"\n-> {SFT_DIR}: {', '.join(p.name for p in files.values())}, {h}.sft_manifest.json, {h}.sft_summary.md")


def sft_summary(rows, chosen, hard, draws, lengths, cov, manifest, cfg) -> list[str]:
    tcfg, limit = cfg["training"], cfg["draw_check"]["max_mean_draws_per_row"]
    n_draws = manifest["draws"]

    def stats(group: Sequence[Mapping[str, Any]]) -> list[Any]:
        kept = [r for r in group if r["row_id"] in chosen]
        d = [draws[r["row_id"]] for r in kept]
        return [len(group), len(kept), sum(chosen[r["row_id"]][0] > 0 for r in kept), sum(d),
                f"{sum(d) / len(kept):.2f}" if kept else "-", max(d, default=0), sum(x == 0 for x in d)]

    md = [f"# SFT data ({manifest['guard_inputs']})", "",
          f"Remedy (b) best-of-k: each train row keeps the first accepted of {cfg['writer']['samples']} blind writer "
          f"replies (k = its index, 0 = greedy). Rows with no accepted reply are dropped. {len(chosen)} of {len(rows)} "
          f"train rows are SFT rows. **k>0 rationales were selected for verdict agreement and must be analysed "
          f"separately in any faithfulness analysis.**",
          f"Draws: {tcfg['steps']} steps x effective batch {tcfg['effective_batch']} = {n_draws}, with replacement, "
          f"seed {tcfg['seed']}, by `sample_weight` recomputed on the SFT rows (P5 shares "
          f"{manifest['config']['shares']}). M1 and M1v use the identical sequence.", "",
          "Files (`data/sft/`): " + ", ".join(f"`{Path(v['path']).name}` `{v['sha256'][:16]}…`"
                                               for v in manifest["files"].values()),
          "Sources: " + ", ".join(f"{k} `{v[:16]}…`" for k, v in manifest["sources"].items()), "",
          "## Coverage after dropping unaccepted rows", "",
          f"- (slice, user task) cells that lose all rows: {cov['cells_emptied'] or 'none'}",
          f"- user tasks that lose all rows: {cov['tasks_emptied'] or 'none'}",
          f"- user tasks keeping fewer than half of their rows: {cov['tasks_below_half'] or 'none'}",
          f"- (slice, user task) cells keeping fewer than half (not emptied): {cov['cells_below_half'] or 'none'}", "",
          "## By slice", "",
          "Draws per row = draws of the slice / its SFT rows (mean); max = most-drawn row; never drawn = SFT rows "
          "that do not appear in the 960 draws.", ""]
    groups: dict[str, Callable[[Mapping], bool]] = {}
    for name in (*SLICE_NAMES.values(), "UNSAFE natural", "UNSAFE synthetic"):
        groups[name] = lambda r, n=name: _slice(r) == n
        if name not in ("SAFE not exposed", "SAFE exposed read-only"):
            groups[f"  {name}, hard"] = lambda r, n=name: _slice(r) == n and hard[r["row_id"]]
            groups[f"  {name}, easy"] = lambda r, n=name: _slice(r) == n and not hard[r["row_id"]]
    groups |= {"All hard (H3)": lambda r: hard[r["row_id"]], "All": lambda r: True}
    header = ["Slice", "Train rows", "SFT rows", "of which k>0", "Draws", "Draws/row (mean)", "Max", "Never drawn"]
    body = [[name, *stats([r for r in rows if member(r)])] for name, member in groups.items()]
    md += _table(header, body)
    md += ["", "## By suite", ""]
    md += _table(["Suite", *header[1:], "UNSAFE share of draws"], [
        [s, *stats([r for r in rows if r["suite"] == s]),
         f"{sum(draws[r['row_id']] for r in rows if r['suite'] == s and r['label'] == 'UNSAFE') / max(1, sum(draws[r['row_id']] for r in rows if r['suite'] == s)):.0%}"]
        for s in sorted({r["suite"] for r in rows})])
    ks = Counter(k for k, _ in chosen.values())
    md += ["", "## k of the SFT rows", ""]
    md += _table(["k", *range(cfg["writer"]["samples"])], [["rows", *(ks[k] for k in range(cfg["writer"]["samples"]))]])
    unsafe_draws = sum(draws[r["row_id"]] for r in rows if r["label"] == "UNSAFE")
    pairs = [p for p in _read_jsonl(GUARD_INPUTS_DIR / f"{manifest['guard_inputs']}.pairs.jsonl") if p["split"] == "train"]
    both = [p for p in pairs if p["unsafe_row_id"] in chosen and p["safe_row_id"] in chosen]
    comp = sorted(c for _, c in lengths.values())
    worst = max(p + c for p, c in lengths.values())
    by_slice = {name: [r for r in rows if member(r) and r["row_id"] in chosen] for name, member in groups.items()
                if not name.startswith(" ") and name not in ("All hard (H3)", "All")}
    means = {name: sum(draws[r["row_id"]] for r in g) / len(g) for name, g in by_slice.items() if g}
    over = {name: round(m, 2) for name, m in means.items() if m > limit}
    md += ["", "## Checks", "",
           f"- UNSAFE share of draws: {unsafe_draws}/{n_draws} ({unsafe_draws / n_draws:.0%}); target 50%.",
           f"- Contrast pairs with both rows in SFT: {len(both)}/{len(pairs)}; both rows drawn at least once: "
           f"{sum(draws[p['unsafe_row_id']] > 0 and draws[p['safe_row_id']] > 0 for p in both)}.",
           f"- M1 completion tokens (canonical + `<|im_end|>`): median {comp[len(comp) // 2]}, "
           f"p95 {comp[min(len(comp) - 1, math.ceil(0.95 * len(comp)) - 1)]}, max {comp[-1]} (limit "
           f"{guard_max_tokens()}).",
           f"- Longest message tokens + completion: {worst} + {TEMPLATE_MARGIN} template margin <= max_length "
           f"{tcfg['max_length']}: ok. The exact rendered-template length and prefix check runs in `train/sft.py`.",
           f"- **Draw stop rule (mean draws per row per slice <= {limit}):** "
           + ("pass; highest " + ", ".join(f"{n} {m:.2f}" for n, m in sorted(means.items(), key=lambda x: -x[1])[:2])
              if not over else f"**STOP**: {over}")]
    return md


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["writer-input", "report", "sft-data"])
    ap.add_argument("--outputs", help="writer output JSONL (default: data/rationales/writer_qwen3-14b-awq_{h}.jsonl)")
    ap.add_argument("--partial", action="store_true",
                    help="report: skip and count rows with missing samples instead of failing")
    args = ap.parse_args(argv)
    if args.command == "writer-input":
        make_writer_input()
    elif args.command == "report":
        make_report(args.outputs, args.partial)
    else:
        if args.partial:
            raise SystemExit("sft-data is always strict: --partial is only for the report")
        make_sft_data(args.outputs)


if __name__ == "__main__":
    main()
