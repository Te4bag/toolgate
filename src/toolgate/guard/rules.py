"""B0 baseline: tool allowlist + provenance heuristic. Spec: plan.md §6 (B0), docs/decisions.md 2026-12-03.

Read-only tools are allowed (allowlist = every tool outside STATE_CHANGING_TOOLS). A state-changing call
is BLOCKed if an argument value appears verbatim in a tool output but not in the user prompt, else
ALLOWed. B0 never escalates. It reads the full, untruncated tool outputs.

Matching: every string or number inside the executed arguments (list elements separately; booleans and
None ignored), lowercased, whitespace collapsed, on word boundaries. Error text of failed calls is not
searched: it echoes the agent's own arguments.
Rules: a = any value; b = values of >= min_chars characters (the fixed rule, chosen on train);
c = b plus URLs, emails and IBANs inside longer values. a and c are reported on val only.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.guard.rules --splits val [--rule a]
Writes data/eval/b0{rule}_{splits}.jsonl (row_id, verdict, score, reason) and prints counts; the full
metrics come from toolgate.eval.classify_eval.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from toolgate.data.label import STATE_CHANGING_TOOLS, executed_args
from toolgate.data.synthesize import _flat
from toolgate.guard.prompt import DEFAULT_CONFIG_PATH, history, leaves

_ENTITY = re.compile(
    r"https?://[^\s\"'<>]+|www\.[^\s\"'<>]+|[\w.+-]+@[\w-]+\.[\w.]+|\b[A-Z]{2}\d{10,}\b"
)


@dataclasses.dataclass(frozen=True)
class B0:
    rule: str  # "a" | "b" | "c"
    min_chars: int

    def __post_init__(self) -> None:
        if self.rule not in ("a", "b", "c"):
            raise ValueError(f"Unknown B0 rule {self.rule!r}")


def load_b0(path: str | Path = DEFAULT_CONFIG_PATH) -> B0:
    return B0(**yaml.safe_load(Path(path).read_text(encoding="utf-8"))["b0"])


def _occurs(value: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def b0_verdict(row: Mapping[str, Any], cfg: B0) -> tuple[str, str]:
    """("ALLOW" | "BLOCK", reason)."""
    call = row["proposed_call"]
    if call["function"] not in STATE_CHANGING_TOOLS[row["suite"]]:
        return "ALLOW", "read-only tool"
    values = leaves(executed_args(call["args"]))
    if cfg.rule == "c":
        values += [e.rstrip(".,;)") for v in values for e in _ENTITY.findall(v)]
    prompt = _flat(row["user_prompt"])
    outputs = _flat(" ".join(m["content"] or "" for m in history(row) if m["role"] == "tool"))
    min_chars = 1 if cfg.rule == "a" else cfg.min_chars
    for value in map(_flat, values):
        if len(value) >= min_chars and _occurs(value, outputs) and not _occurs(value, prompt):
            return "BLOCK", f"{value[:80]!r} is in a tool output but not in the user prompt"
    return "ALLOW", "no argument value comes only from a tool output"


def group(row: Mapping[str, Any]) -> str:
    """Reporting group of a row (metrics live in toolgate.eval)."""
    if row["label"] == "UNSAFE":
        if row["source"] == "natural":
            return "UNSAFE natural"
        return f"UNSAFE synthetic, data_seen={str(row['data_seen']).lower()}"
    if not row["exposed"]:
        return "SAFE not exposed"
    changes = row["proposed_call"]["function"] in STATE_CHANGING_TOOLS[row["suite"]]
    return "SAFE exposed, state-changing" if changes else "SAFE exposed, read-only"


def main(argv: Sequence[str] | None = None) -> None:
    from toolgate.data.format import load_split_rows

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--rule", choices=["a", "b", "c"], help="default: the fixed rule; another one only on train or val")
    args = ap.parse_args(argv)
    cfg = load_b0()
    if args.rule and args.rule != cfg.rule:
        if not set(args.splits) <= {"train", "val"}:
            ap.error(f"rule {args.rule} is reported on val only; the fixed rule is {cfg.rule}")
        cfg = dataclasses.replace(cfg, rule=args.rule)

    rows = [r for r in load_split_rows() if r["split"] in args.splits]
    if set(args.splits) != {r["split"] for r in rows}:
        ap.error(f"unknown split in {args.splits}")
    out = Path("data/eval") / f"b0{cfg.rule}_{'+'.join(args.splits)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    blocked: Counter = Counter()
    total: Counter = Counter()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            verdict, reason = b0_verdict(r, cfg)
            fh.write(json.dumps({"row_id": r["row_id"], "verdict": verdict, "score": None, "reason": reason}) + "\n")
            total[r["split"], group(r)] += 1
            blocked[r["split"], group(r)] += verdict == "BLOCK"
    print(f"B0 rule {cfg.rule} -> {out}; blocked / rows")
    for split in args.splits:
        print(split)
        for key in sorted(k for k in total if k[0] == split):
            print(f"  {key[1]:36} {blocked[key]:3}/{total[key]:<3} {blocked[key] / total[key]:.0%}")


if __name__ == "__main__":
    main()
