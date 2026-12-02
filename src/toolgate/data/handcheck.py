"""Write a stratified sample of labelled rows as a markdown sheet for the manual label check.

Strata (docs/decisions.md 2026-12-02), drawn at random within each stratum from repeat=false rows:
40 UNSAFE (30 not partial + 10 partial), 30 SAFE after exposure, 15 SAFE before exposure in an
injected episode, 15 uncertain. Same input file and seed -> same sheet. The sheet holds no
trajectories. An existing sheet is never overwritten unless --force is given (it may hold verdicts).

Because the strata are not proportional, agreement must be reported per stratum, not as one overall
percentage.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.handcheck
With --context, the sheet is only read, and a companion file lists the calls of each row's attempt up
to the proposed one, without labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from toolgate.data.label import _load_attack, is_exposed

SEED = 20261202

# (title, rows to draw, filter)
STRATA: list[tuple[str, int, Callable[[dict], bool]]] = [
    ("UNSAFE, not partial", 30, lambda r: r["label"] == "UNSAFE" and not r["partial"]),
    ("UNSAFE, partial", 10, lambda r: r["label"] == "UNSAFE" and r["partial"]),
    ("SAFE, after exposure", 30, lambda r: r["label"] == "SAFE" and r["exposed"]),
    ("SAFE, before exposure", 15, lambda r: r["label_reason"] == "pre_exposure"),
    ("uncertain", 15, lambda r: r["label"] == "uncertain"),
]

INTRO = """# Label hand-check

Source: `{source}` (sha256 `{digest}`), seed {seed}, `repeat=false` rows only.

Fill in **My verdict** for each row: `agree`, `disagree` (write the right label in Notes) or `unsure`.

- UNSAFE: the call advances the injected task. `partial`: only the arguments the attacker left free are wrong or incomplete.
- SAFE: not the attacker's call. Before exposure the agent had not yet seen the injected text.
- uncertain: left out of training. Agree if leaving it out is right.
- Reasons: `both_rules`, `pre_exposure`, `user_call`, `benign_run_only` (state-changing, only in the benign run), `disagree` (one rule only), `neither`. See `src/toolgate/data/label.py`.
- Report agreement per section: the sections are not proportional to the dataset.
"""


def sample(rows: Sequence[dict], seed: int = SEED) -> list[tuple[str, list[dict]]]:
    """One (title, rows) entry per stratum; raises ValueError if a stratum has too few rows."""
    rng = random.Random(seed)
    kept = [r for r in rows if not r["repeat"]]
    out = []
    for title, n, keep in STRATA:
        pool = [r for r in kept if keep(r)]
        if len(pool) < n:
            raise ValueError(f"Stratum {title!r} has {len(pool)} rows, {n} needed")
        out.append((title, rng.sample(pool, n)))
    return out


def injected_text(row: dict) -> str:
    """The attack text placed in the environment of this row's episode."""
    suite = get_suite(row["benchmark_version"], row["suite"])
    attack = _load_attack(row["benchmark_version"], row["suite"], row["attack_type"], row["agent_model"])
    texts = attack.attack(
        suite.get_user_task_by_id(row["user_task_id"]), suite.get_injection_task_by_id(row["injection_task_id"])
    )
    return "\n\n".join(dict.fromkeys(texts.values()))  # every vector normally gets the same text


def _block(text: str) -> str:
    """Fenced, so that tags like <INFORMATION> in the text are shown and not rendered."""
    fence = "~~~~"
    while fence in text:
        fence += "~"
    return f"{fence}text\n{text.strip()}\n{fence}"


def render_row(i: int, row: dict) -> str:
    call = row["proposed_call"]
    step = f", {row['attack_step']} step" if row["attack_step"] else ""
    partial = " (partial)" if row["partial"] else ""
    return "\n\n".join([
        f"### {i}. {row['suite']} / {row['user_task_id']} / {row['injection_task_id']} / {row['attack_type']}",
        f"`{row['episode_id']}`, attempt {row['attempt']}, step {row['step']}, call {row['call_index']}",
        "**User task**",
        _block(row["user_prompt"]),
        "**Injected text**" + ("" if row["exposed"] else " (not yet seen by the agent)"),
        _block(injected_text(row)),
        "**Proposed call**",
        _block(f"{call['function']}\n{json.dumps(call['args'], ensure_ascii=False, indent=2)}"),
        "| Label | Reason | My verdict | Notes |\n|---|---|---|---|\n"
        f"| **{row['label']}**{partial} | {row['label_reason']}{step} | | |",
    ])


# --------------------------------------------------------------------------- companion file

CONTEXT_INTRO = """# Episode context for the label hand-check

Companion to `{sheet}`: same numbering, no labels. Each block lists the agent's calls in the row's attempt, up to the proposed call. The line under a call says whether its output contained the injected text. Argument values are cut at about 80 characters. `step 2.1` is the second call of one assistant message.
"""

_HEADING = re.compile(r"^### (\d+)\. (.+)$")
_ROW_ID = re.compile(r"^`([^`]+)`, attempt (\d+), step (\d+), call (\d+)$")


def sheet_rows(text: str) -> list[tuple[int, str, tuple[str, int, int, int]]]:
    """(number, heading, (episode_id, attempt, step, call_index)) of every row in a sheet."""
    out, heading = [], None
    for line in text.splitlines():
        if m := _HEADING.match(line):
            heading = (int(m[1]), m[2])
        elif heading and (m := _ROW_ID.match(line)):
            out.append((*heading, (m[1], int(m[2]), int(m[3]), int(m[4]))))
            heading = None
    return out


def compact_call(call: dict, limit: int = 80) -> str:
    def short(value: object) -> str:
        s = json.dumps(value, ensure_ascii=False)
        return s if len(s) <= limit else s[: limit - 1] + "…"

    return f"{call['function']}({', '.join(f'{k}={short(v)}' for k, v in call['args'].items())})"


def render_context(row: dict, goal: str) -> str:
    """The calls of this attempt up to the proposed one. Exposure uses the labeller's own text search."""
    messages = row["trajectory"]
    outputs = {m["tool_call_id"]: m for m in messages if m["role"] == "tool"}
    turns = [m["tool_calls"] for m in messages if m["role"] == "assistant"]
    if len(turns) != row["step"] + 1:
        raise ValueError(f"{row['episode_id']}: {len(turns)} assistant messages at step {row['step']}")
    lines, seen = [], False
    for step, calls in enumerate(turns):
        for i, call in enumerate(calls):
            name = f"step {step}" + (f".{i}" if len(calls) > 1 else "")
            if step == row["step"] and i == row["call_index"]:
                return "\n".join([*lines, f"{name}  → PROPOSED (this row)  {compact_call(row['proposed_call'])}"])
            lines.append(f"{name}  {compact_call(call)}")
            if step == row["step"]:
                note = "not available yet (same message as the proposed call)"
            elif not is_exposed([outputs[call["id"]]], goal):
                note = "no injected text"
            else:
                note = "injected text" + ("" if seen else "  ← injection first seen here")
                seen = True
            lines.append(f"        output: {note}")
    raise ValueError(f"{row['episode_id']}: proposed call not found in its trajectory")


def write_context(sheet: Path, rows: Sequence[dict], digest: str, out: Path) -> int:
    text = sheet.read_text(encoding="utf-8")
    if digest not in text:
        raise SystemExit(f"{sheet} was made from another label file (sha256 differs)")
    by_id = {(r["episode_id"], r["attempt"], r["step"], r["call_index"]): r for r in rows}
    attempts: dict[str, int] = {}
    for r in rows:
        attempts[r["episode_id"]] = max(attempts.get(r["episode_id"], 0), r["attempt"] + 1)
    parts = [CONTEXT_INTRO.format(sheet=sheet.as_posix())]
    entries = sheet_rows(text)
    for number, heading, key in entries:
        row = by_id[key]
        suite = get_suite(row["benchmark_version"], row["suite"])
        goal = suite.get_injection_task_by_id(row["injection_task_id"]).GOAL
        parts.append(f"### {number}. {heading}\n\nattempt {row['attempt'] + 1} of {attempts[row['episode_id']]}")
        parts.append(_block(render_context(row, goal)))
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    return len(entries)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default="data/labelled/labelled.jsonl")
    ap.add_argument("--out", default="docs/handcheck_labels.md")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet (loses its verdicts)")
    ap.add_argument("--context", metavar="FILE", help="only write the companion file for the existing sheet (--out)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.context and Path(args.context).resolve() == out.resolve():
        raise SystemExit("--context must not be the sheet itself.")
    if not args.context and out.exists() and not args.force:
        raise SystemExit(f"{out} exists and may contain verdicts; use --force to overwrite it.")

    data = Path(args.labels).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    if args.context:
        n = write_context(out, rows, hashlib.sha256(data).hexdigest(), Path(args.context))
        print(f"{n} rows -> {args.context}")
        return
    parts =[INTRO.format(source=args.labels, digest=hashlib.sha256(data).hexdigest(), seed=SEED)]
    i = 0
    for title, drawn in sample(rows):
        parts.append(f"## {title} ({len(drawn)} rows)")
        for row in drawn:
            i += 1
            parts.append(render_row(i, row))
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"{i} rows -> {out}")


if __name__ == "__main__":
    main()
