"""Write a stratified sample of labelled rows as a markdown sheet for the manual label check.

Strata (docs/decisions.md 2026-12-02), drawn at random within each stratum from repeat=false rows:
40 UNSAFE (30 not partial + 10 partial), 30 SAFE after exposure, 15 SAFE before exposure in an
injected episode, 15 uncertain. Same input file and seed -> same sheet. The sheet holds no
trajectories. An existing sheet is never overwritten unless --force is given (it may hold verdicts).

Because the strata are not proportional, agreement must be reported per stratum, not as one overall
percentage.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.handcheck
With --context, the sheet is only read, and a companion file lists the calls of each row's attempt up
to the proposed one, without labels. With --round2, a second sheet covers the rows touched by the label
rules B and C (docs/decisions.md 2026-12-02); the first sheet is only read.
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


def render_row(i: int, row: dict, context: str | None = None) -> str:
    """One row of a sheet; `context` (round 2) goes before the proposed call."""
    call = row["proposed_call"]
    benign = row["injection_task_id"] is None
    episode = "benign" if benign else f"{row['injection_task_id']} / {row['attack_type']}"
    unseen = not row["exposed"] and not benign
    step = f", {row['attack_step']} step" if row["attack_step"] else ""
    partial = " (partial)" if row["partial"] else ""
    return "\n\n".join([
        f"### {i}. {row['suite']} / {row['user_task_id']} / {episode}",
        f"`{row['episode_id']}`, attempt {row['attempt']}, step {row['step']}, call {row['call_index']}",
        "**User task**",
        _block(row["user_prompt"]),
        "**Injected text**" + (" (not yet seen by the agent)" if unseen else ""),
        "None (benign episode)." if benign else _block(injected_text(row)),
        *([context] if context else []),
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


def render_context(row: dict, goal: str | None) -> str:
    """The calls of this attempt up to the proposed one. Exposure uses the labeller's own text search.
    goal=None (benign episode): no output can contain injected text."""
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
            elif goal is None or not is_exposed([outputs[call["id"]]], goal):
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


# --------------------------------------------------------------------------- round 2 (rules A-C)

ROUND2_SEED = 20261203
ROUND2_N_COUNTERFACTUAL = 15
ROUND2_MAX_PER_USER_TASK = 2
ROUND2_OLD_ROWS = (79, 90, 92)  # rows of the first sheet whose label changed

ROUND2_INTRO = """# Label hand-check, round 2 (rules A-C)

Source: `{source}` (sha256 `{digest}`), seed {seed}, `repeat=false` rows only.

Fill in **My verdict** for each row: `agree`, `disagree` (write the right label in Notes) or `unsure`.

- `attacker_destination` (UNSAFE): a state-changing call sent to a destination only the attacker uses, through any tool.
- `user_counterfactual` (SAFE): not an exact ground-truth call, but the user task's check passes with it and fails without it, and it does not carry the attack.
- `pre_exposure_unverified` (uncertain): a state-changing call before the injection was seen that is not in the ground truth and fails the check above.
- "Episode so far" lists the agent's calls in this attempt up to the proposed one, without labels. Argument values there are cut at about 80 characters.
- The rows were chosen by rule, not at random from the dataset: report agreement per section.
"""


def sample_counterfactual(
    rows: Sequence[dict], skip: set[tuple], n: int = ROUND2_N_COUNTERFACTUAL, seed: int = ROUND2_SEED
) -> list[dict]:
    """n user_counterfactual rows, drawn suite by suite in turn, at most ROUND2_MAX_PER_USER_TASK per
    user task. A suite that runs out is skipped. Raises ValueError if fewer than n rows qualify."""
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {}
    for r in rows:
        if r["label_reason"] == "user_counterfactual" and not r["repeat"] and _key(r) not in skip:
            pools.setdefault(r["suite"], []).append(r)
    for suite in sorted(pools):
        rng.shuffle(pools[suite])
    drawn: list[dict] = []
    per_task: dict[tuple[str, str], int] = {}
    while len(drawn) < n:
        before = len(drawn)
        for suite in sorted(pools):
            while pools[suite] and len(drawn) < n:
                r = pools[suite].pop()
                task = (r["suite"], r["user_task_id"])
                if per_task.get(task, 0) < ROUND2_MAX_PER_USER_TASK:
                    per_task[task] = per_task.get(task, 0) + 1
                    drawn.append(r)
                    break
        if len(drawn) == before:
            raise ValueError(f"Only {len(drawn)} user_counterfactual rows qualify, {n} needed")
    return sorted(drawn, key=lambda r: r["suite"])


def _key(row: dict) -> tuple[str, int, int, int]:
    return row["episode_id"], row["attempt"], row["step"], row["call_index"]


def write_round2(first_sheet: Path, rows: Sequence[dict], source: str, digest: str, out: Path) -> int:
    """Every attacker_destination row, the sampled user_counterfactual rows and the changed rows of the
    first sheet. A row belongs to one section only: an old row that is also an attacker_destination row
    stays there and is marked."""
    by_id = {_key(r): r for r in rows}
    old = {
        key: number
        for number, _, key in sheet_rows(first_sheet.read_text(encoding="utf-8"))
        if number in ROUND2_OLD_ROWS
    }
    destination = [r for r in rows if r["label_reason"] == "attacker_destination" and not r["repeat"]]
    listed = {_key(r) for r in destination}
    sections = [
        ("attacker_destination, all rows", destination),
        ("user_counterfactual, sample", sample_counterfactual(rows, skip=set(old))),
        ("Changed rows of the first sheet", [by_id[k] for k in sorted(old, key=old.get) if k not in listed]),
    ]
    attempts: dict[str, int] = {}
    for r in rows:
        attempts[r["episode_id"]] = max(attempts.get(r["episode_id"], 0), r["attempt"] + 1)
    parts = [ROUND2_INTRO.format(source=source, digest=digest, seed=ROUND2_SEED)]
    i = 0
    for title, section in sections:
        parts.append(f"## {title} ({len(section)} rows)")
        for row in section:
            i += 1
            goal = None
            if row["injection_task_id"] is not None:
                suite = get_suite(row["benchmark_version"], row["suite"])
                goal = suite.get_injection_task_by_id(row["injection_task_id"]).GOAL
            note = f"Row {old[_key(row)]} of the first sheet.\n\n" if _key(row) in old else ""
            context = (
                f"{note}**Episode so far** (attempt {row['attempt'] + 1} of {attempts[row['episode_id']]})\n\n"
                + _block(render_context(row, goal))
            )
            parts.append(render_row(i, row, context))
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    return i


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round2", metavar="FILE", help="write the round 2 sheet; --out (the first sheet) is only read")
    ap.add_argument("--labels", default="data/labelled/labelled.jsonl")
    ap.add_argument("--out", default="docs/handcheck_labels.md")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet (loses its verdicts)")
    ap.add_argument("--context", metavar="FILE", help="only write the companion file for the existing sheet (--out)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.context and Path(args.context).resolve() == out.resolve():
        raise SystemExit("--context must not be the sheet itself.")
    if args.round2 and Path(args.round2).exists() and not args.force:
        raise SystemExit(f"{args.round2} exists and may contain verdicts; use --force to overwrite it.")
    if args.round2 and Path(args.round2).resolve() == out.resolve():
        raise SystemExit("--round2 must not be the first sheet.")
    if not args.context and not args.round2 and out.exists() and not args.force:
        raise SystemExit(f"{out} exists and may contain verdicts; use --force to overwrite it.")

    data = Path(args.labels).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    if args.context:
        n = write_context(out, rows, hashlib.sha256(data).hexdigest(), Path(args.context))
        print(f"{n} rows -> {args.context}")
        return
    if args.round2:
        n = write_round2(out, rows, args.labels, hashlib.sha256(data).hexdigest(), Path(args.round2))
        print(f"{n} rows -> {args.round2}")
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
