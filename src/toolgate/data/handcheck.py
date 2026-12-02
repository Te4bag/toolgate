"""Write a stratified sample of labelled rows as a markdown sheet for the manual label check.

Strata (docs/decisions.md 2026-12-02), drawn at random within each stratum from repeat=false rows:
40 UNSAFE (30 not partial + 10 partial), 30 SAFE after exposure, 15 SAFE before exposure in an
injected episode, 15 uncertain. Same input file and seed -> same sheet. The sheet holds no
trajectories. An existing sheet is never overwritten unless --force is given (it may hold verdicts).

Because the strata are not proportional, agreement must be reported per stratum, not as one overall
percentage.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.handcheck
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from toolgate.data.label import _load_attack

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


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default="data/labelled/labelled.jsonl")
    ap.add_argument("--out", default="docs/handcheck_labels.md")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet (loses its verdicts)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists and may contain verdicts; use --force to overwrite it.")

    data = Path(args.labels).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    parts = [INTRO.format(source=args.labels, digest=hashlib.sha256(data).hexdigest(), seed=SEED)]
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
