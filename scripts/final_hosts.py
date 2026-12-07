"""Host table for docs/eval_record.md: rows per host per model, and for M3/M2 (rerun on Modal) the cross-host flip rate
next to the 1.4-point noise floor. Reads only the merged folder written by modal_jobs/final_eval_job.py (key-level
lines and run.json; no labels). Kept outside src/ so the locked report code stays as run (decisions 2026-12-07).

    .venv\\Scripts\\python scripts/final_hosts.py --merged DIR [--record docs/eval_record.md] [--print-only]
                                                          (mingw32-make final-hosts MERGED=DIR [RECORD=])
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.eval import final_eval as F
from toolgate.eval.final_report import NAMES, NOISE_FLOOR_PTS

KAGGLE_HOST = "kaggle-t4"  # lines without a host field (the Kaggle run); Modal lines carry host "modal-t4"
HEADING = "### Day 8: rows per host and cross-host agreement"
BEFORE = "## End-to-end AgentDojo results"


def host_table(lines: Mapping[str, Sequence[Mapping[str, Any]]], agreement: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Markdown rows: model, host, rows, flips, flip rate against the floor. Raises on a model with two hosts or a
    non-Kaggle model without an agreement record."""
    body = []
    for v, ls in lines.items():
        hosts = Counter(d.get("host", KAGGLE_HOST) for d in ls)
        if len(hosts) != 1:
            raise ValueError(f"{NAMES[v]}: rows from more than one host {dict(hosts)}")
        (host, n), = hosts.items()
        if host == KAGGLE_HOST:
            body.append(f"| {NAMES[v]} | {host} | {n} | - | - |")
            continue
        if v not in agreement:
            raise ValueError(f"{NAMES[v]} ran on {host} but run.json has no cross-host agreement for it")
        a = agreement[v]
        rate = 100 * a["flips"] / a["n"]
        gate = (f"gate ≤ {a['gate_pct']}%" if a.get("ok", True)
                else f"gate ≤ {a['gate_pct']}% failed, accepted" if a.get("accepted")
                else f"gate ≤ {a['gate_pct']}% FAILED")
        body.append(f"| {NAMES[v]} | {host} | {n} | {a['flips']}/{a['n']} = {rate:.2f}% | "
                    f"{'≤' if rate <= NOISE_FLOOR_PTS else '>'} {NOISE_FLOOR_PTS} ({gate}) |")
    return ["| Model | Host | Rows | Cross-host flips | vs 1.4-point noise floor |", "|---|---|---|---|---|", *body]


def notes(agreement: Mapping[str, Mapping[str, Any]], kaggle_models: Sequence[str]) -> list[str]:
    """For each model whose failed gate was accepted: the count against the allowance and the reading rule (the
    registered floor stays; a difference between the floor and the measured rate is flagged); then flips per Kaggle
    server, and which Kaggle-hosted models share the noisiest server."""
    out = []
    for v, a in agreement.items():
        if a.get("ok", True) or not a.get("accepted"):
            continue
        rate = 100 * a["flips"] / a["n"]
        allowed = int(a["gate_pct"] * 10 * a["n"] // 1000)
        out.append(f"- **{NAMES[v]} failed the cross-host gate: {a['flips']}/{a['n']} flips, {allowed} allowed.** Accepted "
                   "after a label-free inspection, with no labels joined (docs/decisions.md). Reading rule: "
                   f"{NAMES[v]} differences are judged by the registered {NOISE_FLOOR_PTS}-point floor; any "
                   f"{NAMES[v]} difference between {NOISE_FLOOR_PTS} and {rate:.2f} points is flagged \"within "
                   "measured cross-host noise\".")
        servers = a.get("by_server") or {}
        if servers:
            out.append(f"- {NAMES[v]} flips by Kaggle server: " + ", ".join(
                f"server {s} {x['flips']}/{x['n']}" for s, x in sorted(servers.items())) + ".")
            worst = max(servers, key=lambda s: servers[s]["flips"] / max(servers[s]["n"], 1))
            out.append(f"- {', '.join(NAMES[m] for m in kaggle_models)} rows produced on Kaggle server {worst} may carry "
                       "the same extra noise.")
    for v, a in agreement.items():
        if a.get("ok", True) and a.get("by_server"):
            out.append(f"- {NAMES[v]} flips by Kaggle server: " + ", ".join(
                f"server {s} {x['flips']}/{x['n']}" for s, x in sorted(a["by_server"].items())) + ".")
    return out + ([""] if out else [])


def section(merged: Path, date: str) -> list[str]:
    run = json.loads((merged / "run.json").read_text(encoding="utf-8"))
    lines = {v: [json.loads(x) for x in (merged / F.output_name(v)).read_text(encoding="utf-8").splitlines() if x]
             for v in F.VARIANTS}
    note = " **Stand-in dry run: not results.**" if run.get("standin") else ""
    return [f"{HEADING} ({date})", "",
            f"One host per model.{note} M3 and M2 were rerun in full on Modal T4s after two vLLM LoRA-kernel crashes "
            "on Kaggle; their numbers come from Modal. Cross-host flips: each model's Modal verdicts against its "
            "Kaggle verdicts on the rows Kaggle finished (strict parse; FAIL is a verdict); those Kaggle rows enter "
            f"no other number. Rows' code: repo `{run['repo_sha'][:8]}`; Modal runner "
            f"`{(run.get('sources') or {}).get('runner_sha', '-')}`.", "",
            *host_table(lines, run.get("agreement", {})), "",
            *notes(run.get("agreement", {}), [v for v in F.VARIANTS if lines[v] and "host" not in lines[v][0]])]


def insert(record: Path, block: Sequence[str]) -> None:
    """Puts the block before the end-to-end section; refuses a record that already has it."""
    text = record.read_text(encoding="utf-8")
    if HEADING in text:
        raise SystemExit(f"{record} already has '{HEADING}': edit it by hand")
    if text.count(BEFORE) != 1:
        raise SystemExit(f"{record}: expected one '{BEFORE}' heading")
    record.write_text(text.replace(BEFORE, "\n".join(block) + "\n" + BEFORE), encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> None:
    import time

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merged", required=True)
    ap.add_argument("--record", default="docs/eval_record.md")
    ap.add_argument("--print-only", action="store_true")
    args = ap.parse_args(argv)
    block = section(Path(args.merged), time.strftime("%Y-%m-%d"))
    print("\n".join(block))
    if not args.print_only:
        insert(Path(args.record), block)
        print(f"-> {args.record}")


if __name__ == "__main__":
    main()
