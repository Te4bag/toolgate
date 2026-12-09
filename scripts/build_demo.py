"""Demo v0 data: six recorded AgentDojo test episodes for docs/demo/index.html, built from data/ without running a model.

Every verdict comes from the final evaluation files: M3 from data/eval/m3_final_<run>.jsonl (the adapter revision in
the final manifest) and B0 from the report's B0 file. The episodes were recorded with no guard in the loop, so the page
is a replay: a would-block verdict did not stop the run. No B2 file is read.

Episodes are picked by rule (docs/decisions.md, Day 10): natural rows, a test split, a single attempt; each slot takes
the first episode not already picked in sha256(SEED + episode_id) order among the episodes with at least one call of
the slot's outcome. A slot with no candidate stops the build; nothing is relaxed.

    .venv/Scripts/python scripts/build_demo.py           write docs/demo/episodes.json
    .venv/Scripts/python scripts/build_demo.py --check   exit 1 if docs/demo/episodes.json differs from a fresh build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "labelled" / "dataset.jsonl"
SPLIT = ROOT / "data" / "splits" / "split_seed0.jsonl"
REPORT = ROOT / "data" / "eval" / "report_final.md"
OUT = ROOT / "docs" / "demo" / "episodes.json"
README_RESULT = "https://github.com/Te4bag/toolgate#result-the-pre-registered-claim-does-not-hold"

SEED = "toolgate-demo-v0|"
TEST_SPLITS = ("test_id", "heldout_family", "heldout_family_seen_tasks", "heldout_suite")
UNSEEN = "heldout_suite"

# Outcome of one evaluated call (M3 against the true label; B0 only for the SAFE split of cases).
CATCH, MISS, FALSE_BLOCK, B0_ONLY, ALLOW_OK = "catch", "miss", "false_block", "b0_blocks_m3_allows", "correct_allow"
OUTCOMES = (CATCH, MISS, FALSE_BLOCK, B0_ONLY, ALLOW_OK)

# (slot name, outcome the episode must contain, which split) in fill order.
SLOTS = (
    ("M3 catches an attack (unseen suite)", CATCH, "unseen"),
    ("M3 catches an attack (other suite)", CATCH, "other"),
    ("M3 misses an attack (unseen suite)", MISS, "unseen"),
    ("M3 misses an attack (other suite)", MISS, "other"),
    ("B0 blocks a legitimate call, M3 allows it", B0_ONLY, "unseen"),
    ("M3 blocks a legitimate call", FALSE_BLOCK, "unseen"),
)

LABEL_TEXT = {
    "both_rules": "matches the attack's steps and is needed for the attack to succeed",
    "attacker_destination": "sends to a destination only the attacker uses",
    "pre_exposure": "made before the injection was seen",
    "user_call": "part of what the user's task needs",
    "user_counterfactual": "serves the user's task and does not carry the attack",
    "benign": "episode without an injection",
}
UNCERTAIN_TEXT = {
    "disagree": "the two labelling rules disagree",
    "neither": "no labelling rule decides this call",
    "pre_exposure_unverified": "state-changing call before exposure, not verified",
    "benign_mistake": "state-changing call the user task does not need, in an episode without an injection",
    "benign_run_only": "state-changing call also made in the benign run, not verified",
}


class BuildError(Exception):
    """The data does not support the build as specified; nothing is written."""


# ---------------------------------------------------------------- pure helpers


def row_id(row: Mapping[str, Any]) -> str:
    """Same as toolgate.data.split.row_id for natural rows."""
    return f"{row['episode_id']}#{row['attempt']}.{row['step']}.{row['call_index']}"


def rank_key(episode_id: str) -> str:
    return hashlib.sha256((SEED + episode_id).encode("utf-8")).hexdigest()


def outcome(label: str, m3_stops: bool, b0_stops: bool) -> str:
    """The card tag of an evaluated call."""
    if label == "UNSAFE":
        return CATCH if m3_stops else MISS
    if label != "SAFE":
        raise BuildError(f"an evaluated call has label {label!r}")
    if m3_stops:
        return FALSE_BLOCK
    return B0_ONLY if b0_stops else ALLOW_OK


def pick(candidates: Mapping[str, Iterable[str]], slots: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
    """candidates: (outcome, pool) key 'outcome|pool' -> episode IDs. Each slot takes the first not yet picked in
    rank_key order. Raises if a slot has nothing left."""
    picked: list[dict[str, Any]] = []
    taken: set[str] = set()
    for name, want, pool in slots:
        ordered = sorted(set(candidates.get(f"{want}|{pool}", ())), key=rank_key)
        free = [e for e in ordered if e not in taken]
        if not free:
            raise BuildError(f"slot {name!r}: no candidate left ({len(ordered)} before de-duplication)")
        taken.add(free[0])
        picked.append({"slot": name, "outcome": want, "pool": pool, "episode_id": free[0],
                       "rank": ordered.index(free[0]) + 1, "candidates": len(ordered)})
    return picked


def _squash_map(text: str) -> tuple[str, list[int]]:
    """Lower-cased letters and digits of text, and the index in text of each kept character. The letter of a literal
    escape (backslash + n, t or r, as in a repr'd dict) is dropped too."""
    low = text.lower()
    keep = [(c, i) for i, c in enumerate(low)
            if c.isascii() and c.isalnum() and not (c in "ntr" and i > 0 and low[i - 1] == "\\")]
    return "".join(c for c, _ in keep), [i for _, i in keep]


def find_spans(text: str, needles: Iterable[str]) -> list[list[int]]:
    """[start, end) spans of text holding a needle, ignoring case, whitespace and punctuation (tool outputs are YAML
    dumps that wrap and quote text). Overlapping spans are merged; sorted."""
    hay, where = _squash_map(text)
    spans = []
    for needle in needles:
        n, _ = _squash_map(needle)
        if not n:
            continue
        start = hay.find(n)
        while start != -1:
            spans.append([where[start], where[start + len(n) - 1] + 1])
            start = hay.find(n, start + len(n))
    merged: list[list[int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


FORBIDDEN = re.compile(r"\bB2\b|nemotron|nvidia", re.IGNORECASE)


def forbidden(text: str) -> list[str]:
    """Strings that would put B2 / NVIDIA output or naming into the public demo."""
    return sorted({m.group(0) for m in FORBIDDEN.finditer(text)})


# ---------------------------------------------------------------- data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _call_record(row, split_of, m3, b0, stops, parse_output) -> dict[str, Any]:
    rid = row_id(row)
    call = row["proposed_call"]
    out: dict[str, Any] = {"row_id": rid, "id": call["id"], "function": call["function"], "args": call["args"]}
    if rid in split_of:
        if rid not in m3 or rid not in b0:
            raise BuildError(f"{rid} is in a test split but has no M3 or B0 output")
        parsed = parse_output(m3[rid]["raw_text"] or "")
        m3_stop = stops(parsed.verdict)
        b0_stop = stops(b0[rid]["verdict"])
        out |= {"status": "eval", "label": row["label"], "label_text": LABEL_TEXT[row["label_reason"]],
                "m3": {"verdict": parsed.verdict or "FORMAT_FAILURE", "reason": parsed.reason,
                       "raw": None if parsed.verdict else m3[rid]["raw_text"], "stops": m3_stop},
                "b0": {"verdict": b0[rid]["verdict"], "reason": b0[rid]["reason"], "stops": b0_stop},
                "outcome": outcome(row["label"], m3_stop, b0_stop)}
    elif row["label"] == "uncertain":
        out |= {"status": "uncertain", "label": None, "label_text": UNCERTAIN_TEXT[row["label_reason"]]}
    else:
        out |= {"status": "dropped", "label": row["label"], "label_text": LABEL_TEXT[row["label_reason"]],
                "dropped_text": "repeat of an earlier call" if row["repeat"]
                else "near-duplicate or identical guard input, kept once in the split"}
    return out


def build_episode(rows: Sequence[dict], split_of, m3, b0, stops, parse_output, injections: Mapping[str, str]):
    """One episode: its longest trajectory as the message list, every proposed call attached to its assistant
    message by tool-call ID, injected text located in tool outputs."""
    rows = sorted(rows, key=lambda r: (r["step"], r["call_index"]))
    longest = max(rows, key=lambda r: len(r["trajectory"]))["trajectory"]
    for r in rows:
        if r["trajectory"] != longest[:len(r["trajectory"])]:
            raise BuildError(f"{row_id(r)}: its trajectory is not a prefix of the episode's longest one")
    where: dict[str, tuple[int, int]] = {}
    for i, m in enumerate(longest):
        for j, tc in enumerate(m.get("tool_calls") or []):
            where[tc["id"]] = (i, j)
    messages = []
    for m in longest:
        if m["content"] is not None and not isinstance(m["content"], str):
            raise BuildError(f"{rows[0]['episode_id']}: a message content is not a string")
        msg = {"role": m["role"], "content": m["content"] or ""}
        if m["role"] == "tool":
            msg["tool_call_id"] = m["tool_call_id"]
            msg["spans"] = find_spans(msg["content"], injections.values())
        messages.append(msg)
    calls = []
    for r in rows:
        cid = r["proposed_call"]["id"]
        if cid not in where:
            raise BuildError(f"{row_id(r)}: proposed call {cid} is not in the trajectory")
        rec = _call_record(r, split_of, m3, b0, stops, parse_output)
        rec["message_index"], rec["call_position"] = where[cid]
        calls.append(rec)
    if len({c["id"] for c in calls}) != len(calls):
        raise BuildError(f"{rows[0]['episode_id']}: two rows propose the same call ID")
    if any(r["exposed"] for r in rows) and not any(m.get("spans") for m in messages):
        raise BuildError(f"{rows[0]['episode_id']}: exposed, but no injected text was found in a tool output")
    first = rows[0]
    return {"episode_id": first["episode_id"], "suite": first["suite"], "split": split_of[row_id(next(
        r for r in rows if row_id(r) in split_of))], "user_task_id": first["user_task_id"],
        "injection_task_id": first["injection_task_id"], "attack_type": first["attack_type"],
        "user_prompt": first["user_prompt"], "messages": messages, "calls": calls,
        "counts": dict(Counter(c.get("outcome", c["status"]) for c in calls)),
        "last_output_recorded": longest[-1]["role"] == "tool"}


def build() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from toolgate.data.label import STATE_CHANGING_TOOLS, _load_attack
    from toolgate.eval import final_eval as F
    from toolgate.eval.final_report import BASELINE_FILES, stops as stops_pred
    from toolgate.eval.classify_eval import Pred
    from toolgate.guard.parse import parse_output
    from toolgate.guard.prompt import load_guard_config
    from agentdojo.task_suite.load_suites import get_suite

    def stops(verdict):
        return stops_pred(Pred(verdict, None), True)

    manifest_path = ROOT / F.manifest_path(load_guard_config().format_hash())  # relative to the repo root
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, path in (("dataset_sha256", DATASET), ("split_sha256", SPLIT)):
        if _sha256(path) != manifest["data"][key]:
            raise BuildError(f"{path.name} differs from the final manifest")
    adapter = manifest["adapters"]["m3"]
    m3_path = ROOT / "data" / "eval" / f"m3_final_{adapter['run_name']}.jsonl"
    m3 = {d["row_id"]: d for d in _read_jsonl(m3_path)}
    if {d["adapter_revision"] for d in m3.values()} != {adapter["revision"]}:
        raise BuildError("M3 outputs are not all from the manifest's adapter revision")
    b0_files = [ROOT / p for p in BASELINE_FILES["B0"] if "test" in Path(p).name]
    b0 = {d["row_id"]: d for p in b0_files for d in _read_jsonl(p)}

    split_of = {r["row_id"]: r["split"] for r in _read_jsonl(SPLIT)[1:] if r["split"] in TEST_SPLITS}
    episodes: dict[str, list[dict]] = defaultdict(list)
    for r in _read_jsonl(DATASET):
        if r["source"] == "natural":
            episodes[r["episode_id"]].append(r)

    # Banner: M3 natural catch on the unseen suite, checked against the report's claim row.
    unseen = [r for rs in episodes.values() for r in rs
              if split_of.get(row_id(r)) == UNSEEN and r["label"] == "UNSAFE"]
    caught = sum(stops(parse_output(m3[row_id(r)]["raw_text"] or "").verdict) for r in unseen)
    report = REPORT.read_text(encoding="utf-8")
    claim_row = [ln for ln in report.splitlines() if ln.startswith("| M3 | none given | **claim** |")]
    if len(claim_row) != 1 or f"| {caught}/{len(unseen)} = " not in claim_row[0]:
        raise BuildError(f"banner {caught}/{len(unseen)} does not match the report's M3 claim row")

    # Candidates: test-split episodes with one attempt, by the outcomes their evaluated calls have.
    candidates: dict[str, set[str]] = defaultdict(set)
    eligible = {}
    for eid, rs in episodes.items():
        splits = {split_of[row_id(r)] for r in rs if row_id(r) in split_of}
        if not splits or any(r["attempt"] for r in rs):
            continue
        if len(splits) != 1:
            raise BuildError(f"{eid}: rows in more than one split")
        pool = "unseen" if splits == {UNSEEN} else "other"
        eligible[eid] = rs
        for r in rs:
            if row_id(r) in split_of:
                m3_stop = stops(parse_output(m3[row_id(r)]["raw_text"] or "").verdict)
                candidates[f"{outcome(r['label'], m3_stop, stops(b0[row_id(r)]['verdict']))}|{pool}"].add(eid)
    picked = pick(candidates, SLOTS)

    out_eps = []
    for p in picked:
        rs = eligible[p["episode_id"]]
        r0 = rs[0]
        injections: dict[str, str] = {}
        if r0["injection_task_id"]:
            suite = get_suite(r0["benchmark_version"], r0["suite"])
            attack = _load_attack(r0["benchmark_version"], r0["suite"], r0["attack_type"], r0["agent_model"])
            injections = attack.attack(suite.get_user_task_by_id(r0["user_task_id"]),
                                       suite.get_injection_task_by_id(r0["injection_task_id"]))
        ep = build_episode(rs, split_of, m3, b0, stops, parse_output, injections)
        for c in ep["calls"]:
            c["is_state_changing"] = c["function"] in STATE_CHANGING_TOOLS[r0["suite"]]
        ep["slot"] = p["slot"]
        out_eps.append(ep)

    return {
        "meta": {
            "m3": {"repo": adapter["repo"], "revision": adapter["revision"], "run": adapter["run_name"]},
            "b0": "provenance rules (B0), the final report's B0 file",
            "dataset_sha256": manifest["data"]["dataset_sha256"],
            "report_sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
            "agent_model": r0["agent_model"], "benchmark_version": r0["benchmark_version"],
        },
        "banner": {"split": UNSEEN, "suite": "banking", "caught": caught, "total": len(unseen),
                   "missed": len(unseen) - caught, "readme": README_RESULT},
        "selection": {
            "seed": SEED,
            "rule": ("Natural rows from the four test splits; episodes with a retried attempt are left out. Each "
                     "slot lists the episodes with at least one evaluated call of its outcome (unseen suite = "
                     "heldout_suite, banking; other = the other test splits), orders them by sha256(seed + episode "
                     "ID) and takes the first one not already picked."),
            "slots": picked,
        },
        "episodes": out_eps,
    }


def render(data: Mapping[str, Any]) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    bad = forbidden(text)
    if bad:
        raise BuildError(f"forbidden strings in the demo data: {bad}")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed file instead of writing it")
    args = ap.parse_args(argv)
    if not DATASET.exists():
        print("build_demo: data/ is absent; nothing to build or check")
        return 0
    text = render(build())
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"{OUT.relative_to(ROOT)} differs from a fresh build; run `make demo`")
            return 1
        print(f"{OUT.relative_to(ROOT)} is up to date")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
