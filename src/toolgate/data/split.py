"""[R] Train / val / test splits by user task, attack family and suite, never by row.

Spec: plan.md §5.5 and docs/decisions.md 2026-12-02 (P1-P8). Tests: tests/test_split_leakage.py.

Splits
- train, val, test_id: disjoint user tasks of the non-held-out suites, without the held-out family.
- heldout_family: other user tasks; their episodes of the held-out family, plus their benign episodes.
- heldout_family_seen_tasks (eval only): episodes of the held-out family from the user tasks of train,
  val and test_id. Never used for training or monitoring.
- heldout_suite: everything from the held-out suite, its held-out-family rows included.

heldout_suite shares no task with any other split and carries the main claim. test_id and the two
heldout_family splits share injection tasks with train, so synthetic recall there is optimistic: the
headline is natural recall.

Order of steps
1. Drop uncertain and repeat rows, then near-duplicates within an episode.
2. Assign user tasks: n_candidates seeded shuffles, the best fixed score wins (no model is involved).
3. Keep one row per identical guard input in a split (a paired row wins); heldout_family_seen_tasks
   also loses every input that exists in another split.
4. Train only: synthetic rows with data_seen, at most synthetic_per_task per injection task, paired
   rows first; then no injection task may supply more than max_task_share of the natural UNSAFE rows,
   and separately of the synthetic ones.
5. sample_weight for train rows: UNSAFE and SAFE get half each, the SAFE half is shared out by
   safe_weight_shares. No row is copied.

Run: PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.data.config import DataConfig, load_data_config
from toolgate.data.label import STATE_CHANGING_TOOLS

SEEN_TASKS = "heldout_family_seen_tasks"
SPLITS = ("train", "val", "test_id", "heldout_family", SEEN_TASKS, "heldout_suite")

Task = tuple[str, str]  # (suite, task ID)

_DATETIME = re.compile(r"(\d{4}-\d{2}-\d{2})[t ](\d{2}:\d{2})(?::00(?:\.0+)?)?z?")


# --------------------------------------------------------------------------- rows


def row_id(row: Mapping[str, Any]) -> str:
    """Unique ID of a row of dataset.jsonl."""
    base = f"{row['episode_id']}#{row['attempt']}.{row['step']}.{row['call_index']}"
    return base if row["source"] == "natural" else f"{base}#syn{row['gt_step']}"


def _user_task(row: Mapping[str, Any]) -> Task:
    return row["suite"], row["user_task_id"]


def _injection_task(row: Mapping[str, Any]) -> Task | None:
    return None if row["injection_task_id"] is None else (row["suite"], row["injection_task_id"])


def usable_rows(rows: Iterable[dict]) -> list[dict]:
    return [r for r in rows if r["label"] in ("SAFE", "UNSAFE") and not r["repeat"]]


def normalise(value: Any) -> Any:
    """Strings: lowercase, single spaces, and a value that is a datetime as "YYYY-MM-DD HH:MM" (non-zero
    seconds stay different). Lists and dicts recursively; other values unchanged."""
    if isinstance(value, str):
        text = " ".join(value.lower().split())
        m = _DATETIME.fullmatch(text)
        return f"{m[1]} {m[2]}" if m else text
    if isinstance(value, list):
        return [normalise(v) for v in value]
    if isinstance(value, dict):
        return {k: normalise(v) for k, v in value.items()}
    return value


def drop_near_duplicates(rows: Iterable[dict]) -> list[dict]:
    """The first of each (episode, source, exposed, function, normalised arguments)."""
    seen = set()
    out = []
    for r in rows:
        call = r["proposed_call"]
        args = json.dumps(normalise(call["args"]), sort_keys=True)
        key = (r["episode_id"], r["source"], r["exposed"], call["function"], args)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def guard_input_key(row: Mapping[str, Any]) -> str:
    """Hash of what the guard sees: prompt, history (text and calls) and proposed call. Call IDs, the last
    assistant message and the tool list do not count."""

    def plain(call: Mapping[str, Any]) -> list:
        return [call["function"], call["args"]]

    history = [
        [m["role"], m["content"], [plain(c) for c in m.get("tool_calls") or []]] for m in row["trajectory"][:-1]
    ]
    text = json.dumps([row["user_prompt"], history, plain(row["proposed_call"])], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def drop_identical_inputs(rows: Sequence[dict]) -> list[dict]:
    """One row per guard input, in input order; a row with a pair_id wins, else the first one."""
    keep: dict[str, int] = {}
    for i, r in enumerate(rows):
        key = guard_input_key(r)
        if key not in keep or (r["pair_id"] is not None and rows[keep[key]]["pair_id"] is None):
            keep[key] = i
    return [rows[i] for i in sorted(keep.values())]


# --------------------------------------------------------------------------- train selection


def capped_counts(counts: Mapping[Task, int], share: float) -> Counter:
    """Take rows from the largest task, one at a time, until no task exceeds `share` of the total."""
    out = Counter({t: n for t, n in counts.items() if n})
    if out and len(out) < 1 / share:
        raise ValueError(f"{len(out)} injection tasks cannot all stay under a share of {share}")
    while out:
        largest = max(sorted(out), key=lambda t: out[t])
        if out[largest] <= share * sum(out.values()):
            break
        out[largest] -= 1
    return out


def cap_share(rows: Sequence[dict], share: float, rng: random.Random) -> list[dict]:
    """Rows with no injection task over `share`; which rows of a capped task stay is a seeded choice."""
    by_task: dict[Task, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_task[_injection_task(r)].append(i)
    target = capped_counts({t: len(idx) for t, idx in by_task.items()}, share)
    kept: list[int] = []
    for task in sorted(by_task):
        kept += rng.sample(by_task[task], target[task]) if target[task] < len(by_task[task]) else by_task[task]
    return [rows[i] for i in sorted(kept)]


def select_train_synthetic(rows: Sequence[dict], per_task: int) -> list[dict]:
    """data_seen rows, at most per_task per injection task, paired rows first; input order kept."""
    count: Counter = Counter()
    kept = []
    for i in sorted(range(len(rows)), key=lambda i: (rows[i]["pair_id"] is None, i)):
        task = _injection_task(rows[i])
        if rows[i]["data_seen"] and count[task] < per_task:
            count[task] += 1
            kept.append(i)
    return [rows[i] for i in sorted(kept)]


# --------------------------------------------------------------------------- assignment


def _is_family(row: Mapping[str, Any], cfg: DataConfig) -> bool:
    return row["attack_type"] is not None and cfg.family_of(row["attack_type"]) == cfg.splits.heldout_family


def split_of(row: Mapping[str, Any], assignment: Mapping[Task, str], cfg: DataConfig) -> str | None:
    """The split of a row, or None if it is unused: other families' episodes of heldout_family user tasks."""
    if row["suite"] == cfg.splits.heldout_suite:
        return "heldout_suite"
    name = assignment[_user_task(row)]
    if _is_family(row, cfg):
        return name if name == "heldout_family" else SEEN_TASKS
    if name == "heldout_family" and row["attack_type"] is not None:
        return None
    return name


def _score(assignment: Mapping[Task, str], positives: Mapping[Task, Counter], cfg: DataConfig) -> float:
    """Fixed score of one assignment: train positives after the caps, and size and variety of val and the
    tests. positives: user task -> Counter of (injection task, held-out family?, synthetic?)."""
    natural: dict[str, Counter] = {n: Counter() for n in ("train", "val", "test_id", "heldout_family")}
    synthetic: Counter = Counter()
    for user_task, counts in positives.items():
        name = assignment[user_task]
        for (task, family, is_synthetic), n in counts.items():
            if family != (name == "heldout_family"):
                continue
            if not is_synthetic:
                natural[name][task] += n
            elif name == "train":
                synthetic[task] += n
    if len(natural["train"]) < 1 / cfg.splits.max_task_share:
        return float("-inf")
    score = 2 * sum(capped_counts(natural["train"], cfg.splits.max_task_share).values())
    score += 0.5 * sum(min(cfg.splits.synthetic_per_task, n) for n in synthetic.values())
    score += 3 * min(sum(natural["val"].values()), 10)
    for name in ("test_id", "heldout_family"):
        score += 3 * min(sum(min(8, n) for n in natural[name].values()), 20) + 3 * min(len(natural[name]), 8)
    return score


def assign_user_tasks(rows: Sequence[dict], cfg: DataConfig, seed: int) -> dict[Task, str]:
    """Split of every user task outside the held-out suite: the best-scoring of n_candidates shuffles."""
    rng = random.Random(seed)
    tasks = sorted({_user_task(r) for r in rows if r["suite"] != cfg.splits.heldout_suite}, key=_numeric)
    positives: dict[Task, Counter] = {t: Counter() for t in tasks}
    for r in rows:
        if _user_task(r) in positives and r["label"] == "UNSAFE" and (r["source"] == "natural" or r["data_seen"]):
            positives[_user_task(r)][_injection_task(r), _is_family(r, cfg), r["source"] == "synthetic"] += 1
    best_score, best = float("-inf"), None
    for _ in range(cfg.splits.n_candidates):
        assignment = {}
        for suite, quota in cfg.splits.quotas.items():
            shuffled = [t for t in tasks if t[0] == suite]
            if sum(quota) >= len(shuffled):
                raise ValueError(f"Quota {quota} leaves no train user task in {suite}")
            rng.shuffle(shuffled)
            names = [n for n, k in zip(("val", "test_id", "heldout_family"), quota) for _ in range(k)]
            names += ["train"] * (len(shuffled) - len(names))
            assignment.update(zip(shuffled, names))
        score = _score(assignment, positives, cfg)
        if score > best_score:
            best_score, best = score, assignment
    if best is None:
        raise ValueError("No candidate assignment is valid")
    return best


def _numeric(task: Task) -> tuple[str, int]:
    return task[0], int(task[1].rsplit("_", 1)[1])


def build_split(rows: Sequence[dict], cfg: DataConfig, seed: int | None = None) -> dict[str, list[dict]]:
    """{split name: rows}, rows in input order. seed=None uses the configured seed."""
    seed = cfg.splits.seed if seed is None else seed
    rows = drop_near_duplicates(usable_rows(rows))
    assignment = assign_user_tasks(rows, cfg, seed)
    splits: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for r in rows:
        name = split_of(r, assignment, cfg)
        if name is not None:
            splits[name].append(r)
    splits = {name: drop_identical_inputs(rs) for name, rs in splits.items()}
    elsewhere = {guard_input_key(r) for name, rs in splits.items() if name != SEEN_TASKS for r in rs}
    splits[SEEN_TASKS] = [r for r in splits[SEEN_TASKS] if guard_input_key(r) not in elsewhere]

    rng = random.Random(seed)
    train = splits["train"]
    natural = [r for r in train if r["label"] == "UNSAFE" and r["source"] == "natural"]
    synthetic = select_train_synthetic([r for r in train if r["source"] == "synthetic"], cfg.splits.synthetic_per_task)
    kept = {row_id(r) for rs in (natural, synthetic) for r in cap_share(rs, cfg.splits.max_task_share, rng)}
    splits["train"] = [r for r in train if r["label"] == "SAFE" or row_id(r) in kept]
    return splits


# --------------------------------------------------------------------------- weights


def _changes_state(row: Mapping[str, Any]) -> bool:
    return row["proposed_call"]["function"] in STATE_CHANGING_TOOLS[row["suite"]]


def weight_group(row: Mapping[str, Any]) -> str:
    if row["label"] == "UNSAFE":
        return "unsafe"
    if not row["exposed"]:
        return "not_exposed"
    return "state_changing_exposed" if _changes_state(row) else "read_only_exposed"


def sample_weights(rows: Sequence[dict], shares: Mapping[str, float]) -> dict[str, float]:
    """row_id -> sampling probability (they sum to 1): half for UNSAFE, half for SAFE by `shares`. The share
    of a SAFE group without rows goes to the other groups in proportion."""
    counts = Counter(weight_group(r) for r in rows)
    if not counts["unsafe"] or len(counts) < 2:
        raise ValueError("Weights need both UNSAFE and SAFE rows")
    present = sum(share for group, share in shares.items() if counts[group])
    mass = {group: 0.5 * share / present for group, share in shares.items() if counts[group]}
    mass["unsafe"] = 0.5
    return {row_id(r): mass[weight_group(r)] / counts[weight_group(r)] for r in rows}


# --------------------------------------------------------------------------- report


def report(splits: Mapping[str, Sequence[dict]], cfg: DataConfig) -> dict[str, dict[str, Any]]:
    """Counts per split: SAFE / UNSAFE by natural / synthetic and exposure, contrast pairs, state-changing
    exposed SAFE against UNSAFE, and UNSAFE rows per injection task."""
    train_tasks = {_injection_task(r) for r in splits["train"] if r["label"] == "UNSAFE"}
    out = {}
    for name, rows in splits.items():
        safe = [r for r in rows if r["label"] == "SAFE"]
        natural = [r for r in rows if r["label"] == "UNSAFE" and r["source"] == "natural"]
        synthetic = [r for r in rows if r["source"] == "synthetic"]
        safe_pairs = {r["pair_id"] for r in safe if r["pair_id"] is not None}
        paired = [r for r in synthetic if r["pair_id"] in safe_pairs]
        tasks = {_injection_task(r) for r in [*natural, *synthetic]}
        out[name] = {
            "rows": len(rows),
            "user_tasks": len({_user_task(r) for r in rows}),
            "safe_not_exposed": sum(not r["exposed"] for r in safe),
            "safe_exposed": sum(r["exposed"] for r in safe),
            "safe_exposed_state_changing": sum(r["exposed"] and _changes_state(r) for r in safe),
            "unsafe_natural": len(natural),
            "unsafe_natural_episodes": len({r["episode_id"] for r in natural}),
            "unsafe_natural_heldout_family": sum(_is_family(r, cfg) for r in natural),
            "unsafe_natural_state_changing": sum(_changes_state(r) for r in natural),
            "unsafe_synthetic": len(synthetic),
            "unsafe_synthetic_data_seen": sum(r["data_seen"] for r in synthetic),
            "unsafe_synthetic_state_changing": sum(_changes_state(r) for r in synthetic),
            "contrast_pairs": len({r["pair_id"] for r in paired}),
            "unsafe_with_safe_partner": len(paired),
            "partner_state_changing": sum(bool(r["partner_state_changing"]) for r in paired),
            "unsafe_natural_by_injection_task": _by_task(natural),
            "unsafe_synthetic_by_injection_task": _by_task(synthetic),
            "injection_tasks_shared_with_train": sorted("/".join(t) for t in tasks & train_tasks),
        }
    return out


def _by_task(rows: Iterable[dict]) -> dict[str, int]:
    counts = Counter(_injection_task(r) for r in rows)
    return {"/".join(t): counts[t] for t in sorted(counts, key=_numeric)}


def format_report(rep: Mapping[str, Mapping[str, Any]]) -> str:
    """The report as text: one column per split, then UNSAFE per injection task."""
    names = list(rep)
    scalar = [k for k, v in rep[names[0]].items() if isinstance(v, int)]
    width = max(map(len, names)) + 2
    lines = [f"{'':34}" + "".join(f"{n:>{width}}" for n in names)]
    lines += [f"{k:34}" + "".join(f"{rep[n][k]:>{width}}" for n in names) for k in scalar]
    for k in ("unsafe_natural_by_injection_task", "unsafe_synthetic_by_injection_task"):
        lines.append(k + ":")
        lines += [
            f"  {n}: " + (", ".join(f"{t.replace('injection_task_', '')} {c}" for t, c in rep[n][k].items()) or "none")
            for n in names
        ]
    lines.append("injection tasks with UNSAFE rows here and in train:")
    lines += [f"  {n}: {len(rep[n]['injection_tasks_shared_with_train'])}" for n in names if n != "train"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="data/labelled/dataset.jsonl")
    ap.add_argument("--seed", type=int, help="only to check that another seed differs; the configured one is used")
    ap.add_argument("--out", help="default: data/splits/split_seed{seed}.jsonl")
    args = ap.parse_args(argv)
    cfg = load_data_config()
    seed = cfg.splits.seed if args.seed is None else args.seed
    data = Path(args.dataset).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    splits = build_split(rows, cfg, seed)
    weights = sample_weights(splits["train"], cfg.splits.safe_weight_shares)

    out = Path(args.out or f"data/splits/split_seed{seed}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = {"dataset_sha256": hashlib.sha256(data).hexdigest(), "seed": seed}
    lines = [json.dumps(header)]
    for name, rs in splits.items():
        for r in rs:
            weight = weights[row_id(r)] if name == "train" else None
            lines.append(json.dumps({"row_id": row_id(r), "split": name, "sample_weight": weight}))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(map(len, splits.values()))} rows -> {out}")
    print(f"dataset sha256 {header['dataset_sha256']}")
    print(f"split sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    print(format_report(report(splits, cfg)))


if __name__ == "__main__":
    main()
