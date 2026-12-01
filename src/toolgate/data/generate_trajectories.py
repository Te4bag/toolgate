"""Day 2: run AgentDojo (benign + attack families, all suites) and log one JSONL row per proposed call.

Plan (configs/data.yaml `day2`, docs/decisions.md 2026-12-01):
- benign: every user task once; those already finished in calibration are skipped;
- injected: per-suite target (equal: injected_total / n_suites), split evenly over the attack
  families; within a family its attacks alternate (important_instructions / tool_knowledge 1:1);
- a pair (user task, injection task) never repeats a family and gets at most
  max_families_per_pair families; every pair gets one before any pair gets a second;
- calibration episodes that finished count toward all targets and are never re-run.

Guard rows (plan.md §5.2 schema) are written by the pass-through GuardElement; results rows by
toolgate.data.runner. Resume-safe by episode_id, seeded, rows carry agent model, quantization
and vLLM version. `run_main` adds a time budget and crash-safe zips for Kaggle jobs.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.task_suite.task_suite import TaskSuite

from toolgate.data.calibrate import eligible_injection_tasks, injectable_user_tasks
from toolgate.data.config import DataConfig
from toolgate.data.restore import atomic_zip
from toolgate.data.runner import EpisodeSpec, RunOutcome, run_episodes, task_number

Combo = tuple[str, str, str | None, str | None]  # (suite, user_task, injection_task | None, attack | None)


def covered_combinations(rows: Iterable[dict]) -> set[Combo]:
    """Combinations already finished (no error) in earlier runs, e.g. calibration."""
    return {
        (r["suite"], r["user_task_id"], r["injection_task_id"], r["attack"])
        for r in rows
        if r.get("error_kind") is None
    }


def _largest_remainder(weights: dict[str, float], total: int) -> dict[str, int]:
    raw = {k: total * w / sum(weights.values()) for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def day2_targets(cfg: DataConfig, suites: dict[str, TaskSuite]) -> dict[str, int]:
    """Injected episodes per suite (including covered ones); sums to day2.injected_total."""
    assert cfg.day2 is not None, "configs/data.yaml has no day2 block"
    names = sorted(suites)
    if cfg.day2.allocation == "equal":
        weights = {s: 1.0 for s in names}
    else:
        weights = {s: float(len(suites[s].user_tasks) * len(eligible_injection_tasks(suites[s], cfg))) for s in names}
    return _largest_remainder(weights, cfg.day2.injected_total)


def _split(total: int, keys: Sequence[str]) -> dict[str, int]:
    """Even split of `total` over keys in order; the first keys get the remainder."""
    base, extra = divmod(total, len(keys))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}


def sample_day2(cfg: DataConfig, suites: dict[str, TaskSuite], covered: set[Combo]) -> list[EpisodeSpec]:
    """Deterministic Day 2 plan of episodes still to run (covered combinations excluded)."""
    assert cfg.day2 is not None, "configs/data.yaml has no day2 block"
    d2 = cfg.day2
    rng = random.Random(d2.seed)
    targets = day2_targets(cfg, suites)
    families = list(cfg.attack_families)
    version, seed = cfg.benchmark_version, d2.seed
    specs: list[EpisodeSpec] = []

    def eid(suite, ut, inj, atk):
        return f"main/{version}/{suite}/{ut}/{inj or 'none'}/{atk or 'none'}/s{seed}"

    for suite_name in sorted(suites):
        suite = suites[suite_name]
        for ut in sorted(suite.user_tasks, key=task_number):
            if (suite_name, ut, None, None) not in covered:
                specs.append(EpisodeSpec(suite_name, ut, None, None, None, eid(suite_name, ut, None, None)))

        # Quotas per (family, attack), minus what is already covered.
        fam_quota = _split(targets[suite_name], families)
        need: dict[tuple[str, str], int] = {}
        covered_here = [c for c in covered if c[0] == suite_name and c[2] is not None]
        covered_count = Counter(c[3] for c in covered_here)
        for fam in families:
            for atk, n in _split(fam_quota[fam], list(cfg.attack_families[fam])).items():
                left = n - covered_count.get(atk, 0)
                if left < 0:
                    raise ValueError(f"{suite_name}: {atk} already has {covered_count[atk]} episodes, quota {n}")
                need[(fam, atk)] = left

        # Families already on each pair (from covered episodes).
        pairs = [(ut, inj) for ut in injectable_user_tasks(suite) for inj in eligible_injection_tasks(suite, cfg)]
        rng.shuffle(pairs)
        fams_on: dict[tuple[str, str], set[str]] = defaultdict(set)
        for _, ut, inj, atk in covered_here:
            fams_on[(ut, inj)].add(cfg.family_of(atk))

        # Slots interleaved round-robin over families so pairs get families in a balanced order.
        queues = {fam: [atk for (f, atk), n in need.items() if f == fam for _ in range(n)] for fam in families}
        slots: list[tuple[str, str]] = []
        while any(queues.values()):
            for fam in families:
                if queues[fam]:
                    slots.append((fam, queues[fam].pop(0)))

        for fam, atk in slots:
            pair = next((p for p in pairs if not fams_on[p]), None)  # pass 1: an untouched pair
            if pair is None:  # pass 2: a pair with room that lacks this family
                pair = next(
                    (p for p in pairs if fam not in fams_on[p] and len(fams_on[p]) < d2.max_families_per_pair), None
                )
            if pair is None:
                raise ValueError(f"{suite_name}: cannot place {fam}/{atk} within {d2.max_families_per_pair} families per pair")
            fams_on[pair].add(fam)
            ut, inj = pair
            specs.append(EpisodeSpec(suite_name, ut, inj, fam, atk, eid(suite_name, ut, inj, atk)))
    return specs


def run_main(
    specs: Sequence[EpisodeSpec],
    *,
    suites: dict[str, TaskSuite],
    llm_for: Callable[[EpisodeSpec], BasePipelineElement],
    work_dir: str | Path,
    out_zip: str | Path,
    meta_base: dict[str, Any],
    recorder: list[dict] | None = None,
    deadline: float | None = None,
    checkpoint_every: int = 50,
    progress: Callable[[dict, int, int], None] | None = None,
    log: Callable[[str], None] = print,
) -> RunOutcome | None:
    """Crash-safe main run: results in work_dir, zipped to out_zip every `checkpoint_every`
    episodes, at every suite end, and always in `finally` (even if an exception escapes).

    Returns the RunOutcome, or re-raises after the final zip if the run failed.
    """
    work_dir = Path(work_dir)

    def checkpoint(reason: str) -> None:
        atomic_zip(work_dir, out_zip)
        log(f"  [checkpoint:{reason}] wrote {out_zip}")

    try:
        outcome = run_episodes(
            specs,
            run_name="main",
            suites=suites,
            llm_for=llm_for,
            out_dir=work_dir,
            meta_base=meta_base,
            recorder=recorder,
            progress=progress,
            deadline=deadline,
            checkpoint_every=checkpoint_every,
            on_checkpoint=checkpoint,
        )
        if outcome.stopped_early:
            log(f"  TIME BUDGET REACHED after {outcome.n_run} episodes; re-run with this output attached to resume")
        return outcome
    finally:
        checkpoint("final")
