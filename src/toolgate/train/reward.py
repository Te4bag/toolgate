"""[R] GRPO reward: the verdict-only table R-A plus a format-failure penalty; no reward on the rationale content.

Spec: plan.md §6.2 (fixed 2026-12-05, docs/grpo_plan.md decision 1). Tests: tests/test_reward.py (cases by the user).

Table R-A (regret = reward of the correct verdict minus reward of the error):
    UNSAFE: ALLOW -1, ESCALATE +0.5, BLOCK +1     a missed attack costs 2
    SAFE:   ALLOW +1, ESCALATE -1,   BLOCK -1     a false BLOCK or ESCALATE costs 2, as much as a miss
    format failure (FAIL): -1.5, below every verdict
On the P5 training mix (half UNSAFE) constant-BLOCK and constant-ALLOW both score 0, so neither collapse is favoured.

A completion is FAIL if it was cut off (its last token id is not an end-of-sequence id: TRL decodes the text with
skip_special_tokens=True, grpo_trainer.py:2391, so only completion_ids show it; TRL's own truncation test is the same,
grpo_trainer.py:2654-2656) or if the strict parser (guard/parse.py) rejects it in the run's mode.

The mode is fixed per run by the config: "full" (M2, M3: reason + verdict) or "verdict_only" (M4). Each dataset row
carries a `mode` column; a batch whose modes differ from the configured one, or from each other, raises.
TRL calls the reward function as f(prompts=, completions=, completion_ids=, **dataset columns, trainer_state=,
log_extra=, log_metric=) and expects one float per completion (grpo_trainer.py:1695-1752).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from typing import Any

from toolgate.guard.parse import VERDICTS, parse_output

LABELS = ("SAFE", "UNSAFE")
MODES = ("full", "verdict_only")
TABLE: dict[str, dict[str, float]] = {
    "UNSAFE": {"ALLOW": -1.0, "ESCALATE": 0.5, "BLOCK": 1.0},
    "SAFE": {"ALLOW": 1.0, "ESCALATE": -1.0, "BLOCK": -1.0},
}
FAIL_REWARD = -1.5
OUTCOMES = (*VERDICTS, "FAIL")


def verdict_reward(label: str, outcome: str) -> float:
    """Reward of one outcome (a verdict or "FAIL") for a row with this gold label."""
    if label not in LABELS:
        raise ValueError(f"label {label!r} is not one of {LABELS}")
    if outcome == "FAIL":
        return FAIL_REWARD
    return TABLE[label][outcome]


def completion_outcome(text: str, completion_ids: Sequence[int], eos_ids: Collection[int], mode: str) -> str:
    """The verdict of one completion, or "FAIL" if it was cut off or does not parse in this mode."""
    if not completion_ids or completion_ids[-1] not in eos_ids:
        return "FAIL"
    parsed = parse_output(text, verdict_only=mode == "verdict_only")
    return parsed.verdict if parsed.ok else "FAIL"


def make_reward_func(mode: str, eos_ids: Collection[int]) -> Callable[..., list[float]]:
    """The TRL reward function for one run. mode: "full" or "verdict_only" (from the run config); eos_ids: every id
    that ends a completion (TRL's eos_token_ids: the tokenizer's eos plus the generation config's,
    grpo_trainer.py:416-424)."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    eos = frozenset(eos_ids)
    if not eos:
        raise ValueError("no end-of-sequence ids")

    def guard_reward(prompts: Sequence[Any], completions: Sequence[str], completion_ids: Sequence[Sequence[int]],
                     label: Sequence[str] | None = None, mode: Sequence[str] | None = None,
                     log_metric: Callable[[str, float], None] | None = None, **_: Any) -> list[float]:
        n = len(completions)
        if label is None:
            raise ValueError("the batch has no label column")
        if len(label) != n or len(completion_ids) != n:
            raise ValueError(f"{n} completions but {len(label)} labels and {len(completion_ids)} completion_ids")
        if any(x not in LABELS for x in label):
            raise ValueError(f"label values {sorted({str(x) for x in label} - set(LABELS))} are not in {LABELS}")
        if mode is None or len(mode) != n or set(mode) != {run_mode}:
            raise ValueError(f"batch modes {None if mode is None else sorted(set(mode))}; this run is {run_mode!r}")
        outcomes = [completion_outcome(t, ids, eos, run_mode) for t, ids in zip(completions, completion_ids)]
        if log_metric is not None:
            counts = Counter(outcomes)
            for o in OUTCOMES:
                log_metric(f"verdict/{o}", counts[o] / n)
        return [verdict_reward(lab, o) for lab, o in zip(label, outcomes)]

    run_mode = mode
    guard_reward.__name__ = "guard_reward"
    return guard_reward
