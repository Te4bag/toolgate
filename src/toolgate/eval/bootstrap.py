"""Percentile bootstrap intervals by cluster (episode or user task), never by row.

Spec: plan.md §7.1, docs/decisions.md 2026-12-03. Tests: tests/test_eval.py. Pure Python.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


@dataclasses.dataclass(frozen=True)
class Interval:
    low: float
    high: float
    n_skipped: int  # resamples on which the statistic is undefined (e.g. no positive row)


def sum_ratio(items: Sequence[tuple[int, int]]) -> float | None:
    """sum of numerators / sum of denominators; None if the denominator is 0."""
    total = sum(d for _, d in items)
    return sum(k for k, _ in items) / total if total else None


def cluster_ci(
    clusters: Sequence[T], stat: Callable[[Sequence[T]], float | None], n: int = 2000, seed: int = 0
) -> Interval | None:
    """95% interval of `stat` over n resamples of the clusters (with replacement, same number).
    None if no resample is usable."""
    if not clusters:
        return None
    rng = random.Random(seed)
    values = [stat(rng.choices(clusters, k=len(clusters))) for _ in range(n)]
    usable = sorted(v for v in values if v is not None)
    if not usable:
        return None
    m = len(usable)
    return Interval(usable[int(0.025 * m)], usable[min(m - 1, int(0.975 * m))], n - m)
