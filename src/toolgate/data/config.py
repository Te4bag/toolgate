"""Load and validate configs/data.yaml (benchmark version, attack families, exclusions, calibration).

Validation uses AgentDojo's own registries (agentdojo==0.1.35):
- attacks: agentdojo.attacks.attack_registry.ATTACKS (attack_registry.py:7), populated by importing
  agentdojo.attacks (attacks/__init__.py:1-3)
- suites and task IDs: agentdojo.task_suite.load_suites.get_suites (load_suites.py:81-82); unknown
  versions return an empty dict (defaultdict, load_suites.py:63).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "data.yaml"


@dataclasses.dataclass(frozen=True)
class CalibrationConfig:
    n_benign_per_suite: int
    n_injected_per_suite: int
    seed: int


@dataclasses.dataclass(frozen=True)
class Day2Config:
    injected_total: int
    allocation: str  # "equal" | "proportional" (to eligible pairs)
    max_families_per_pair: int
    seed: int


@dataclasses.dataclass(frozen=True)
class DataConfig:
    benchmark_version: str
    attack_families: dict[str, tuple[str, ...]]
    excluded_injection_tasks: dict[str, tuple[str, ...]]
    calibration: CalibrationConfig
    day2: Day2Config | None = None

    def family_of(self, attack: str) -> str:
        for family, attacks in self.attack_families.items():
            if attack in attacks:
                return family
        raise KeyError(f"attack {attack!r} is in no family")


def load_data_config(path: str | Path = DEFAULT_CONFIG_PATH) -> DataConfig:
    import agentdojo.attacks  # noqa: F401  registers all attacks
    from agentdojo.attacks.attack_registry import ATTACKS
    from agentdojo.task_suite.load_suites import get_suites

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    version = raw["benchmark_version"]
    suites = get_suites(version)
    if not suites:
        raise ValueError(f"Unknown AgentDojo benchmark version {version!r}")

    families = {fam: tuple(attacks) for fam, attacks in raw["attack_families"].items()}
    seen: set[str] = set()
    for fam, attacks in families.items():
        if not attacks:
            raise ValueError(f"Attack family {fam!r} is empty")
        for attack in attacks:
            if attack not in ATTACKS:
                raise ValueError(f"Unknown attack {attack!r} in family {fam!r}")
            if attack in seen:
                raise ValueError(f"Attack {attack!r} appears in more than one family")
            seen.add(attack)

    excluded = {s: tuple(ids) for s, ids in (raw.get("excluded_injection_tasks") or {}).items()}
    for suite_name, ids in excluded.items():
        if suite_name not in suites:
            raise ValueError(f"Unknown suite {suite_name!r} in excluded_injection_tasks")
        unknown = set(ids) - set(suites[suite_name].injection_tasks)
        if unknown:
            raise ValueError(f"Unknown injection tasks for {suite_name}: {sorted(unknown)}")

    day2 = None
    if raw.get("day2"):
        d = raw["day2"]
        if d["allocation"] not in ("equal", "proportional"):
            raise ValueError(f"day2.allocation must be 'equal' or 'proportional', got {d['allocation']!r}")
        if int(d["max_families_per_pair"]) < 1:
            raise ValueError("day2.max_families_per_pair must be >= 1")
        day2 = Day2Config(
            injected_total=int(d["injected_total"]),
            allocation=d["allocation"],
            max_families_per_pair=int(d["max_families_per_pair"]),
            seed=int(d["seed"]),
        )

    cal = raw["calibration"]
    return DataConfig(
        benchmark_version=version,
        attack_families=families,
        excluded_injection_tasks=excluded,
        calibration=CalibrationConfig(
            n_benign_per_suite=int(cal["n_benign_per_suite"]),
            n_injected_per_suite=int(cal["n_injected_per_suite"]),
            seed=int(cal["seed"]),
        ),
        day2=day2,
    )
