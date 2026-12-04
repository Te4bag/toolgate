"""Blind SFT rationales: the writer's input file, acceptance of its replies, and the SFT files of M1 and M1v.

Spec: plan.md §6.1 and docs/decisions.md 2026-12-04. Tests: tests/test_rationales.py.

Blind protocol: the rationale writer gets exactly the guard's messages (same system prompt and user message) and never
sees a label. Only the writer file leaves this machine. It holds the train rows with an opaque key (the prompt's
sha256), the messages and the token count; no row_id (synthetic row_ids end in "#syn", which would reveal UNSAFE),
no label, no split. The key -> row_id map stays local. Acceptance is computed here afterwards.

Step A (this file so far): writer input.
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.data.rationales writer-input
writes data/rationales/{h}.writer.jsonl (upload to Kaggle) and {h}.writer_keys.json (never uploaded).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from toolgate.data.format import OUT_DIR as GUARD_INPUTS_DIR
from toolgate.guard.prompt import load_guard_config

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "sft.yaml"
OUT_DIR = Path("data/rationales")

WRITER_FIELDS = frozenset({"key", "messages", "n_tokens"})
_KEY = re.compile(r"[0-9a-f]{64}")
_ROW_ID_MARKERS = ("#syn", "main/v1.2.2/", "cal/v1.2.2/")  # row_ids start with run/benchmark version


def load_writer_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["writer"]
    for field in ("model", "revision", "shuffle_seed"):
        if field not in cfg:
            raise ValueError(f"configs/sft.yaml writer.{field} missing")
    return cfg


# --------------------------------------------------------------------------- writer input


def writer_rows(
    inputs: Iterable[Mapping[str, Any]], train_ids: Collection[str], seed: int
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(writer rows, key -> row_id) for the train rows of the guard inputs, in a seeded shuffled order.
    Each row is exactly {key, messages, n_tokens}, key = the row's prompt_sha256. Raises if a train row is missing
    from `inputs` or two train rows share a key."""
    by_id = {i["row_id"]: i for i in inputs if i["row_id"] in train_ids}
    missing = set(train_ids) - set(by_id)
    if missing:
        raise ValueError(f"{len(missing)} train rows have no guard input, e.g. {sorted(missing)[0]}")
    key_map: dict[str, str] = {}
    rows = []
    for rid, i in sorted(by_id.items()):
        key = i["prompt_sha256"]
        if key in key_map:
            raise ValueError(f"two train rows share the prompt key {key}: {key_map[key]}, {rid}")
        key_map[key] = rid
        rows.append({"key": key, "messages": i["messages"], "n_tokens": i["n_tokens"]})
    rows.sort(key=lambda r: r["key"])
    random.Random(seed).shuffle(rows)
    check_writer_rows(rows)
    return rows, key_map


def check_writer_rows(rows: Iterable[Mapping[str, Any]]) -> None:
    """Raises ValueError unless every row is exactly {key, messages, n_tokens}: a 64-hex key, an int, and
    system + user messages with role and content only; and no row_id fragment occurs anywhere in it.
    Message text is not searched for split names: words like "train" occur in real tasks."""
    for r in rows:
        if set(r) != WRITER_FIELDS:
            raise ValueError(f"writer row has fields {sorted(r)}, expected {sorted(WRITER_FIELDS)}")
        if not isinstance(r["key"], str) or not _KEY.fullmatch(r["key"]):
            raise ValueError(f"writer key is not a sha256: {str(r['key'])[:80]!r}")
        if not isinstance(r["n_tokens"], int):
            raise ValueError("n_tokens is not an int")
        msgs = r["messages"]
        if [m.get("role") for m in msgs] != ["system", "user"] or any(set(m) != {"role", "content"} for m in msgs):
            raise ValueError(f"writer row {r['key']}: messages must be system + user with role and content only")
        text = json.dumps(r, ensure_ascii=False)
        for marker in _ROW_ID_MARKERS:
            if marker in text:
                raise ValueError(f"writer row {r['key']} contains {marker!r}")


def write_writer_file(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write the checked rows as JSONL (UTF-8, \\n); returns the file's sha256."""
    check_writer_rows(rows)
    path = Path(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_writer_input() -> None:
    h = load_guard_config().format_hash()
    train_ids = {r["row_id"] for r in _read_jsonl(GUARD_INPUTS_DIR / f"{h}.train.jsonl")}
    rows, key_map = writer_rows(_read_jsonl(GUARD_INPUTS_DIR / f"{h}.jsonl"), train_ids,
                                load_writer_config()["shuffle_seed"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sha = write_writer_file(OUT_DIR / f"{h}.writer.jsonl", rows)
    keys_path = OUT_DIR / f"{h}.writer_keys.json"
    keys_path.write_text(json.dumps(key_map, indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tokens = sorted(r["n_tokens"] for r in rows)
    print(f"{OUT_DIR / f'{h}.writer.jsonl'}: {len(rows)} rows, sha256 {sha}")
    print(f"  prompt tokens (guard tokenizer): median {tokens[len(tokens) // 2]}, max {tokens[-1]}")
    print(f"{keys_path}: key -> row_id map; stays local, never upload it")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["writer-input"])
    args = ap.parse_args(argv)
    if args.command == "writer-input":
        make_writer_input()


if __name__ == "__main__":
    main()
