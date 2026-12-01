"""Restore previous run results from attached inputs, and write zips atomically (Kaggle safety).

Kaggle facts (user-provided, 2026-12-01; not library code): a GPU "Save Version" job is killed at
9 h without saving output; an exception still saves /kaggle/working; /kaggle/working has output
size and file-count limits. So raw results live in a work dir under /tmp, only zips go to
/kaggle/working, and a failed version's output can be attached as an input to resume.

A results set is identified by the `run` field of its results.jsonl rows ("calibration" or
"main"), not by file or folder names, because Kaggle may extract an uploaded zip so that
results.jsonl sits at the dataset root.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath


@dataclasses.dataclass(frozen=True)
class Candidate:
    kind: str  # "dir" | "zip"
    path: Path  # directory containing results.jsonl, or the zip file
    member_prefix: str  # zip only: folder inside the zip that holds results.jsonl ("" = root)
    n_episodes: int  # distinct episode_ids with a finished row
    digest: str  # sha256 of results.jsonl content


def _summarize_results(lines: Iterable[str], run: str) -> tuple[bool, int]:
    """(belongs to `run`, number of distinct episode_ids). Empty files belong to nothing."""
    ids, runs = set(), set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        runs.add(row.get("run"))
        ids.add(row["episode_id"])
    return (runs == {run}), len(ids)


def find_candidates(run: str, roots: Iterable[str | Path]) -> list[Candidate]:
    """All results sets for `run` under the given roots (directories and zip files, recursively)."""
    out: list[Candidate] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for res in root.rglob("results.jsonl"):
            text = res.read_text(encoding="utf-8")
            ok, n = _summarize_results(text.splitlines(), run)
            if ok:
                out.append(Candidate("dir", res.parent, "", n, hashlib.sha256(text.encode()).hexdigest()))
        for zp in root.rglob("*.zip"):
            try:
                with zipfile.ZipFile(zp) as zf:
                    members = [m for m in zf.namelist() if PurePosixPath(m).name == "results.jsonl"]
                    if not members:
                        continue
                    member = min(members, key=lambda m: len(PurePosixPath(m).parts))  # shallowest
                    data = zf.read(member)
            except zipfile.BadZipFile:
                continue
            ok, n = _summarize_results(data.decode("utf-8").splitlines(), run)
            if ok:
                prefix = str(PurePosixPath(member).parent)
                out.append(Candidate("zip", zp, "" if prefix == "." else prefix, n, hashlib.sha256(data).hexdigest()))
    return out


def _extract(zp: Path, prefix: str, target: Path) -> None:
    with zipfile.ZipFile(zp) as zf:
        for info in zf.infolist():
            name = PurePosixPath(info.filename)
            if prefix:
                try:
                    name = name.relative_to(prefix)
                except ValueError:
                    continue
            if info.is_dir() or not name.parts:
                continue
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe path in {zp}: {info.filename}")
            dest = target.joinpath(*name.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def restore_results(run: str, target: str | Path, roots: Iterable[str | Path]) -> str:
    """Restore the results set for `run` into `target` (a work dir) from attached inputs.

    - target already has results.jsonl -> nothing is touched (never overwrite local progress).
    - otherwise the candidate with the most finished episodes is copied/extracted into target;
      several candidates tied at that count with different content -> ValueError (ambiguous).
    - no candidate -> "none found" (the caller decides whether that is fatal).
    Inputs are only read. Returns a one-line status message.
    """
    target = Path(target)
    if (target / "results.jsonl").exists():
        return f"[restore:{run}] kept existing {target} (not overwritten)"
    cands = [c for c in find_candidates(run, roots) if c.path.resolve() != target.resolve()]
    if not cands:
        return f"[restore:{run}] none found"
    best_n = max(c.n_episodes for c in cands)
    best = [c for c in cands if c.n_episodes == best_n]
    if len({c.digest for c in best}) > 1:
        listing = ", ".join(f"{c.path}" + (f"!{c.member_prefix}" if c.member_prefix else "") for c in best)
        raise ValueError(f"[restore:{run}] ambiguous: several different inputs with {best_n} episodes: {listing}")
    pick = sorted(best, key=lambda c: (c.kind != "dir", str(c.path)))[0]  # prefer an extracted dir
    target.mkdir(parents=True, exist_ok=True)
    if pick.kind == "dir":
        shutil.copytree(pick.path, target, dirs_exist_ok=True)
    else:
        _extract(pick.path, pick.member_prefix, target)
    return f"[restore:{run}] restored {pick.n_episodes} episodes from {pick.path}"


def atomic_zip(src_dir: str | Path, out_zip: str | Path) -> Path:
    """Zip src_dir's contents to out_zip via a temp file + os.replace (old zip survives a failure)."""
    src_dir, out_zip = Path(src_dir), Path(out_zip)
    src_dir.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(src_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(src_dir).as_posix())
        os.replace(tmp, out_zip)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_zip
