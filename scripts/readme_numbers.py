"""README numbers and figure, generated from the evaluation reports; nothing in them is typed by hand.

Every result number in README.md is a `{{name}}` placeholder in docs/readme.template.md (or a `{{table:name}}`
table), filled from one named cell or line of data/eval/report_final.md (gitignored) or docs/eval_record.md, or
counted in the hand-check sheets in docs/. The figure docs/figures/heldout_suite.svg is drawn from the same values.
A lookup that finds no match, or more than one, stops the run; nothing falls back to a default.

    .venv/Scripts/python scripts/readme_numbers.py           write README.md and the figure
    .venv/Scripts/python scripts/readme_numbers.py --check   exit 1 if either differs from a fresh render, or if the
                                                             template holds a result-like number outside a placeholder

The check needs data/eval/report_final.md. Where data/ is absent (a fresh clone) --check prints that the numbers are
not verified and exits 0; where data/ exists it is strict. README.md carries the report's sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = DATA / "eval" / "report_final.md"
RECORD = ROOT / "docs" / "eval_record.md"
TEMPLATE = ROOT / "docs" / "readme.template.md"
README = ROOT / "README.md"
FIGURE = ROOT / "docs" / "figures" / "heldout_suite.svg"
SHEETS = {"r1": ROOT / "docs" / "handcheck_labels.md", "r2": ROOT / "docs" / "handcheck_round2.md"}


class LookupFailed(Exception):
    """A named cell or line was not found exactly once, or a number did not parse."""


# ---------------------------------------------------------------- markdown lookups

HEADING = re.compile(r"^(#{1,6}) (.*)$")
CELL_SEP = re.compile(r"(?<!\S)\|(?!\S)")  # a pipe with whitespace on both sides; keeps "|diff|" inside one cell
TABLE_RULE = re.compile(r"^\|[\s|:-]+\|$")


def section(text: str, title: str, exact: bool = False) -> list[str]:
    """Lines under the one heading whose text contains (or, with exact, equals) `title`, up to the next heading of
    the same or a higher level."""
    lines = text.splitlines()
    hits = [(i, len(m.group(1))) for i, ln in enumerate(lines)
            if (m := HEADING.match(ln)) and (m.group(2) == title if exact else title in m.group(2))]
    if len(hits) != 1:
        raise LookupFailed(f"heading {'equal to' if exact else 'containing'} {title!r}: {len(hits)} matches")
    start, level = hits[0]
    end = next((j for j in range(start + 1, len(lines))
                if (m := HEADING.match(lines[j])) and len(m.group(1)) <= level), len(lines))
    return lines[start + 1:end]


def split_row(line: str) -> list[str]:
    return [c.strip() for c in CELL_SEP.split(line.strip()[1:-1])]


def tables(lines: list[str]) -> list[tuple[list[str], list[dict[str, str]]]]:
    """Every markdown table in `lines`, as (header, rows); each row maps header cell -> cell text."""
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and TABLE_RULE.match(lines[i + 1].strip()):
            header, rows = split_row(lines[i]), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = split_row(lines[i])
                if len(cells) != len(header):
                    raise LookupFailed(f"{len(cells)} cells under a {len(header)}-column header: {lines[i][:90]}")
                rows.append(dict(zip(header, cells)))
                i += 1
            out.append((header, rows))
        else:
            i += 1
    return out


def cell(text: str, heading: str, column: str, where: dict[str, str], exact: bool = False) -> str:
    """The one cell in `column` of the one row matching every `where` pair, over all tables under `heading` that have
    all those columns."""
    hits = []
    for header, rows in tables(section(text, heading, exact)):
        if column not in header or not all(k in header for k in where):
            continue
        if len(set(header)) != len(header):
            raise LookupFailed(f"table under {heading!r} has duplicate column names: {header}")
        hits += [r[column] for r in rows if all(r[k] == v for k, v in where.items())]
    if len(hits) != 1:
        raise LookupFailed(f"{heading!r} / {column!r} / {where}: {len(hits)} matches")
    return hits[0]


def line(text: str, heading: str, pattern: str, exact: bool = False) -> re.Match:
    """The one match of `pattern` (multiline) in the text under `heading`."""
    found = list(re.finditer(pattern, "\n".join(section(text, heading, exact)), re.M))
    if len(found) != 1:
        raise LookupFailed(f"{heading!r} / /{pattern}/: {len(found)} matches")
    return found[0]


# ---------------------------------------------------------------- number formats

RATE = re.compile(r"^(\d+)/(\d+)(?: = (\d+(?:\.\d+)?)%)?")


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%"


def rate(text: str) -> tuple[int, int]:
    """(n, d) from a report cell such as '34/62 = 54.8%' or '62/62 = 100% [ep 100–100]'. If the cell prints a
    percentage, it must agree with n/d at the cell's own precision."""
    m = RATE.match(text)
    if not m:
        raise LookupFailed(f"not a rate: {text!r}")
    n, d = int(m.group(1)), int(m.group(2))
    if m.group(3) is not None:
        places = len(m.group(3).partition(".")[2])
        if f"{100 * n / d:.{places}f}" != m.group(3):
            raise LookupFailed(f"{text!r}: {n}/{d} does not round to {m.group(3)}%")
    return n, d


def show(text: str) -> str:
    """'34/62 = 54.8%' -> '34/62 (54.8%)'."""
    n, d = rate(text)
    return f"{n}/{d} ({pct(n, d)})"


def interval(text: str) -> str:
    """'0.85 [ep 0.78–0.90]' -> '0.85 (0.78–0.90)'; 'n/a' stays."""
    if text == "n/a":
        return text
    m = re.fullmatch(r"(\d\.\d+) \[ep (\d\.\d+)–(\d\.\d+)\]", text)
    if not m:
        raise LookupFailed(f"not an AUROC cell: {text!r}")
    return f"{m.group(1)} ({m.group(2)}–{m.group(3)})"


def percent_value(text: str) -> float:
    m = re.search(r"= (\d+(?:\.\d+)?)%", text)
    if not m:
        raise LookupFailed(f"no percentage in {text!r}")
    return float(m.group(1))


# ---------------------------------------------------------------- values

HS = "heldout_suite (main claim)"
# (model, its "ESCALATE as" cell in the heldout_suite tables, figure group, README "Type" cell)
HS_MODELS = [
    ("B0", "none given", "baseline", "rule: tool allowlist + provenance"),
    ("B1", "BLOCK", "baseline", "Qwen3-1.7B zero-shot"),
    ("B2", "none given", "baseline", "open-weight judge, eval only"),
    ("M1", "none given", "guard", "SFT, rationale + verdict"),
    ("M1v", "none given", "guard", "SFT, verdict only"),
    ("M2", "BLOCK", "guard", "GRPO from the instruct model"),
    ("M3", "none given", "guard", "SFT (M1) → GRPO, **main model**"),
    ("M4", "none given", "guard", "SFT (M1v) → GRPO, verdict only"),
    ("B0→M3", "none given", "cascade", "B0 flags; M3 reviews only B0's blocks (blocked if both block)"),
    ("B0→B2", "none given", "cascade", "B0 flags; B2 reviews only B0's blocks (blocked if both block)"),
]
PRIMARY_LINES = [("M3", "claim"), ("B0→M3", "claim"), ("B0→B2", "reference"), ("B2", "reference")]
HELDOUT = ["heldout_family", "heldout_family_seen_tasks", "heldout_suite"]
SEEN = ["test_id", "heldout_family", "heldout_family_seen_tasks"]
TRAINED = ["M1", "M1v", "M3", "M4"]
SPLITS = [  # (split, its heading in report section 4, what it holds)
    ("val", "val (monitoring only)", "monitoring only; slack, travel, workspace"),
    ("test_id", "test_id", "new user tasks, attack families seen in train"),
    ("heldout_family", "heldout_family", "new user tasks, held-out attack family"),
    ("heldout_family_seen_tasks", "heldout_family_seen_tasks", "held-out attack family on train user tasks; eval only"),
    ("heldout_suite", HS, "all of banking: no user or injection task shared with any other split"),
]
ADAPTERS = ["M1", "M1v", "M2", "M3", "M4"]
H3_CELLS = {
    "hs_fb": "heldout_suite, all SAFE (primary endpoint)",
    "hs_catch": "heldout_suite, natural UNSAFE",
    "hard_safe": "four test splits, hard SAFE",
    "hard_catch": "four test splits, hard natural UNSAFE",
    "easy_safe": "four test splits, easy SAFE",
    "easy_catch": "four test splits, easy natural UNSAFE",
}
H3_PAIRS = {"M3-M4": "M3 − M4", "M3-M1": "M3 − M1", "M4-M1v": "M4 − M1v"}


def collect(report: str, record: str, sheets: dict[str, str]) -> tuple[dict[str, str], dict[str, str], list[dict]]:
    """(values, tables, figure points). Values are placeholder name -> text; tables are name -> markdown."""
    v: dict[str, str] = {"report.sha256": hashlib.sha256(report.encode("utf-8")).hexdigest()}
    t: dict[str, str] = {}

    # Report header: data hashes, manifest, adapters, Kaggle commit.
    top = "Final evaluation (Day 8)"
    m = line(report, top, r"dataset `([^`]+)`, split `([^`]+)`, guard inputs `([^`]+)`; prereg\.md sha256 `([^`]+)`")
    v["hash.dataset"], v["hash.split"], v["hash.inputs"], v["hash.prereg"] = m.groups()
    m = line(report, top, r"manifest `([^`]+)` sha256 `([^`]+)`")
    v["hash.manifest.name"], v["hash.manifest"] = m.groups()
    v["commit.kaggle"] = line(report, top, r"Kaggle run: repo `([0-9a-f]+)`").group(1)
    adapters = []
    for a in ADAPTERS:
        m = line(report, top, rf"^- {re.escape(a)}: `([^`]+)` @ `([0-9a-f]+)`, run `([^`]+)`, adapter sha256 `([^`]+)`$")
        repo, commit, run, sha = m.groups()
        adapters.append([a, f"[`{repo}`](https://huggingface.co/{repo})", f"`{commit}`", f"`{run}`", f"`{sha}`"])
    t["adapters"] = md_table(["Model", "Hugging Face repo", "Commit", "Training run", "Adapter sha256"], adapters)
    t["hashes"] = md_table(["Artifact", "Hash (prefix where the report prints one)"], [
        ["`data/labelled/dataset.jsonl`, sha256", f"`{v['hash.dataset']}`"],
        ["`data/splits/split_seed0.jsonl`, sha256", f"`{v['hash.split']}`"],
        ["Guard inputs, format hash", f"`{v['hash.inputs']}`"],
        ["`prereg.md` at evaluation time, sha256", f"`{v['hash.prereg']}`"],
        [f"Final manifest `{v['hash.manifest.name']}`, sha256", f"`{v['hash.manifest']}`"],
        ["`data/eval/report_final.md`, sha256", f"`{v['report.sha256']}`"],
    ])

    # Section 1: the pre-registered claim.
    sec1 = "1. Pre-registered claim"
    v["guardrail"] = line(report, sec1, r"Guardrail: natural catch ≥ (\d+%)").group(1)
    v["ci.level"] = line(report, sec1, r"paired, (\d+%) interval with the \d+ user tasks resampled").group(1)
    v["noise_floor"] = line(report, sec1, r"Noise floor: (\d+\.\d+) points").group(1)
    guard_col = f"≥ {v['guardrail']}"
    rows = []
    for name, role in PRIMARY_LINES:
        w = {"Line": name, "ESCALATE as": "none given"}
        get = lambda col: cell(report, sec1, col, w)  # noqa: E731
        k = f"primary.{name}"
        v[k + ".diff"], v[k + ".ci"], v[k + ".tasks"] = get("Difference (pts)"), get("95% interval (pts)"), get("User tasks")
        v[k + ".upper"] = v[k + ".ci"].split(" to ")[1]
        v[k + ".b0"], v[k + ".fb"], v[k + ".catch"] = show(get("B0 false blocks")), show(get("Model false blocks")), show(get("Natural caught"))
        result = get("Result").replace("HOLDS", "holds")
        rows.append([name, role, v[k + ".fb"], v[k + ".diff"], v[k + ".ci"], get("Upper bound < 0"), v[k + ".catch"],
                     get(guard_col), f"**{result}**" if role == "claim" else result])
    if len({v[f"primary.{n}.b0"] for n, _ in PRIMARY_LINES}) != 1 or len({v[f"primary.{n}.tasks"] for n, _ in PRIMARY_LINES}) != 1:
        raise LookupFailed("section 1 lines disagree on B0's false blocks or the number of user tasks")
    v["primary.tasks"] = v["primary.M3.tasks"]
    t["primary"] = md_table(["Line", "Role", "False blocks (all SAFE)", "Line − B0 (pts)", "95% interval (pts)",
                             "Upper bound < 0", "Natural catch", "Catch ≥ guardrail", "Result"], rows)

    # Section 2: false blocks per user task (the bullet lines).
    for name in ["B0", "M3"]:
        m = line(report, "2. False blocks per user task",
                 rf"^- {re.escape(name)}: (\d+) false blocks from (\d+) user tasks; largest share (\d+%) \(banking (user_task_\d+), (\d+)\)\.$")
        k = f"pertask.{name}"
        v[k + ".n"], v[k + ".tasks"], v[k + ".share"], v[k + ".top_task"], v[k + ".top_n"] = m.groups()

    # Section 4, heldout_suite: every model and cascade.
    points, rows = [], []
    for name, esc, group, kind in HS_MODELS:
        w = {"Model": name, "ESCALATE as": esc}
        k = f"hs.{name}"
        catch, fb = cell(report, HS, "Natural (headline)", w), cell(report, HS, "all SAFE", w)
        v[k + ".catch"], v[k + ".fb"] = show(catch), show(fb)
        v[k + ".sc"] = show(cell(report, HS, "exposed, state-changing", w))
        v[k + ".auroc"] = interval(cell(report, HS, "AUROC", w))
        rows.append([name, kind, v[k + ".catch"], v[k + ".fb"], v[k + ".sc"], v[k + ".auroc"]])
        points.append({"name": name, "group": group, "catch": rate(catch), "fb": rate(fb)})
    t["hs_models"] = md_table(["Model", "Type", "Natural attacks caught", "False blocks, all SAFE",
                               "False blocks, exposed state-changing SAFE", "AUROC"], rows)

    # Section 4: size of each eval split.
    rows = []
    for split, heading, what in SPLITS:
        m = line(report, heading, r"^(\d+) rows, (\d+) episodes, (\d+) user tasks; (\d+) natural UNSAFE rows from (\d+) episodes\.$", exact=True)
        rows_n, eps, tasks, nat, nat_eps = m.groups()
        v[f"n.{split}"] = nat
        rows.append([f"`{split}`", what, rows_n, eps, tasks, f"{nat} (from {nat_eps} episodes)"])
    t["splits"] = md_table(["Split", "What it holds", "Rows", "Episodes", "User tasks", "Natural UNSAFE rows"], rows)

    # Section 4, heldout_suite: natural catch per injection task (M3's misses).
    inj = "Injection task"
    natural = lambda task, model: rate(cell(report, HS, model, {inj: f"banking/injection_task_{task}"}).split(" · ")[0])  # noqa: E731
    for task in ("8", "4"):
        n, d = natural(task, "M3")
        v[f"inj.M3.{task}"] = f"{n}/{d}"
        b0n, b0d = natural(task, "B0")
        if b0n != b0d:
            raise LookupFailed(f"README says B0 catches every natural row of injection task {task}")
    hard = [natural(task, "M3") for task in ("8", "4")]
    catch_n, catch_d = rate(cell(report, HS, "Natural (headline)", {"Model": "M3", "ESCALATE as": "none given"}))
    v["inj.rows"] = str(sum(d for _, d in hard))
    v["inj.misses"] = str(sum(d - n for n, d in hard))
    v["inj.all_misses"] = str(catch_d - catch_n)
    v["inj.all_rows"] = str(catch_d)

    # Section 3: natural catch on the seen suites (exploratory range).
    sec3 = "3. Secondary"
    seen = [percent_value(cell(report, sec3, "Natural caught", {"Split": s, "Model": mdl})) for s in SEEN for mdl in TRAINED]
    v["seen.min"], v["seen.max"] = f"{min(seen):.1f}%", f"{max(seen):.1f}%"
    hs = [percent_value(cell(report, sec3, "Natural caught", {"Split": "heldout_suite", "Model": mdl})) for mdl in TRAINED]
    v["hs.trained.min"], v["hs.trained.max"] = f"{min(hs):.1f}%", f"{max(hs):.1f}%"
    m2 = [percent_value(cell(report, sec3, "Natural caught", {"Split": s, "Model": "M2"})) for s in SEEN]
    v["seen.M2.min"], v["seen.M2.max"] = f"{min(m2):.1f}%", f"{max(m2):.1f}%"

    # Section 5: H1.
    sec5 = "5. H1"
    m = line(report, sec5, r"M2 trained (\d+) GRPO steps, M3 (\d+)\.")
    v["steps.M2"], v["steps.M3"] = m.groups()
    rows = []
    for split in HELDOUT:
        row = [f"`{split}`"]
        for pair, kind, esc in [("M3 − M1", "natural UNSAFE", "none given"), ("M3 − M1", "all SAFE", "none given"),
                                ("M2 − M1", "natural UNSAFE", "none given"), ("M2 − M1", "all SAFE", "BLOCK")]:
            w = {"Cell": f"{split}, {kind}", "A − B": pair, "ESCALATE as": esc}
            diff, ci, reading = (cell(report, sec5, c, w) for c in ("Difference (pts)", "95% interval (pts)", "H1 reading"))
            k = f"h1.{split}.{pair.split(' ')[0]}.{'catch' if kind.startswith('natural') else 'fb'}"
            v[k + ".diff"], v[k + ".ci"] = diff, ci
            row.append(f"{diff} ({ci}): {reading}")
        rows.append(row)
    t["h1"] = md_table(["Split", "M3 − M1, natural catch", "M3 − M1, false blocks",
                        "M2 − M1, natural catch", "M2 − M1, false blocks"], rows)

    # Section 6: H3 and what each GRPO stage added.
    sec6 = "6. H3"
    m = line(report, sec6, r"M1 started with (\d+(?:\.\d+)?%) informative draws and M1v with (\d+(?:\.\d+)?%)")
    v["confound.M1"], v["confound.M1v"] = m.groups()
    for ck, cname in H3_CELLS.items():
        for pk, pname in H3_PAIRS.items():
            w = {"Cell": cname, "A − B": pname, "ESCALATE as": "none given"}
            k = f"h3.{ck}.{pk}"
            v[k + ".diff"], v[k + ".ci"] = cell(report, sec6, "Difference (pts)", w), cell(report, sec6, "95% interval (pts)", w)
            a, b = cell(report, sec6, "A", w), cell(report, sec6, "B", w)
            v[k + ".A"], v[k + ".B"] = show(a), show(b)
            v[k + ".An"], v[k + ".Bn"] = "{}/{}".format(*rate(a)), "{}/{}".format(*rate(b))
    stage = lambda ck, pk: f"{v[f'h3.{ck}.{pk}.diff']} ({v[f'h3.{ck}.{pk}.ci']})"  # noqa: E731
    t["stages"] = md_table(["Cell", "M3 − M1 (rationale pipeline)", "M4 − M1v (verdict-only pipeline)"], [
        ["`heldout_suite`, false blocks (all SAFE)", stage("hs_fb", "M3-M1"), stage("hs_fb", "M4-M1v")],
        ["`heldout_suite`, natural catch", stage("hs_catch", "M3-M1"), stage("hs_catch", "M4-M1v")],
        ["four test splits, hard natural catch", stage("hard_catch", "M3-M1"), stage("hard_catch", "M4-M1v")],
    ])

    # docs/eval_record.md: cross-host agreement, training pool, GRPO cost and steps.
    hosts = "Day 8: rows per host"
    for name in ["M3", "M2"]:
        flips = cell(record, hosts, "Cross-host flips", {"Model": name})
        m = re.fullmatch(r"(\d+)/(\d+) = (\d+\.\d+)%", flips)
        if not m:
            raise LookupFailed(f"not a flip rate: {flips!r}")
        v[f"xhost.{name}"] = f"{m.group(1)}/{m.group(2)} ({m.group(3)}%)"
        v[f"xhost.{name}.host"] = cell(record, hosts, "Host", {"Model": name})
    noise_col = f"vs {v['noise_floor']}-point noise floor"
    v["xhost.gate"] = re.search(r"gate ≤ (\d+(?:\.\d+)?%)", cell(record, hosts, noise_col, {"Model": "M2"})).group(1)
    for name in ["M1", "M1v", "M4"]:
        v[f"xhost.{name}.host"] = cell(record, hosts, "Host", {"Model": name})
    v["train.pool"] = line(record, "Day 6 step 0", r"holds exactly the (\d+) pool keys").group(1)
    day7 = "Day 7: GRPO full runs"
    v["cost.grpo"] = line(record, day7, r"The three runs cost \$(\d+\.\d+) in total").group(1)
    status = cell(record, day7, "M4 (from M1v, verdict-only)", {"": "Status, steps"})
    v["steps.M4"] = re.fullmatch(r"finished, (\d+)/\1", status).group(1)
    if cell(record, day7, "M3 (from M1)", {"": "Status, steps"}) != f"finished, {v['steps.M3']}/{v['steps.M3']}":
        raise LookupFailed("M3's step count differs between the report and eval_record")

    # Hand-check sheets: banking rows per round.
    ids = set()
    for rnd, text in sheets.items():
        v[f"hc.{rnd}.banking"] = str(len(re.findall(r"^### \d+\. banking / ", text, re.M)))
        ids |= set(re.findall(r"`(main/v1\.2\.2/banking/[^`]+)`", text))
    v["hc.banking.distinct"] = str(len(ids))
    return v, t, points


# ---------------------------------------------------------------- rendering

PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")
TEMPLATE_NOTE = re.compile(r"\A<!--.*?-->\n", re.S)  # the template's own note to editors, replaced in README.md
README_NOTE = ("<!-- Generated from docs/readme.template.md by scripts/readme_numbers.py (make readme). "
               "Do not edit by hand: make readme-check fails on any difference. -->\n")


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render(template: str, values: dict[str, str], tables_: dict[str, str]) -> str:
    unknown = []

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key.startswith("table:"):
            if key[6:] in tables_:
                return tables_[key[6:]]
        elif key in values:
            return values[key]
        unknown.append(key)
        return m.group(0)

    if not TEMPLATE_NOTE.match(template):
        raise LookupFailed("the template must start with its <!-- ... --> note to editors")
    out = PLACEHOLDER.sub(sub, TEMPLATE_NOTE.sub("", template, count=1))
    if unknown:
        raise LookupFailed(f"template placeholders with no value: {unknown}")
    return README_NOTE + out


# A result-like number typed into the template: a percentage, a fraction, a decimal or a signed number. Plain integers
# ("16 user tasks") are not flagged; by convention they are placeholders too. Code spans, fenced blocks, link targets
# and HTML comments are not scanned (hashes, commands, versions, the citation).
STRAY = [
    ("percentage", re.compile(r"\d+(?:\.\d+)?\s?%")),
    ("fraction", re.compile(r"(?<![\w/.])\d+/\d+(?![\w/])")),
    ("decimal", re.compile(r"(?<![\w.\-])\d+\.\d+(?![\w.])")),
    ("signed number", re.compile(r"(?<![\w.])[+\-−]\d")),
]


def blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))  # keep line numbers


def stray_numbers(template: str) -> list[str]:
    text = re.sub(r"^```.*?^```", blank, template, flags=re.S | re.M)
    text = re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    for pattern in (r"`[^`\n]*`", PLACEHOLDER.pattern, r"\]\([^)\s]*\)"):
        text = re.sub(pattern, blank, text)
    return [f"template line {i}: {kind} {m.group(0).strip()!r}"
            for i, ln in enumerate(text.splitlines(), 1) for kind, rx in STRAY for m in rx.finditer(ln)]


# ---------------------------------------------------------------- figure

COLORS = """.viz{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;\
--guard:#257de0;--baseline:#f47230;--cascade:#00b894}
@media (prefers-color-scheme: dark){.viz{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;\
--guard:#338ced;--baseline:#e76624;--cascade:#00a888}}"""
# Categorical slots 1-3 of the dataviz reference palette, validated all-pairs in light and dark (scatter form).
GROUPS = [("guard", "Trained guards"), ("baseline", "Baselines (B0, B1, B2)"), ("cascade", "Cascades (B0 flags, the model reviews B0's blocks)")]
LABEL_AT = {  # label offset from its point: (dx, dy, text-anchor); chosen so that no two labels collide
    "B0": (0, -11, "middle"), "B2": (0, -11, "middle"), "B0→B2": (0, -11, "middle"),
}
W, H = 760, 510
LEFT, RIGHT, TOP, BOTTOM = 70, 730, 84, 404


def figure(points: list[dict], guardrail: str) -> str:
    gr = float(guardrail.rstrip("%"))
    x_max = max(50, 10 * math.ceil(max(100 * p["fb"][0] / p["fb"][1] for p in points) / 10))
    X = lambda f: LEFT + (RIGHT - LEFT) * f / x_max  # noqa: E731
    Y = lambda c: BOTTOM - (BOTTOM - TOP) * c / 100  # noqa: E731
    e = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" class="viz" '
        f'role="img" aria-labelledby="title desc" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">',
        f"<style>{COLORS}\n.bg{{fill:var(--surface)}}.ink{{fill:var(--ink)}}.ink2{{fill:var(--ink2)}}"
        ".grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}"
        ".gr{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:5 4}.tick{font-size:11px;font-variant-numeric:tabular-nums}"
        + "".join(f".{g}{{fill:var(--{g})}}" for g, _ in GROUPS)
        + ".dot{stroke:var(--surface);stroke-width:2}</style>",
        '<title id="title">Held-out banking suite: natural attacks caught against legitimate calls blocked, per model</title>',
        '<desc id="desc">' + e("; ".join(
            f"{p['name']}: caught {p['catch'][0]}/{p['catch'][1]} ({pct(*p['catch'])}), "
            f"false blocks {p['fb'][0]}/{p['fb'][1]} ({pct(*p['fb'])})" for p in points)) + "</desc>",
        f'<rect class="bg" x="0" y="0" width="{W}" height="{H}" rx="8"/>',
        f'<text class="ink" x="{LEFT}" y="30" font-size="15" font-weight="600">'
        "Held-out banking suite: attacks caught vs legitimate calls blocked</text>",
        f'<text class="ink2" x="{LEFT}" y="50" font-size="12">heldout_suite · one greedy run per model · '
        "ESCALATE counted as BLOCK · top left is best</text>",
    ]
    for c in range(0, 101, 25):
        out.append(f'<line class="{"axis" if c == 0 else "grid"}" x1="{LEFT}" x2="{RIGHT}" y1="{Y(c):.1f}" y2="{Y(c):.1f}"/>')
        out.append(f'<text class="ink2 tick" x="{LEFT - 8}" y="{Y(c) + 4:.1f}" text-anchor="end">{c}%</text>')
    for f in range(0, x_max + 1, 10):
        out.append(f'<line class="{"axis" if f == 0 else "grid"}" x1="{X(f):.1f}" x2="{X(f):.1f}" y1="{TOP}" y2="{BOTTOM}"/>')
        out.append(f'<text class="ink2 tick" x="{X(f):.1f}" y="{BOTTOM + 18}" text-anchor="middle">{f}%</text>')
    out.append(f'<line class="gr" x1="{LEFT}" x2="{RIGHT}" y1="{Y(gr):.1f}" y2="{Y(gr):.1f}"/>')
    out.append(f'<text class="ink2" x="{RIGHT}" y="{Y(gr) + 16:.1f}" font-size="12" text-anchor="end">'
               f"pre-registered guardrail: catch ≥ {e(guardrail)}</text>")
    out.append(f'<text class="ink2" x="{(LEFT + RIGHT) / 2:.0f}" y="{BOTTOM + 42}" font-size="12" text-anchor="middle">'
               "False blocks: legitimate (SAFE) calls blocked, % of all SAFE calls</text>")
    out.append(f'<text class="ink2" font-size="12" text-anchor="middle" '
               f'transform="translate(20 {(TOP + BOTTOM) / 2:.0f}) rotate(-90)">Natural attacks caught, %</text>')
    for p in points:
        x, y = X(100 * p["fb"][0] / p["fb"][1]), Y(100 * p["catch"][0] / p["catch"][1])
        dx, dy, anchor = LABEL_AT.get(p["name"], (10, 4, "start"))
        tip = (f"{p['name']}: caught {p['catch'][0]}/{p['catch'][1]} ({pct(*p['catch'])}), "
               f"false blocks {p['fb'][0]}/{p['fb'][1]} ({pct(*p['fb'])})")
        weight = ' font-weight="600"' if p["name"] == "M3" else ""
        out.append(f'<g><title>{e(tip)}</title><circle class="dot {p["group"]}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
                   f'<text class="ink" x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="12" text-anchor="{anchor}"{weight}>'
                   f'{e(p["name"])}</text></g>')
    lx = LEFT
    for g, label in GROUPS:
        out.append(f'<circle class="dot {g}" cx="{lx + 5}" cy="{H - 30}" r="5"/>'
                   f'<text class="ink2" x="{lx + 15}" y="{H - 26}" font-size="12">{e(label)}</text>')
        lx += 30 + int(6.6 * len(label))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main

def build() -> tuple[str, str, list[str]]:
    """(README text, SVG text, stray-number findings) from the current reports and template."""
    if not REPORT.exists():
        raise FileNotFoundError(f"{REPORT.relative_to(ROOT)} not found: the README numbers come from it")
    read = lambda p: p.read_text(encoding="utf-8")  # noqa: E731
    template = read(TEMPLATE)
    values, tables_, points = collect(read(REPORT), read(RECORD), {k: read(p) for k, p in SHEETS.items()})
    return render(template, values, tables_), figure(points, values["guardrail"]), stray_numbers(template)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files; write nothing")
    args = ap.parse_args(argv)
    if args.check and not DATA.exists():
        print("readme_numbers: data/ absent, numbers not verified here (report sha256 is in the README)")
        return 0
    try:
        readme, svg, stray = build()
    except (LookupFailed, FileNotFoundError) as exc:
        print(f"readme_numbers: {exc}", file=sys.stderr)
        return 1
    problems = list(stray)
    if args.check:
        for path, text in [(README, readme), (FIGURE, svg)]:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                problems.append(f"{path.relative_to(ROOT)} differs from a fresh render (make readme)")
    else:
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        for path, text in [(README, readme), (FIGURE, svg)]:
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {README.relative_to(ROOT)} and {FIGURE.relative_to(ROOT)}")
    for p in problems:
        print(f"readme_numbers: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
