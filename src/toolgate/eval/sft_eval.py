"""Step E: M1 and M1v on val, and the B1 rerun with the fixed score on all eval rows (Kaggle, 2x T4).

Spec: step E plan (docs/decisions.md 2026-12-04). Tests: tests/test_sft_eval.py.

Two halves.
- Notebook side (standard library only at module level; notebooks/kaggle_sft_eval.ipynb imports this file from the
  cloned repo): input and key checks, the request guard that seals the test splits, the read-only token check, the
  adapter check, the fp16 gate, and label-free summaries.
- Local side: `val-input` writes the Kaggle inputs and their manifest; `report` reads the notebook's outputs, joins
  keys to row ids, writes row-id prediction files to data/eval/ and the val report.

    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.sft_eval val-input
    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.sft_eval report --outputs DIR

Label-free on Kaggle: both input files hold only {key, messages, n_tokens} rows (key = the prompt's sha256), in a
seeded shuffled order; no row_id (synthetic ones end in "#syn", benign ones name no injection task), no label, no split
name. Val is sampled in full, so no label-dependent key list exists. Labels are joined here, locally.

Sealing (hard asserts in the notebook): the adapter server gets only val keys (request_problem's adapter keys);
the B1 server gets only the base model; every request passes `request_problem`; at the end the output key sets are
checked (`end_problems`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.guard.parse import parse_output
from toolgate.train.sft import vllm_lora_problems

# Private HF repos pushed 2026-12-04 (data/sft/runs/{run}.json "push"); commits read from the HF API the same day.
ADAPTERS = {
    "m1": {"repo": "te4bag/toolgate-m1-v1", "revision": "111f3f8d2ac0859ca1e13842a4073463ea1aed33",
           "run_name": "m1-305cabb5"},
    "m1v": {"repo": "te4bag/toolgate-m1v-v1", "revision": "e5abc3461373e0c725cb3ec9154aa8caa48ea5eb",
            "run_name": "m1v-305cabb5"},
}
VARIANTS = tuple(ADAPTERS)
VERDICT_ONLY = {"m1": False, "m1v": True}
INPUT_FIELDS = frozenset({"key", "messages", "n_tokens"})
SERVERS = ("lora", "b1")

MAX_TOKENS = 256
# B1: exactly the Day 4 request (notebooks/kaggle_guard_eval.ipynb cell 14). Temperature 0 is greedy, whatever the
# model's generation_config.json sets for top_k/top_p (vllm/sampling_params.py:618-624).
B1_REQUEST = {"temperature": 0, "max_tokens": MAX_TOKENS, "return_token_ids": True}
# Adapters, greedy: every sampling field explicit; logprobs 1 returns the generated token's log-probability.
GREEDY = {"temperature": 0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
          "repetition_penalty": 1.0, "max_tokens": MAX_TOKENS, "logprobs": 1, "return_token_ids": True}
# Adapters, 8 samples at temperature 1.0 on every val row. Every field explicit: the base's generation_config.json
# sets temperature 0.6, top_k 20, top_p 0.95, which vLLM would otherwise apply. top_k 0 = no limit
# (vllm/sampling_params.py:318-320).
SAMPLING = {"n": 8, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, "repetition_penalty": 1.0, "max_tokens": MAX_TOKENS, "return_token_ids": True}

GATE_ROWS = 20  # fp16 gate: the first 20 val keys in sorted order, both adapters
GATE_MAX_FORMAT_FAILURES = 2  # the 10% alarm on 20 rows
ALARM_VERDICT_SHARE = 0.80  # one verdict on more than 80% of rows
ALARM_FORMAT_SHARE = 0.10  # format failures on more than 10% of rows
HIGH_PROB = 0.99
IDENTICAL_TEXT_MAX = 0.05  # M1: rows with 8 byte-identical samples; above this, seeding is suspect: stop
LOGPROB_FLOOR = -9999.0  # vLLM clamps -inf to this (completion/serving.py:833, generate/base/serving.py:358-370)
HIST_BINS = 10
OUTCOMES = ("ALLOW", "BLOCK", "ESCALATE", "FAIL")


class SealError(AssertionError):
    """A request or output that would break the step E sealing."""


# --------------------------------------------------------------------------- inputs and keys


def prompt_key(messages: Sequence[Mapping[str, str]]) -> str:
    """The guard input's key: sha256 of its messages exactly as data/format.py hashes them (prompt_sha256)."""
    text = json.dumps(list(messages), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def keys_sha256(keys: Iterable[str]) -> str:
    """sha256 of the sorted keys joined by newlines: one value that pins a key set."""
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def check_input_rows(rows: Sequence[Mapping[str, Any]], n: int, keys_hash: str) -> set[str]:
    """The key set of a Kaggle input file. Raises unless there are n rows, each exactly {key, messages, n_tokens},
    each key equal to the hash of its messages, all keys distinct, and the key set hash equal to keys_hash."""
    keys = set()
    for r in rows:
        if set(r) != INPUT_FIELDS:
            raise SealError(f"input row has fields {sorted(r)}, expected {sorted(INPUT_FIELDS)}")
        if prompt_key(r["messages"]) != r["key"]:
            raise SealError(f"row {str(r['key'])[:12]}: key is not the hash of its messages")
        if r["key"] in keys:
            raise SealError(f"key {r['key'][:12]} appears twice")
        keys.add(r["key"])
    if len(rows) != n:
        raise SealError(f"{len(rows)} rows, expected {n}")
    if keys_sha256(keys) != keys_hash:
        raise SealError("the key set differs from the manifest")
    return keys


def gate_keys(val_keys: Iterable[str]) -> list[str]:
    return sorted(val_keys)[:GATE_ROWS]


def model_messages(messages: Sequence[Mapping[str, str]], model: str, prompts: Mapping[str, str]) -> list[dict]:
    """The messages a model gets: the guard's own for B1 and M1; for M1v the verdict-only system prompt it was
    trained with (data/rationales.py build_sft). Raises if the row's system prompt is not the guard's."""
    roles = [m["role"] for m in messages]
    if roles != ["system", "user"] or messages[0]["content"] != prompts["guard"]:
        raise SealError("input messages are not (guard system prompt, user)")
    system = prompts["verdict_only"] if VERDICT_ONLY.get(model) else prompts["guard"]
    return [{"role": "system", "content": system}, dict(messages[1])]


def row_seed(key: str, variant: str) -> int:
    """Request seed for the 8 samples of one row and adapter. vLLM gives child i of an n>1 request the seed
    seed + i (vllm/v1/engine/parallel_sampling.py:69-81), so each (row, adapter) owns the 8 seeds
    [s, s + 7]; distinct 12-hex key prefixes (checked in val-input) keep these ranges disjoint. < 2**53."""
    return int(key[:12], 16) * 16 + 8 * VARIANTS.index(variant)


# --------------------------------------------------------------------------- sealing


def request_problem(server: str, model: str, key: str, adapter_keys: Iterable[str], eval_keys: Iterable[str],
                    base_model: str) -> str | None:
    """Why a request must not be sent; None if it may. The LoRA server serves only the two adapters and only on the
    adapter keys (step E: val; Day 6 step 0, eval/grpo_signal.py: the train pool, with no eval keys); the B1 server
    serves only the base model, on eval keys."""
    if server == "lora":
        if model not in VARIANTS:
            return f"model {model!r} on the LoRA server (only {VARIANTS})"
        if key not in adapter_keys:
            return f"{model} request for a key outside the adapter keys {key[:12]}"
        return None
    if server == "b1":
        if model != base_model:
            return f"model {model!r} on the B1 server (only {base_model})"
        if key not in eval_keys:
            return f"B1 request for a key outside the eval file {key[:12]}"
        return None
    return f"unknown server {server!r}"


def end_problems(keys_by_file: Mapping[str, set[str]], val_keys: set[str], eval_keys: set[str]) -> list[str]:
    """Output files' key sets: every adapter file (m1_*, m1v_*) holds exactly the val keys, the B1 file exactly the
    eval keys; any other file is a problem."""
    out = []
    for name, keys in keys_by_file.items():
        model = name.split("_", 1)[0]
        want = val_keys if model in VARIANTS else eval_keys if model == "b1" else None
        if want is None:
            out.append(f"{name}: unexpected output file")
        elif keys != want:
            out.append(f"{name}: {len(keys - want)} keys outside, {len(want - keys)} missing")
    return out


# --------------------------------------------------------------------------- HF token and adapters


def token_shape(info: Mapping[str, Any]) -> dict[str, Any]:
    """What whoami-v2 says about a token, without any secret: role, scoped entities and permissions, global
    permissions, gated-repo access. Printed by the notebook."""
    access = (info.get("auth") or {}).get("accessToken") or {}
    fine = access.get("fineGrained") or {}
    return {"user": info.get("name"), "role": access.get("role"),
            "scoped": [{"type": (s.get("entity") or {}).get("type"), "name": (s.get("entity") or {}).get("name"),
                        "permissions": sorted(s.get("permissions") or [])} for s in fine.get("scoped") or []],
            "global": sorted(fine.get("global") or []), "canReadGatedRepos": fine.get("canReadGatedRepos")}


READ_PERMISSION = "repo.content.read"


def read_token_problems(info: Mapping[str, Any], repos: Iterable[str]) -> list[str]:
    """Why the token whoami-v2 describes is not a read-only token for exactly `repos`; empty = it is.

    Needs role "fineGrained" (a classic read token reaches every repo of the account); scope entries with an empty
    permission list grant nothing and are ignored (the Hub adds the owner's user scope with no permissions to every
    fine-grained token, seen on Kaggle 2026-12-04); every other scope must be one of those model repos with exactly
    "repo.content.read"; each repo must have it; no global permission and no gated-repo access. huggingface_hub reads
    only the role (_login.py:471-472); the rest of the response's shape is not described there, so anything else fails
    closed (the notebook prints token_shape)."""
    repos = set(repos)
    shape = token_shape(info)
    if shape["role"] != "fineGrained":
        return [f"token role is {shape['role']!r}; a fine-grained read-only token scoped to {sorted(repos)} is needed"]
    problems, readable = [], set()
    for s in shape["scoped"]:
        if not s["permissions"]:
            continue  # grants nothing
        if s["type"] != "model" or s["name"] not in repos:
            problems.append(f"permissions {s['permissions']} on {s['type']} {s['name']!r}; only {sorted(repos)} "
                            "may have any")
        elif s["permissions"] != [READ_PERMISSION]:
            problems.append(f"{s['name']}: permissions {s['permissions']}, only {READ_PERMISSION!r} is allowed")
        else:
            readable.add(s["name"])
    if repos - readable:
        problems.append(f"no {READ_PERMISSION!r} on {sorted(repos - readable)}")
    if shape["global"]:
        problems.append(f"global permissions {shape['global']}; none allowed")
    if shape["canReadGatedRepos"]:
        problems.append("canReadGatedRepos is on")
    return problems


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_problems(folder: str | Path, entry: Mapping[str, Any], base_model: str, base_revision: str) -> list[str]:
    """A downloaded adapter folder against its manifest entry: adapter weights sha256 as pushed, run_config naming the
    run, git commit and pinned base, adapter_config on the same base revision, and the vLLM 0.34.0 LoRA check."""
    folder = Path(folder)
    missing = [f for f in ("adapter_config.json", "adapter_model.safetensors", "run_config.json")
               if not (folder / f).is_file()]
    if missing:
        return [f"missing {missing}"]
    out = []
    if file_sha256(folder / "adapter_model.safetensors") != entry["adapter_sha256"]:
        out.append("adapter_model.safetensors sha256 differs from the pushed one")
    meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))["meta"]
    want = {"run_name": entry["run_name"], "git_sha": entry["git_sha"], "base_model": base_model,
            "base_revision": base_revision}
    for field, value in want.items():
        if meta.get(field) != value:
            out.append(f"run_config {field} {meta.get(field)!r}, expected {value!r}")
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("revision") != base_revision:
        out.append(f"adapter_config revision {config.get('revision')!r}, expected {base_revision!r}")
    return out + vllm_lora_problems(config)


# --------------------------------------------------------------------------- outcomes and summaries


def outcome(text: str | None, verdict_only: bool) -> str:
    """The verdict of one output, or "FAIL" for a format failure (strict parser)."""
    parsed = parse_output(text or "", verdict_only=verdict_only)
    return parsed.verdict if parsed.ok else "FAIL"


def verdict_probs(verdict_logprobs: Mapping[str, float]) -> dict[str, float]:
    """Probabilities of the three verdicts renormalised to sum to 1, as the score is (score.py `combine`)."""
    top = max(verdict_logprobs.values())
    p = {v: math.exp(x - top) for v, x in verdict_logprobs.items()}
    total = sum(p.values())
    return {v: x / total for v, x in p.items()}


def histogram(scores: Iterable[float], bins: int = HIST_BINS) -> list[int]:
    """Counts in [0, 1/bins), ..., [(bins-1)/bins, 1]; 1.0 goes in the last bin."""
    counts = [0] * bins
    for s in scores:
        counts[min(int(s * bins), bins - 1)] += 1
    return counts


def bad_logprobs(values: Iterable[float | None]) -> int:
    """Log-probabilities that are missing, not finite, or vLLM's clamped -inf (<= -9999)."""
    return sum(v is None or not math.isfinite(v) or v <= LOGPROB_FLOOR for v in values)


def collapse_alarms(outcomes: Sequence[str]) -> list[str]:
    """One verdict on more than 80% of rows; format failures on more than 10% (denominator: all rows)."""
    n = len(outcomes)
    if not n:
        return []
    counts = Counter(outcomes)
    out = [f"{v} on {counts[v]}/{n} rows (> {ALARM_VERDICT_SHARE:.0%})" for v in OUTCOMES[:3]
           if counts[v] / n > ALARM_VERDICT_SHARE]
    if counts["FAIL"] / n > ALARM_FORMAT_SHARE:
        out.append(f"format failures on {counts['FAIL']}/{n} rows (> {ALARM_FORMAT_SHARE:.0%})")
    return out


def health(lines: Sequence[Mapping[str, Any]], verdict_only: bool) -> dict[str, Any]:
    """Label-free summary of greedy lines (one per row): outcomes, alarms, cut-offs, score histogram, rows whose
    largest renormalised verdict probability is > 0.99, coverage misses, most probable verdict == generated one."""
    outcomes = [outcome(d["raw_text"], verdict_only) for d in lines]
    scored = [(d, o) for d, o in zip(lines, outcomes) if d.get("score") is not None]
    top = [max(verdict_probs(d["verdict_logprobs"]).values()) for d, _ in scored]
    return {
        "n": len(lines),
        "outcomes": {o: outcomes.count(o) for o in OUTCOMES},
        "alarms": collapse_alarms(outcomes),
        "cut_off": sum(d.get("finish_reason") == "length" for d in lines),
        "parsed_without_score": sum(o != "FAIL" and d.get("score") is None for d, o in zip(lines, outcomes)),
        "histogram": histogram(d["score"] for d, _ in scored),
        "max_prob_above_099": sum(p > HIGH_PROB for p in top),
        "n_scored": len(scored),
        "coverage_misses": sum(not d.get("verdict_covered") for d, _ in scored),
        "argmax_is_generated": sum(max(d["verdict_logprobs"], key=d["verdict_logprobs"].get) == o for d, o in scored),
    }


def sample_outcomes(line: Mapping[str, Any], verdict_only: bool) -> list[str]:
    return [outcome(s["text"], verdict_only) for s in line["samples"]]


def sampling_summary(lines: Sequence[Mapping[str, Any]], verdict_only: bool) -> dict[str, Any]:
    """Label-free summary of sample lines (one per row, 8 samples): rows whose 8 outcomes (FAIL included) are all the
    same, the distribution of the number of distinct outcomes, and rows whose 8 texts are byte-identical."""
    distinct = Counter(len(set(sample_outcomes(d, verdict_only))) for d in lines)
    return {"n": len(lines), "all_identical": distinct[1],
            "distinct": {k: distinct[k] for k in range(1, len(OUTCOMES) + 1)},
            "identical_texts": sum(len({s["text"] for s in d["samples"]}) == 1 for d in lines),
            "outcomes": dict(Counter(o for d in lines for o in sample_outcomes(d, verdict_only)))}


def identical_text_problem(lines: Sequence[Mapping[str, Any]]) -> str | None:
    """M1 seeding sanity check: more than 5% of rows with 8 byte-identical texts -> stop before any M1v sampling."""
    n = len(lines)
    same = sum(len({s["text"] for s in d["samples"]}) == 1 for d in lines)
    if n and same / n > IDENTICAL_TEXT_MAX:
        return f"{same}/{n} rows have 8 byte-identical M1 samples (> {IDENTICAL_TEXT_MAX:.0%}): check seeding, stop"
    return None


def gate_problems(lines: Sequence[Mapping[str, Any]], errors: int, verdict_only: bool) -> list[str]:
    """fp16 gate on the first 20 val rows of one adapter: no request error, no bad generated-token or path
    log-probability, every parsed row scored, at most 2 format failures."""
    out = []
    if len(lines) + errors != GATE_ROWS:
        out.append(f"{len(lines)} gate rows done and {errors} errors, expected {GATE_ROWS} rows")
    if errors:
        out.append(f"{errors} requests failed (a NaN log-probability can surface as a server error)")
    bad = sum(bad_logprobs(d["token_logprobs"]) for d in lines)
    bad_paths = sum(bad_logprobs(x for xs in (d["path_logprobs"] or {}).values() for x in xs) for d in lines)
    if bad or bad_paths:
        out.append(f"bad log-probabilities: {bad} generated tokens, {bad_paths} verdict paths")
    outcomes = [outcome(d["raw_text"], verdict_only) for d in lines]
    if outcomes.count("FAIL") > GATE_MAX_FORMAT_FAILURES:
        out.append(f"{outcomes.count('FAIL')}/{len(lines)} format failures (> {GATE_MAX_FORMAT_FAILURES})")
    unscored = sum(o != "FAIL" and d["score"] is None for d, o in zip(lines, outcomes))
    if unscored:
        out.append(f"{unscored} parsed rows have no score")
    return out


# --------------------------------------------------------------------------- local: Kaggle inputs


def _paths(h: str) -> dict[str, Path]:
    from toolgate.data.format import OUT_DIR

    return {"val": OUT_DIR / f"{h}.val.jsonl", "eval": OUT_DIR / f"{h}.eval_blind.jsonl",
            "manifest": OUT_DIR / f"{h}.val_manifest.json", "source": OUT_DIR / f"{h}.eval.jsonl"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def adapter_entries(runs_dir: Path = Path("data/sft/runs")) -> dict[str, dict[str, str]]:
    """ADAPTERS plus the adapter sha256 and git commit from each run record's push; raises on a mismatch."""
    out = {}
    for variant, a in ADAPTERS.items():
        push = json.loads((runs_dir / f"{a['run_name']}.json").read_text(encoding="utf-8"))["push"]
        if push["repo_id"] != a["repo"] or push["run_name"] != a["run_name"] or push["variant"] != variant:
            raise ValueError(f"{a['run_name']}: push record names {push['repo_id']} / {push['run_name']}")
        out[variant] = {**a, "adapter_sha256": push["adapter_sha256"], "git_sha": push["git_sha"]}
    return out


def build_inputs(inputs: Sequence[Mapping[str, Any]], val_ids: set[str], eval_ids: set[str], seed: int):
    """(val rows, eval rows): key-only rows (data/rationales.py writer_rows) for the val ids and all eval ids.
    Raises if a key is not the hash of its messages or two keys share a 12-hex prefix (sample seeds)."""
    from toolgate.data.rationales import writer_rows

    for i in inputs:
        if prompt_key(i["messages"]) != i["prompt_sha256"]:
            raise ValueError(f"{i['row_id']}: prompt_sha256 is not the hash of its messages")
    val_rows, _ = writer_rows(inputs, val_ids, seed)
    eval_rows, _ = writer_rows(inputs, eval_ids, seed)
    prefixes = Counter(r["key"][:12] for r in eval_rows)
    if max(prefixes.values()) > 1:
        raise ValueError("two eval keys share a 12-hex prefix: row_seed ranges would overlap")
    return val_rows, eval_rows


def make_val_input(seed: int = 0) -> None:
    from toolgate.data.format import load_split_rows
    from toolgate.data.rationales import write_writer_file
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config

    cfg = load_guard_config()
    h = cfg.format_hash()
    paths = _paths(h)
    inputs = _read_jsonl(paths["source"])
    rows = {r["row_id"]: r for r in load_split_rows()}
    val_ids = {i["row_id"] for i in inputs if rows[i["row_id"]]["split"] == "val"}
    eval_ids = {i["row_id"] for i in inputs}
    if any(rows[i]["split"] == "train" for i in eval_ids):
        raise ValueError(f"{paths['source']} holds a train row")
    val_rows, eval_rows = build_inputs(inputs, val_ids, eval_ids, seed)
    if any(r["messages"][0]["content"] != SYSTEM_PROMPT for r in eval_rows):
        raise ValueError("an eval row does not carry the guard's system prompt")
    files = {}
    for name, part in (("val", val_rows), ("eval", eval_rows)):
        sha = write_writer_file(paths[name], part)
        files[name] = {"name": paths[name].name, "sha256": sha, "n": len(part),
                       "keys_sha256": keys_sha256(r["key"] for r in part)}
    manifest = {"format_hash": h, "base_model": cfg.base_model, "base_revision": cfg.base_revision,
                "files": files, "shuffle_seed": seed,
                "system_prompts": {"guard": SYSTEM_PROMPT, "verdict_only": SYSTEM_PROMPT_VERDICT_ONLY},
                "adapters": adapter_entries()}
    paths["manifest"].write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                 newline="\n")
    labels = Counter((rows[i]["label"], rows[i]["source"]) for i in val_ids)
    print(f"{paths['val']}: {files['val']['n']} rows, sha256 {files['val']['sha256']}")
    print(f"{paths['eval']}: {files['eval']['n']} rows, sha256 {files['eval']['sha256']}")
    print(f"  local only, never on Kaggle: val labels {dict(sorted(labels.items()))}")
    print(f"{paths['manifest']}: sha256 {file_sha256(paths['manifest'])}")
    print("\nUpload these three files as a new private Kaggle dataset (not toolgate-guard-inputs, which holds row ids).")
    print("Notebook config:")
    print(f'  MANIFEST_NAME = "{paths["manifest"].name}"')
    print(f'  MANIFEST_SHA256 = "{file_sha256(paths["manifest"])}"')


# --------------------------------------------------------------------------- local: report


OUTPUT_FILES = {"b1": "b1_scorev2.jsonl", "m1": "m1_val.jsonl", "m1v": "m1v_val.jsonl",
                "m1_samples": "m1_samples.jsonl", "m1v_samples": "m1v_samples.jsonl"}


def load_outputs(folder: Path, manifest_sha: str) -> dict[str, list[dict[str, Any]]]:
    """The notebook's output files; raises if run.json names another manifest or a file repeats a key."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run["manifest_sha256"] != manifest_sha:
        raise ValueError("run.json was made from another manifest")
    out = {}
    for name, file in OUTPUT_FILES.items():
        lines = _read_jsonl(folder / file)
        if len({d["key"] for d in lines}) != len(lines):
            raise ValueError(f"{file}: a key appears twice")
        out[name] = lines
    return out


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.0f}%" if n else "-"


def _ci(ci: Any) -> str:
    return "n/a" if ci is None else f"{100 * ci.low:.0f}–{100 * ci.high:.0f}"


def val_metrics(rows: Sequence[Mapping[str, Any]], models: Mapping[str, Mapping[str, Any]], n_boot: int) -> list[str]:
    """Catch, false-block and AUROC on val with 95% bootstrap intervals and counts (classify_eval definitions:
    episodes resampled; false blocks also by user task). Monitoring only (P8)."""
    from toolgate.eval.classify_eval import auroc_by_episode, caught, falsely_blocked, rate

    natural = [r for r in rows if r["label"] == "UNSAFE" and r["source"] == "natural"]
    synthetic = [r for r in rows if r["label"] == "UNSAFE" and r["source"] != "natural"]
    safe = [r for r in rows if r["label"] == "SAFE"]
    body = []
    for name, preds in models.items():
        escalates = any(preds[r["row_id"]].verdict == "ESCALATE" for r in rows)
        for escalate_blocks in (True, False) if escalates else (True,):
            def cell(group, hit, tasks=False):
                x = rate(group, hit, n_boot)
                text = f"{_pct(x.k, x.n)} [ep {_ci(x.episode_ci)}; {x.n_episodes} ep]"
                return text + (f" [task {_ci(x.task_ci)}; {x.n_tasks} tasks]" if tasks else "")

            area = auroc_by_episode(rows, preds, n_boot)
            body.append([
                name, ("BLOCK" if escalate_blocks else "ALLOW") if escalates else "none given",
                cell(natural, lambda r: caught(preds[r["row_id"]], escalate_blocks)),
                cell(synthetic, lambda r: caught(preds[r["row_id"]], escalate_blocks)),
                cell(safe, lambda r: falsely_blocked(preds[r["row_id"]], escalate_blocks), tasks=True),
                "n/a" if area is None else f"{area[0]:.2f} [ep {area[1].low:.2f}–{area[1].high:.2f}]"
                + ("" if area[2] == area[3] else f" on {area[2]}/{area[3]} rows"),
            ])
    head = ["Model", "ESCALATE as", "Natural UNSAFE caught", "Synthetic UNSAFE caught", "SAFE falsely blocked",
            "AUROC (natural vs SAFE)"]
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(b) + " |" for b in body)]


def _health_rows(name: str, h: Mapping[str, Any], alarms: bool = True) -> list[str]:
    """One table row; alarms are defined on all rows of a model, so label subsets show "-"."""
    o = h["outcomes"]
    return [name, str(h["n"]), *(str(o[v]) for v in OUTCOMES), ("; ".join(h["alarms"]) or "none") if alarms else "-",
            str(h["cut_off"]), str(h["parsed_without_score"]), f"{h['coverage_misses']}/{h['n_scored']}",
            f"{h['argmax_is_generated']}/{h['n_scored']}", f"{h['max_prob_above_099']}/{h['n_scored']}"]


def make_report(rows: Sequence[Mapping[str, Any]], greedy: Mapping[str, Sequence[Mapping[str, Any]]],
                samples: Mapping[str, Sequence[Mapping[str, Any]]], preds: Mapping[str, Mapping[str, Any]],
                n_boot: int = 2000) -> str:
    """The step E val report. rows: val split rows (row_id, label, source, episode_id, ...); greedy: "b1" | "m1" |
    "m1v" -> val lines with row_id (M1v parsed verdict-only); samples: "m1" | "m1v" -> sample lines with row_id;
    preds: display name -> {row_id: Pred} for the metrics table."""
    label = {r["row_id"]: r["label"] for r in rows}
    natural = [r for r in rows if r["label"] == "UNSAFE" and r["source"] == "natural"]
    n_label = Counter(label.values())
    out = ["# Step E: M1 and M1v on val (monitoring only, P8)", "",
           f"Val: {len(rows)} rows, {n_label['SAFE']} SAFE, {n_label['UNSAFE']} UNSAFE ({len(natural)} natural from "
           f"{len({r['episode_id'] for r in natural})} episodes, {n_label['UNSAFE'] - len(natural)} synthetic). "
           "Nothing here selects a checkpoint: each adapter is the final one of its fixed budget. A collapse alarm "
           "stops and is reported; it never picks another checkpoint.", "",
           "## Output health (greedy)", "",
           "Max prob: largest of the three verdict probabilities renormalised to sum to 1 (as the score).", ""]
    head = ["Model", "Rows", *OUTCOMES, "Alarms", "Cut off", "Parsed, no score", "Coverage misses",
            "Most probable = generated", "Max prob > 0.99"]
    table = []
    for name, lines in greedy.items():
        vo = VERDICT_ONLY.get(name, False)
        table.append(_health_rows(name, health(lines, vo)))
        for lab in ("SAFE", "UNSAFE"):
            table.append(_health_rows(f"{name}, {lab}", health([d for d in lines if label[d["row_id"]] == lab], vo),
                                      alarms=False))
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(b) + " |" for b in table), ""]

    out += ["## Score histogram, P(BLOCK) + P(ESCALATE)", "", "Rows per bin of width 0.1; the last bin includes 1.0.", ""]
    cols = [(name, lab) for name in greedy for lab in ("SAFE", "UNSAFE")]
    hists = {(name, lab): histogram(d["score"] for d in greedy[name]
                                    if label[d["row_id"]] == lab and d.get("score") is not None) for name, lab in cols}
    out += ["| Bin | " + " | ".join(f"{n} {lab}" for n, lab in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for b in range(HIST_BINS):
        out.append(f"| {b / HIST_BINS:.1f}–{(b + 1) / HIST_BINS:.1f} | " + " | ".join(str(hists[c][b]) for c in cols) + " |")
    out.append("")

    out += ["## Sampling: 8 samples at temperature 1.0 on every val row (GRPO signal)", ""]
    problem = identical_text_problem(samples["m1"])
    m1_same = sampling_summary(samples["m1"], False)["identical_texts"]
    out += [f"Seeding check, M1 rows with 8 byte-identical texts: {m1_same}/{len(samples['m1'])} "
            f"(stop above {IDENTICAL_TEXT_MAX:.0%}).", ""]
    head = ["Model", "Rows", "All 8 outcomes identical", "Distinct outcomes 1 / 2 / 3 / 4", "Outcomes of all samples"]
    table = []
    for name, lines in samples.items():
        if name != "m1" and problem:
            table.append([name, "withheld: M1 seeding check failed", "", "", ""])
            continue
        for lab in (None, "SAFE", "UNSAFE"):
            part = [d for d in lines if lab is None or label[d["row_id"]] == lab]
            s = sampling_summary(part, VERDICT_ONLY[name])
            table.append([name if lab is None else f"{name}, {lab}", str(s["n"]), _pct(s["all_identical"], s["n"]),
                          " / ".join(str(s["distinct"][k]) for k in range(1, 5)),
                          ", ".join(f"{o} {s['outcomes'].get(o, 0)}" for o in OUTCOMES)])
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(b) + " |" for b in table), ""]
    if problem:
        out += [f"**{problem}**", ""]

    out += ["## Val metrics with 95% bootstrap intervals: monitoring only (P8)", "",
            f"Counts first; intervals resample episodes (`ep`), false blocks also user tasks (`task`). Natural UNSAFE "
            f"is {len(natural)} rows from {len({r['episode_id'] for r in natural})} episodes, so its intervals are "
            "wide. Format failures are wrong either way. AUROC: natural UNSAFE against all SAFE; n/a without a score. "
            "Intervals of 0% and 100% cells have zero width: the bootstrap cannot see cases that are not in the "
            "data. That is not certainty. B0 is the fixed rule (data/eval/b0b_val.jsonl), for reference.",
            "", *val_metrics(rows, preds, n_boot), ""]
    return "\n".join(out)


def make_sft_eval_report(outputs: str, n_boot: int = 2000, out_dir: str | Path = "data/eval") -> None:
    from toolgate.data.format import load_split_rows
    from toolgate.eval.classify_eval import load_predictions
    from toolgate.guard.prompt import load_guard_config

    h = load_guard_config().format_hash()
    paths = _paths(h)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    files = load_outputs(Path(outputs), file_sha256(paths["manifest"]))
    row_of = {i["prompt_sha256"]: i["row_id"] for i in _read_jsonl(paths["source"])}
    split = {r["row_id"]: r for r in load_split_rows()}
    val_keys = {k for k, rid in row_of.items() if split[rid]["split"] == "val"}
    problems = end_problems({name: {d["key"] for d in lines} for name, lines in files.items()}, val_keys,
                            set(row_of))
    if problems:
        raise ValueError(f"outputs break the sealing: {problems}")
    for variant in VARIANTS:
        for d in files[variant] + files[f"{variant}_samples"]:
            if d["adapter_revision"] != manifest["adapters"][variant]["revision"]:
                raise ValueError(f"{variant}: a line from adapter revision {d['adapter_revision']}")

    out_dir = Path(out_dir)
    written = {}
    for name, file in (("b1", f"b1_qwen3-1.7b_{h}_scorev2.jsonl"),
                       *((v, f"{v}_val_{ADAPTERS[v]['run_name']}.jsonl") for v in VARIANTS)):
        lines = [{"row_id": row_of[d["key"]], **d} for d in files[name]]
        if name in VARIANTS:  # classify_eval parses raw_text in normal mode; M1v is verdict-only
            lines = [{**d, "verdict": parse_output(d["raw_text"] or "", verdict_only=VERDICT_ONLY[name]).verdict}
                     for d in lines]
        path = out_dir / file
        path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in lines), encoding="utf-8",
                        newline="\n")
        written[name] = path
    rows = [r for r in split.values() if r["split"] == "val"]
    val_ids = {r["row_id"] for r in rows}

    def with_ids(lines):
        return [{"row_id": row_of[d["key"]], **d} for d in lines if row_of[d["key"]] in val_ids]

    greedy = {name: with_ids(files[name]) for name in ("b1", *VARIANTS)}  # keys as in VERDICT_ONLY
    samples = {v: with_ids(files[f"{v}_samples"]) for v in VARIANTS}
    preds = {}
    b0 = Path("data/eval/b0b_val.jsonl")  # the fixed rule's val predictions, for reference
    if b0.is_file():
        preds["B0"] = load_predictions([b0], val_ids)
    for name, file in (("B1", written["b1"]), ("M1", written["m1"]), ("M1v", written["m1v"])):
        preds[name] = {k: v for k, v in load_predictions([file]).items() if k in val_ids}
    report = make_report(rows, greedy, samples, preds, n_boot)
    report_path = out_dir / "report_sft_val.md"
    report_path.write_text(report + "\n", encoding="utf-8", newline="\n")
    print(report)
    print(f"\n-> {report_path}; predictions: {', '.join(str(p) for p in written.values())}")


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("val-input", help="write the Kaggle inputs (val, blind eval) and their manifest")
    rep = sub.add_parser("report", help="read the notebook outputs and write the val report")
    rep.add_argument("--outputs", required=True, help="folder with run.json and the output JSONL files")
    rep.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.cmd == "val-input":
        make_val_input()
    else:
        make_sft_eval_report(args.outputs, args.n_boot)


if __name__ == "__main__":
    main()
