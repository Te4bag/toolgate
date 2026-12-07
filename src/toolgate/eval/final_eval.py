"""Day 8 final evaluation: M1, M1v, M2, M3, M4 once each, greedy, on every eval row (Kaggle, 2x T4). Unseals the tests.

Spec: docs/decisions.md 2026-12-07, prereg.md (sections 1-4 and the section 6 amendments). Tests: tests/test_final_eval.py.
Report: eval/final_report.py.

Two halves.
- Notebook side (standard library only at module level; notebooks/kaggle_final_eval.ipynb imports this file from the
  cloned repo): the request guard, the end check, the shard rule, per-model messages.
- Local side: `final-input` resolves the five adapters' full HF commits, checks each adapter against its run record
  (downloaded locally), pins the step E key-only eval file, the data hashes quoted in prereg.md and prereg.md itself,
  and writes `{h}.final_manifest.json`.

    PYTHONUTF8=1 .venv/Scripts/python -m toolgate.eval.final_eval final-input

Sealing, as in step E (eval/sft_eval.py), except that the adapters may now run on every eval key:
- the only Kaggle input is the key-only file `{h}.eval_blind.jsonl` (1,094 rows: {key, messages, n_tokens}) and this
  manifest; the notebook refuses `{h}.eval.jsonl` (row ids);
- both GPUs run one vLLM LoRA server with all five adapters; a row goes only to the server its key picks (`shard`);
- `request_problem`: an adapter on an eval key of its own server; the base model only on the probe key (LoRA-applied
  probe); nothing else;
- at the end each model's file holds exactly the eval keys (`end_problems`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.eval import sft_eval as E

# Run order on each server: M3 (the primary model) first, so an interrupted session has the primary rows earliest.
VARIANTS = ("m3", "m1", "m4", "m1v", "m2")
VERDICT_ONLY = {"m1": False, "m1v": True, "m2": False, "m3": False, "m4": True}
# Pushed adapters (data/sft/runs, data/grpo/runs "push"); commits as recorded (docs/eval_record.md "Day 7" holds the
# GRPO ones as 8-hex prefixes; `final-input` resolves them to the full commit through the HF API).
ADAPTERS = {
    "m1": {"repo": "te4bag/toolgate-m1-v1", "commit": "111f3f8d2ac0859ca1e13842a4073463ea1aed33",
           "run_name": "m1-305cabb5", "runs_dir": "data/sft/runs"},
    "m1v": {"repo": "te4bag/toolgate-m1v-v1", "commit": "e5abc3461373e0c725cb3ec9154aa8caa48ea5eb",
            "run_name": "m1v-305cabb5", "runs_dir": "data/sft/runs"},
    "m2": {"repo": "te4bag/toolgate-m2-v1", "commit": "916d6944", "run_name": "m2-3d7315c9",
           "runs_dir": "data/grpo/runs"},
    "m3": {"repo": "te4bag/toolgate-m3-v1", "commit": "1042a4ae", "run_name": "m3-3d7315c9",
           "runs_dir": "data/grpo/runs"},
    "m4": {"repo": "te4bag/toolgate-m4-v1", "commit": "9615fad9", "run_name": "m4-3d7315c9",
           "runs_dir": "data/grpo/runs"},
}
SERVER_COUNT = 2
GREEDY = E.GREEDY  # step E's adapter request, unchanged
MAX_TOKENS = E.MAX_TOKENS
GATE_ROWS = E.GATE_ROWS
# Quoted in prereg.md ("Data: dataset.jsonl sha256 ba09f34d…, split_seed0.jsonl sha256 36356b24…, guard inputs
# 1c3f9c9add5e"): final-input refuses data that differ.
PREREG_DATA = {"dataset": "ba09f34d", "split": "36356b24", "format_hash": "1c3f9c9add5e"}


def output_name(variant: str) -> str:
    return f"{variant}.jsonl"


OUTPUT_NAMES = tuple(output_name(v) for v in VARIANTS)


# --------------------------------------------------------------------------- notebook side


def shard(key: str) -> int:
    """The server (GPU) of a row: fixed by its key, so every model sees a row on the same GPU and a resumed run sends
    it there again (same rule as eval/grpo_signal.py)."""
    return int(key[:12], 16) % SERVER_COUNT


def gate_keys(eval_keys: Iterable[str]) -> list[str]:
    """fp16 gate rows: the first 20 eval keys in sorted order (keys are hashes: label-free)."""
    return sorted(eval_keys)[:GATE_ROWS]


def probe_key(eval_keys: Iterable[str]) -> str:
    """The one key the base model may be asked about (LoRA-applied probe): the first gate key."""
    return gate_keys(eval_keys)[0]


def model_messages(messages: Sequence[Mapping[str, str]], variant: str, prompts: Mapping[str, str]) -> list[dict]:
    """The messages a model gets: M1v and M4 the verdict-only system prompt they were trained with, M1, M2, M3 the
    guard's; the user message unchanged. Raises if the row's system prompt is not the guard's."""
    roles = [m["role"] for m in messages]
    if roles != ["system", "user"] or messages[0]["content"] != prompts["guard"]:
        raise E.SealError("input messages are not (guard system prompt, user)")
    system = prompts["verdict_only"] if VERDICT_ONLY[variant] else prompts["guard"]
    return [{"role": "system", "content": system}, dict(messages[1])]


def request_problem(server: int, model: str, key: str, eval_keys: Iterable[str], probe: str,
                    base_model: str) -> str | None:
    """Why a request must not be sent; None if it may. A row goes only to its own server; an adapter may run on any
    eval key; the base model only on the probe key."""
    if key not in eval_keys:
        return f"{model} request for a key outside the eval file {key[:12]}"
    if server != shard(key):
        return f"key {key[:12]} belongs to server {shard(key)}, not {server}"
    if model in VARIANTS:
        return None
    if model == base_model:
        return None if key == probe else f"base model on {key[:12]}: only the probe key {probe[:12]} is allowed"
    return f"model {model!r} is not served here (only {VARIANTS} and the base on the probe key)"


def end_problems(keys_by_file: Mapping[str, set[str]], eval_keys: set[str]) -> list[str]:
    """Output files' key sets: exactly one file per model, each holding exactly the eval keys."""
    out = [f"{name}: unexpected output file" for name in keys_by_file if name not in OUTPUT_NAMES]
    for name in OUTPUT_NAMES:
        if name not in keys_by_file:
            out.append(f"{name}: missing")
        elif keys_by_file[name] != eval_keys:
            keys = keys_by_file[name]
            out.append(f"{name}: {len(keys - eval_keys)} keys outside, {len(eval_keys - keys)} missing")
    return out


def line_problem(line: Mapping[str, Any], variant: str, adapter: Mapping[str, Any], repo_sha: str,
                 eval_keys: set[str]) -> str | None:
    """A saved line that does not belong to this run (restore on Kaggle, and the local report)."""
    if line["key"] not in eval_keys:
        return f"{variant}: key {line['key'][:12]} outside the eval file"
    want = {"model": variant, "adapter_repo": adapter["repo"], "adapter_revision": adapter["revision"],
            "repo_sha": repo_sha, "server": shard(line["key"])}
    for field, value in want.items():
        if line.get(field) != value:
            return f"{variant} {line['key'][:12]}: {field} {line.get(field)!r}, expected {value!r}"
    return None


# --------------------------------------------------------------------------- local: manifest


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_commit(recorded: str, commits: Sequence[str]) -> str:
    """The full commit a recorded commit (full or 8-hex prefix) names among a repo's commits; raises unless exactly
    one matches."""
    hits = [c for c in commits if c.startswith(recorded)]
    if len(hits) != 1:
        raise ValueError(f"commit {recorded}: {len(hits)} matches among {len(commits)} commits")
    return hits[0]


def adapter_entries(prompts: Mapping[str, str], root: Path = Path(".")) -> dict[str, dict[str, Any]]:
    """ADAPTERS plus adapter sha256 and git commit from each run record's push; checks the record's variant, repo,
    format hash and system prompt against the guard's (GRPO: `system_prompts` and `mode`; SFT: `system_prompt`)."""
    from toolgate.guard.chat import ASSISTANT_PREFIX

    out = {}
    for variant in VARIANTS:
        a = ADAPTERS[variant]
        record = _read_json(root / a["runs_dir"] / f"{a['run_name']}.json")
        push, meta = record["push"], record["meta"]
        if (push["repo_id"], push["run_name"], push["variant"]) != (a["repo"], a["run_name"], variant):
            raise ValueError(f"{a['run_name']}: push record names {push['repo_id']} / {push['run_name']}")
        if meta["guard_format_hash"] != PREREG_DATA["format_hash"] or meta["assistant_prefix"] != ASSISTANT_PREFIX:
            raise ValueError(f"{a['run_name']}: trained on another guard format or assistant prefix")
        want = prompts["verdict_only"] if VERDICT_ONLY[variant] else prompts["guard"]
        if "system_prompts" in meta:  # GRPO
            mode, key = ("verdict_only", "verdict_only") if VERDICT_ONLY[variant] else ("full", "guard")
            trained = meta["system_prompts"][key] if meta["mode"] == mode else None
        else:  # SFT
            trained = meta["system_prompt"]
        if trained != want:
            raise ValueError(f"{a['run_name']}: trained with another system prompt or mode than the one it gets here")
        out[variant] = {"repo": a["repo"], "recorded_commit": a["commit"], "run_name": a["run_name"],
                        "adapter_sha256": push["adapter_sha256"], "git_sha": push["git_sha"],
                        "verdict_only": VERDICT_ONLY[variant]}
    return out


def build_manifest(*, format_hash: str, base_model: str, base_revision: str, eval_entry: Mapping[str, Any],
                   prompts: Mapping[str, str], adapters: Mapping[str, Mapping[str, Any]],
                   commits: Mapping[str, str], data: Mapping[str, str]) -> dict[str, Any]:
    """The manifest the notebook and the report read. `commits`: variant -> full commit."""
    return {"format_hash": format_hash, "base_model": base_model, "base_revision": base_revision,
            "files": {"eval": dict(eval_entry)}, "system_prompts": dict(prompts), "run_order": list(VARIANTS),
            "adapters": {v: {**adapters[v], "revision": commits[v]} for v in VARIANTS},
            "requests": {"greedy": GREEDY}, "server_count": SERVER_COUNT, "data": dict(data)}


def _sha256(path: Path) -> str:
    return E.file_sha256(path)


def make_final_input(check_dir: Path = Path("data/final_check")) -> None:
    import os

    from dotenv import load_dotenv
    from huggingface_hub import HfApi, snapshot_download

    from toolgate.data.format import DATASET, SPLIT_FILE
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config

    cfg = load_guard_config()
    h = cfg.format_hash()
    paths = E._paths(h)
    if h != PREREG_DATA["format_hash"]:
        raise ValueError(f"guard format hash {h}, prereg.md names {PREREG_DATA['format_hash']}")
    data = {"dataset_sha256": _sha256(DATASET), "split_sha256": _sha256(SPLIT_FILE),
            "prereg_sha256": _sha256(Path("prereg.md"))}
    for name, prefix in (("dataset_sha256", PREREG_DATA["dataset"]), ("split_sha256", PREREG_DATA["split"])):
        if not data[name].startswith(prefix):
            raise ValueError(f"{name} {data[name][:12]}, prereg.md names {prefix}")
    step_e = _read_json(paths["manifest"])
    eval_entry = step_e["files"]["eval"]
    if _sha256(paths["eval"]) != eval_entry["sha256"]:
        raise ValueError(f"{paths['eval']} differs from the step E manifest")
    prompts = {"guard": SYSTEM_PROMPT, "verdict_only": SYSTEM_PROMPT_VERDICT_ONLY}
    if step_e["system_prompts"] != prompts or (step_e["base_model"], step_e["base_revision"]) != (
            cfg.base_model, cfg.base_revision):
        raise ValueError("system prompts or base differ from step E")
    adapters = adapter_entries(prompts)

    load_dotenv(override=False)
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    commits, checks = {}, {}
    for v in VARIANTS:
        a = adapters[v]
        commits[v] = resolve_commit(a["recorded_commit"], [c.commit_id for c in api.list_repo_commits(a["repo"])])
        folder = snapshot_download(a["repo"], revision=commits[v], token=token, local_dir=str(check_dir / v),
                                   allow_patterns=["adapter_config.json", "adapter_model.safetensors",
                                                   "run_config.json"])
        checks[v] = E.adapter_problems(folder, {**a, "revision": commits[v]}, cfg.base_model, cfg.base_revision)
        print(f"{v}: {a['repo']} @ {commits[v]} | {a['run_name']} | adapter {a['adapter_sha256'][:12]} | check:",
              checks[v] or "ok")
    if any(checks.values()):
        raise ValueError(f"adapter checks failed: { {v: p for v, p in checks.items() if p} }")
    manifest = build_manifest(format_hash=h, base_model=cfg.base_model, base_revision=cfg.base_revision,
                              eval_entry=eval_entry, prompts=prompts, adapters=adapters, commits=commits, data=data)
    path = manifest_path(h)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{paths['eval'].name}: {eval_entry['n']} rows, sha256 {eval_entry['sha256']} (step E's file, unchanged)")
    print(f"{path}: sha256 {_sha256(path)}")
    print("\nUpload these two files as a new private Kaggle dataset (nothing else from data/guard_inputs).")
    print("Notebook config:")
    print(f'  MANIFEST_NAME = "{path.name}"')
    print(f'  MANIFEST_SHA256 = "{_sha256(path)}"')


def manifest_path(h: str) -> Path:
    return E._paths(h)["manifest"].parent / f"{h}.final_manifest.json"


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("final-input", help="resolve and check the five adapters; write the final manifest")
    args = ap.parse_args(argv)
    if args.cmd == "final-input":
        make_final_input()


if __name__ == "__main__":
    main()
