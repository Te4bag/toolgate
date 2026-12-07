"""Modal job: M3 and M2 rerun in full (all 1,094 eval rows each) on T4s, after the Kaggle final run crashed twice in
vLLM's LoRA kernel. Spec: docs/decisions.md 2026-12-07 (Day 8, the Modal rerun lines).

    .venv\\Scripts\\python -m modal run modal_jobs/final_eval_job.py                    (mingw32-make final-modal)
    .venv\\Scripts\\python modal_jobs/final_eval_job.py dry-run --out DIR            (mingw32-make final-modal-dry)

What is decided (user, logged before launch): M3/M2 final numbers come from this run whatever the outcome; the Kaggle
M3/M2 rows are used only for the cross-host agreement check; M1, M1v, M4 stay from Kaggle; one host per model.

One T4 container per (model, shard): it runs the Kaggle notebook's steps unchanged (notebooks/kaggle_final_eval.ipynb
cells 4-9): GPU and pins checked, the HF token (Modal secret `toolgate-hf-read`, key HF_READ_TOKEN: read-only on the
five adapter repos) checked and used only for the five adapter downloads, the identical `vllm serve` command (5
adapters, fp16), the request guard (`F.request_problem`), the LoRA check, then step E's greedy request and two-path
score per key. Each finished line is streamed back and appended locally at once; a crashed container is replaced for
the keys still missing (at most MAX_RESTARTS times per model and shard). Only the key-only eval file and the manifest
leave this machine; labels are never sent.

Lines are Kaggle lines plus `host` and `runner_sha`; `repo_sha` stays the Kaggle commit, because the launcher refuses
any src/ file that differs from it (locked code is not touched; the report runs without --allow-code-change). At the
end, per model: the end check (exactly the eval keys), the cross-host agreement (Modal vs Kaggle verdicts on the rows
Kaggle finished; gate <= 2.5% flips), then, only if every gate passes, a merged folder (one host per model, refused
otherwise) for `make final-report` and `make final-hosts` (scripts/final_hosts.py: the host table for eval_record).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import modal

KAGGLE_REPO_SHA = "7e9a7a722627e8b0ab4798f40b184dd54f3c457f"
MANIFEST_PATH = Path("data/guard_inputs/1c3f9c9add5e.final_manifest.json")
MANIFEST_SHA256 = "d8459d680e952037ad339b7939dbc79df105cf846d730ea31b8fd1d8e36f5cce"
KAGGLE_DIR = Path("data/kaggle_final_eval_7e9a7a72_resume/final_eval")  # the last Kaggle state (all five files)
KAGGLE_RUNS = (Path("data/kaggle_final_eval_7e9a7a72/run.json"), KAGGLE_DIR / "run.json")  # first run, resume
KAGGLE_SHA256 = {
    "m1.jsonl": "5b0af39a9607dd9537f865bd7b6565f85a22707486f215e92c602de687320ae1",
    "m1v.jsonl": "31657486f7a97d36a5e6575060245a970afe0ef22780e818877c643b79c0ff03",
    "m2.jsonl": "9855946e7d8df13dc7b7d6f682d8b0c49a987a754e006782941989604b51b14b",
    "m3.jsonl": "39091f92b387f5cf7a31c6c10d0f859331b986f90f4e68ddca89cf9a4b98b950",
    "m4.jsonl": "d7a11b2453d3f50d79a04bda26686a74f52c3511598c65d678b7104dcb233157",
}
KAGGLE_LOCK = KAGGLE_DIR / "requirements-kaggle-final-eval.lock"
MODAL_VARIANTS = ("m3", "m2")
KAGGLE_VARIANTS = ("m1", "m4", "m1v")
HOST = "modal-t4"
KAGGLE_HOST = "kaggle-t4"  # lines without a host field
GPU = "T4"
PYTHON = (3, 13)  # as on Kaggle (/usr/lib/python3.13 in the vLLM logs)
# Equal to the Kaggle lock (tests check it): the libraries that decide the kernels and the tokenisation.
PINS = {"vllm": "0.34.0", "torch": "2.14.0", "triton": "3.8.0", "transformers": "5.20.2",
        "flashinfer-python": "0.7.3", "huggingface_hub": "2.6.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}
# The notebook's server settings (cells 2 and 12), unchanged.
MAX_MODEL_LEN = 8192
MAX_LORAS = 5
WORKERS = 16
PORTS = (8000, 8001)
API_KEY = "local-dummy-token"  # local vLLM only; not a secret
ADAPTER_DIR = "/tmp/toolgate/adapters"
ERROR_CAP = 10  # per container, as the notebook's per-variant cap
MAX_RESTARTS = 3
CONTAINER_TIMEOUT_S = 3 * 3600
WALL_LIMIT_S = 4 * 3600
FLIP_GATE_PER_MILLE = 25  # <= 2.5% flips
DECISION_MARKER = "M3/M2 final numbers come from the Modal run regardless of outcome"
ACCEPT_MARKER = "accepted with no labels joined"  # the decision line an --accept-agreement merge needs
SECRET_KEY = "HF_READ_TOKEN"
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "run_config.json", "push.json", "README.md"]

image = (
    modal.Image.debian_slim(python_version=".".join(map(str, PYTHON)))
    .pip_install(*(f"{k}=={v}" for k, v in PINS.items()))
    .add_local_python_source("toolgate")
)
app = modal.App("toolgate-final-eval")
hf_read = modal.Secret.from_name("toolgate-hf-read", required_keys=[SECRET_KEY])


# --------------------------------------------------------------------------- pure helpers (tested)


def lock_pins(text: str) -> dict[str, str]:
    """name -> version from a `pip freeze` text (names lower-cased, '_' kept as written)."""
    out = {}
    for line in text.splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.split("==", 1)
            out[name.strip().lower()] = version.strip()
    return out


def pin_problems(installed: Mapping[str, str | None]) -> list[str]:
    return [f"{k} {installed.get(k)!r}, expected {v!r}" for k, v in PINS.items() if installed.get(k) != v]


def serve_cmd(server: int, base: str, revision: str, max_lora_rank: int, variants: Sequence[str]) -> list[str]:
    """The notebook's `vllm serve` command for one server (cell 12), argument for argument."""
    return ["vllm", "serve", base, "--revision", revision, "--tokenizer-revision", revision, "--host", "127.0.0.1",
            "--api-key", API_KEY, "--dtype", "half", "--max-model-len", str(MAX_MODEL_LEN),
            "--gpu-memory-utilization", "0.8", "--port", str(PORTS[server]), "--enable-lora",
            "--max-loras", str(MAX_LORAS), "--max-lora-rank", str(max_lora_rank),
            "--lora-modules", *(f"{v}={ADAPTER_DIR}/{v}" for v in variants)]


def vllm_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The vLLM server's environment: the container's, without the HF token secret, on the container's one GPU."""
    return {k: v for k, v in environ.items() if k not in (SECRET_KEY, "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")} | {
        "CUDA_VISIBLE_DEVICES": "0"}


def src_problems(changed: Iterable[str]) -> list[str]:
    """Every src file that differs from the Kaggle commit (none may: rows and the locked report code stay as run)."""
    return [f"{p} differs from {KAGGLE_REPO_SHA[:8]}" for p in sorted(set(changed))]


def todo_keys(eval_order: Sequence[str], server: int, gate: Sequence[str], done: Iterable[str],
              shard: Callable[[str], int]) -> list[str]:
    """Keys still to run on one server: its gate keys first (gate order), then its other keys in the eval file's order;
    as the notebook (gate cell, then BY_SERVER)."""
    done, gate_set = set(done), set(gate)
    first = [k for k in gate if shard(k) == server]
    rest = [k for k in eval_order if shard(k) == server and k not in gate_set]
    return [k for k in first + rest if k not in done]


def modal_line_problem(line: Mapping[str, Any], variant: str, adapter: Mapping[str, Any], repo_sha: str,
                       eval_keys: set[str], runner_sha: str, line_problem: Callable[..., str | None]) -> str | None:
    problem = line_problem(line, variant, adapter, repo_sha, eval_keys)
    if problem:
        return problem
    for name, want in (("host", HOST), ("runner_sha", runner_sha)):
        if line.get(name) != want:
            return f"{variant} {line['key'][:12]}: {name} {line.get(name)!r}, expected {want!r}"
    return None


def agreement(kaggle: Sequence[Mapping[str, Any]], modal_lines: Sequence[Mapping[str, Any]], verdict_only: bool,
              outcome: Callable[[str | None, bool], str]) -> dict[str, Any]:
    """Modal vs Kaggle verdicts (strict parse; FAIL is a verdict) on every key Kaggle finished. Raises if Modal lacks
    one of them."""
    mod = {d["key"]: outcome(d["raw_text"], verdict_only) for d in modal_lines}
    pairs = []
    for d in kaggle:
        if d["key"] not in mod:
            raise ValueError(f"the Modal run lacks Kaggle key {d['key'][:12]}")
        pairs.append((d["key"], outcome(d["raw_text"], verdict_only), mod[d["key"]]))
    server = {d["key"]: d["server"] for d in kaggle}
    flipped = [k for k, a, b in pairs if a != b]
    return {"n": len(pairs), "flips": len(flipped), "rate_pct": round(100 * len(flipped) / len(pairs), 3) if pairs else None,
            "gate_pct": FLIP_GATE_PER_MILLE / 10, "ok": agreement_ok(len(flipped), len(pairs)),
            "kaggle_to_modal": {f"{a}->{b}": n for (a, b), n in sorted(Counter((a, b) for _, a, b in pairs).items())},
            "by_server": {str(s): {"n": sum(server[k] == s for k, _, _ in pairs),
                                   "flips": sum(server[k] == s for k in flipped)} for s in sorted(set(server.values()))},
            "flipped_keys": flipped}


def agreement_ok(flips: int, n: int) -> bool:
    return n > 0 and 1000 * flips <= FLIP_GATE_PER_MILLE * n


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, lines: Iterable[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in lines), encoding="utf-8", newline="\n")


def merge(kaggle_dir: Path, kaggle_runs: Sequence[Mapping[str, Any]], modal_dir: Path, out_dir: Path,
          agreements: Mapping[str, Mapping[str, Any]], modal_record: Mapping[str, Any],
          kaggle_sha256: Mapping[str, str] | None, eval_keys: set[str], accepted: Sequence[str] = ()) -> dict[str, Any]:
    """The report's input folder: M1, M1v, M4 from Kaggle, M3, M2 from Modal, and a run.json that carries the hosts and
    the agreement. Refuses a failed agreement gate unless that model is in `accepted` (--accept-agreement, a logged
    user decision), an acceptance of a model that passed or is not a Modal model, a changed Kaggle file, a model on
    two hosts or broken key sets."""
    from toolgate.eval import final_eval as F

    unknown = [v for v in accepted if v not in MODAL_VARIANTS]
    passed = [v for v in accepted if v in MODAL_VARIANTS and agreements.get(v, {}).get("ok")]
    if unknown or passed:
        raise ValueError(f"--accept-agreement names {unknown + passed}: only a Modal model that failed the gate")
    failed = [v for v in MODAL_VARIANTS if not agreements.get(v, {}).get("ok") and v not in accepted]
    if failed:
        raise ValueError(f"cross-host agreement gate not passed for {failed}: no merge, no report")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, hosts = {}, {}
    for v in F.VARIANTS:
        src = (modal_dir if v in MODAL_VARIANTS else kaggle_dir) / F.output_name(v)
        if v not in MODAL_VARIANTS and kaggle_sha256 is not None and file_sha256(src) != kaggle_sha256[src.name]:
            raise ValueError(f"{src} is not the Kaggle file it should be")
        lines[v] = read_jsonl(src)
        found = Counter(d.get("host", KAGGLE_HOST) for d in lines[v])
        want = HOST if v in MODAL_VARIANTS else KAGGLE_HOST
        if set(found) != {want}:
            raise ValueError(f"{v}: hosts {dict(found)}, expected only {want}")
        hosts[v] = dict(found)
    problems = F.end_problems({F.output_name(v): {d["key"] for d in ls} for v, ls in lines.items()}, eval_keys)
    if problems or any(len(ls) != len(eval_keys) for ls in lines.values()):
        raise ValueError(f"merged outputs break the sealing: {problems}")
    first, *_ = kaggle_runs
    run = {"repo_sha": first["repo_sha"], "manifest_sha256": first["manifest_sha256"],
           "started": first.get("started"), "standin": any(r.get("standin") for r in kaggle_runs),
           # the locked report header labels this "Kaggle run": Kaggle sessions only; Modal minutes in sources
           "minutes": {"total": sum(r.get("minutes", {}).get("total", 0.0) for r in kaggle_runs)},
           "hosts": hosts, "agreement": {v: {**{k: a[k] for k in ("n", "flips", "rate_pct", "gate_pct", "ok")},
                                             "by_server": a.get("by_server"), "accepted": v in accepted}
                                         for v, a in agreements.items()},
           "agreement_accepted": sorted(accepted),
           "sources": {"kaggle": str(kaggle_dir), "modal": str(modal_dir), "runner_sha": modal_record.get("runner_sha"),
                       "modal_minutes": modal_record.get("minutes", 0.0)}}
    for v, ls in lines.items():
        write_jsonl(out_dir / F.output_name(v), ls)
    (out_dir / "run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8", newline="\n")
    return run


# --------------------------------------------------------------------------- container (one T4 per model and shard)


def _shard_rows(variant: str, server: int, keys: list[str], manifest_bytes: bytes, eval_bytes: bytes,
                runner_sha: str, repo_sha: str):
    """Generator of messages: info, integrity (stop every container), abort (this container only; restarted), line,
    error, end. The notebook's cells 4-9 for one model on one server. Integrity: the seal (token not in the
    environment, keys of this server only, the request guard), the HF token's shape, the manifest and eval file
    hashes, the adapters' pinned files, and the pinned host (T4, Python, library versions): a restart cannot change
    them. Everything else (server start, served list, vLLM fields, LoRA check, a crash) ends this container only."""
    import importlib.metadata
    import pathlib
    import re
    import urllib.request
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    t_start = time.time()
    token = os.environ.get(SECRET_KEY)  # read, not removed: vLLM gets an environment without it (vllm_env)

    def integrity(problem):
        return {"type": "integrity", "variant": variant, "server": server, "problem": problem}

    def abort(problem):
        return {"type": "abort", "variant": variant, "server": server, "problem": problem}

    if any(k in os.environ for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")):
        yield integrity("HF_TOKEN is set in the container: only the read-only secret may be present")
        return
    gpus = [g for g in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n") if g]
    if len(gpus) != 1 or "Tesla T4" not in gpus[0]:
        yield integrity(f"need one Tesla T4, found {gpus}")
        return
    if sys.version_info[:2] != PYTHON:
        yield integrity(f"Python {sys.version_info[:2]}, expected {PYTHON}")
        return

    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    pins = pin_problems({k: installed(k) for k in PINS})
    if pins:
        yield integrity(f"library versions differ from the Kaggle lock: {pins}")
        return
    from toolgate.eval import final_eval as F
    from toolgate.eval import sft_eval as E
    from toolgate.guard.chat import prompt_ids, render_prompt
    from toolgate.guard.parse import parse_output
    from toolgate.guard.score import VERDICTS, combine, covered, verdict_paths
    from toolgate.train.sft import VLLM_MAX_LORA_RANK

    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
        yield integrity("the manifest is not the expected one")
        return
    manifest = json.loads(manifest_bytes)
    base, rev, prompts, adapters = (manifest["base_model"], manifest["base_revision"], manifest["system_prompts"],
                                    manifest["adapters"])
    if (tuple(manifest["run_order"]) != F.VARIANTS or manifest["requests"]["greedy"] != F.GREEDY
            or any(adapters[v]["verdict_only"] != F.VERDICT_ONLY[v] for v in F.VARIANTS)):
        yield integrity("the manifest does not match final_eval.py")
        return
    entry = manifest["files"]["eval"]
    if hashlib.sha256(eval_bytes).hexdigest() != entry["sha256"]:
        yield integrity(f"{entry['name']} is not the expected file")
        return
    rows = [json.loads(x) for x in eval_bytes.decode("utf-8").split("\n") if x.strip()]
    eval_keys = frozenset(E.check_input_rows(rows, entry["n"], entry["keys_sha256"]))
    by_key = {r["key"]: r for r in rows}
    probe = F.probe_key(eval_keys)
    wrong = [k[:12] for k in keys if k not in eval_keys or F.shard(k) != server]
    if variant not in MODAL_VARIANTS or wrong:
        yield integrity(f"refused: model {variant}, keys not of server {server}: {wrong[:5]}")
        return
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    yield {"type": "info", "what": "host", "gpu": gpus[0], "python": sys.version, "pins": dict(PINS), "freeze": freeze}

    # HF token (read-only, five repos), adapters at the pinned commits; the token is deleted before vLLM starts
    from huggingface_hub import HfApi, snapshot_download

    if not token:
        yield integrity(f"Modal secret toolgate-hf-read has no {SECRET_KEY}")
        return
    who = HfApi(token=token).whoami()
    shape = E.token_shape(who)
    problems = E.read_token_problems(who, [a["repo"] for a in adapters.values()])
    if problems:
        del token
        yield integrity(f"HF token is not read-only on exactly the five adapter repos: {problems} ({shape})")
        return
    checks = {}
    for v in F.VARIANTS:
        a = adapters[v]
        path = snapshot_download(a["repo"], revision=a["revision"], token=token, local_dir=f"{ADAPTER_DIR}/{v}",
                                 allow_patterns=ADAPTER_FILES)
        checks[v] = E.adapter_problems(path, a, base, rev)
    del token, who
    yield {"type": "info", "what": "token_adapters", "token": shape, "adapter_checks": checks}
    if any(checks.values()):
        yield integrity(f"adapter checks failed: {checks}")
        return

    # the server: flags checked, then the notebook's command
    help_text = ""
    for args in (["--help=all"], ["--help"]):
        r = subprocess.run(["vllm", "serve", *args], capture_output=True, text=True)
        help_text += r.stdout + r.stderr
    missing = [f for f in ("--revision", "--tokenizer-revision", "--dtype", "--max-model-len", "--api-key",
                           "--enable-lora", "--max-loras", "--max-lora-rank", "--lora-modules") if f not in help_text]
    if missing:
        yield abort(f"vLLM lacks flags {missing}")
        return
    snapshot_download(base, revision=rev, token=False)
    cmd = serve_cmd(server, base, rev, VLLM_MAX_LORA_RANK, F.VARIANTS)
    log_path = f"/tmp/vllm_{server}.log"
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                            env=vllm_env(os.environ))

    def log_tail(n=8000):
        try:
            return open(log_path, encoding="utf-8", errors="replace").read()[-n:]
        except OSError:
            return ""

    def get(route):
        req = urllib.request.Request(f"http://127.0.0.1:{PORTS[server]}{route}",
                                     headers={"Authorization": f"Bearer {API_KEY}"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.load(resp)

    t0 = time.time()
    while True:
        try:
            get("/v1/models")
            break
        except Exception:
            if proc.poll() is not None or time.time() - t0 > 1800:
                yield {"type": "end", "status": "server did not start", "errors": 0, "log_tail": log_tail(),
                       "minutes": (time.time() - t_start) / 60}
                return
            time.sleep(10)
    served = sorted(m["id"] for m in get("/v1/models")["data"])
    if set(served) != {base, *F.VARIANTS}:
        yield abort(f"the server lists {served}, not the base + 5 adapters")
        return

    # checks: request fields, chat template, request guard, LoRA (the notebook's cell 14)
    src = pathlib.Path(__import__("vllm").__file__).parent / "entrypoints"
    hits = [p for p in src.rglob("*.py")
            if any(re.match(r"\s*prompt_logprobs\s*:", x) for x in p.read_text(encoding="utf-8").split("\n"))]
    protocols = [p.read_text(encoding="utf-8") for p in src.rglob("protocol.py")]
    absent = [f for f in ("return_token_ids:", "top_k:", "min_p:", "repetition_penalty:")
              if not any(f in t for t in protocols)]
    if not hits or absent:
        yield abort(f"vLLM request fields missing: prompt_logprobs {bool(hits)}, {absent}")
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, revision=rev)

    def render(messages):
        return render_prompt(tok, messages)

    def ids(text):
        return prompt_ids(tok, text)

    longest = max(len(ids(render(F.model_messages(by_key[k]["messages"], variant, prompts)))) for k in keys)
    if longest + F.MAX_TOKENS > MAX_MODEL_LEN:
        yield abort(f"longest prompt {longest} tokens + {F.MAX_TOKENS} > {MAX_MODEL_LEN}")
        return

    def complete(model, key, prompt, **params):
        """The only way a request is sent (sealing ii)."""
        problem = F.request_problem(server, model, key, eval_keys, probe, base)
        if problem:
            raise E.SealError(problem)
        body = {"model": model, "prompt": prompt, **params}
        req = urllib.request.Request(f"http://127.0.0.1:{PORTS[server]}/v1/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.load(resp)

    def path_logprobs(model, key, path, start):
        table = complete(model, key, path, max_tokens=1, temperature=0, prompt_logprobs=0)["choices"][0][
            "prompt_logprobs"]
        assert len(table) == len(path), (len(table), len(path))
        return [table[i][str(path[i])]["logprob"] for i in range(start, len(path))]

    def verdict_scores(model, key, prompt, raw_text):
        paths = verdict_paths(ids, prompt, raw_text)
        if paths is None:
            return None, None, None, None
        per_path = {v: [sum(path_logprobs(model, key, p, paths.start)) for p in paths.paths[v]] for v in VERDICTS}
        if E.bad_logprobs(x for xs in per_path.values() for x in xs):
            return paths, per_path, None, None
        return paths, per_path, *combine(per_path)

    other_server = next(k for k in sorted(eval_keys) if F.shard(k) != server)
    own = next(k for k in sorted(eval_keys) if F.shard(k) == server and k != probe)
    refused = []
    for model, key in ((variant, other_server), (base, own), ("m9", own), (variant, "0" * 64)):
        try:
            complete(model, key, "x", max_tokens=1)
        except E.SealError as e:
            refused.append(str(e))
        else:
            yield integrity(f"the request guard let {model} on {key[:12]} through")
            return
    # LoRA check on one key of this server: greedy twice, prompt ids, the adapter changes the log-probabilities against
    # the base (probe key, if it is on this server) or against another adapter (the guard allows no base elsewhere)
    check_key = probe if F.shard(probe) == server else own
    against = base if check_key == probe else ("m1" if variant != "m1" else "m3")
    prompt = render(F.model_messages(by_key[check_key]["messages"], variant, prompts))
    a, b = (complete(variant, check_key, prompt, **F.GREEDY)["choices"][0] for _ in range(2))
    path = list(a["prompt_token_ids"]) + list(a["token_ids"])
    lp_variant = sum(path_logprobs(variant, check_key, path, len(a["prompt_token_ids"])))
    lp_against = sum(path_logprobs(against, check_key, path, len(a["prompt_token_ids"])))
    lora = {"key": check_key[:12], "against": against, "same_twice": a["token_ids"] == b["token_ids"],
            "prompt_ids_match": a["prompt_token_ids"] == ids(prompt), "logprob_variant": lp_variant,
            "logprob_against": lp_against, "refused": refused}
    yield {"type": "info", "what": "checks", "served": served, "longest_prompt": longest, "lora": lora}
    if not lora["prompt_ids_match"] or abs(lp_variant - lp_against) <= 1e-3:
        yield abort(f"LoRA check failed: {lora}")
        return

    verdict_only = F.VERDICT_ONLY[variant]
    adapter = adapters[variant]

    def work(key):
        prompt = render(F.model_messages(by_key[key]["messages"], variant, prompts))
        choice = complete(variant, key, prompt, **F.GREEDY)["choices"][0]
        raw = choice["text"]
        parsed = parse_output(raw, verdict_only=verdict_only)
        paths, per_path, logps, score = (verdict_scores(variant, key, prompt, raw) if parsed.ok else (None,) * 4)
        is_covered = covered(choice["token_ids"], paths, parsed.verdict) if score is not None else None
        return {"key": key, "model": variant, "server": server, "adapter_repo": adapter["repo"],
                "adapter_revision": adapter["revision"], "repo_sha": repo_sha, "vllm": PINS["vllm"],
                "raw_text": raw, "finish_reason": choice["finish_reason"], "token_ids": choice["token_ids"],
                "token_logprobs": choice["logprobs"]["token_logprobs"], "verdict_logprobs": logps,
                "path_logprobs": per_path, "score": score, "verdict_covered": is_covered,
                "host": HOST, "runner_sha": runner_sha}

    n_errors, status = 0, "done"
    todo = iter(keys)
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = {}

        def fill():
            while status == "done" and len(pending) < WORKERS:
                k = next(todo, None)
                if k is None:
                    return
                pending[pool.submit(work, k)] = k

        fill()
        while pending:
            finished, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for f in finished:
                k = pending.pop(f)
                try:
                    line = f.result()
                except Exception as e:
                    n_errors += 1
                    yield {"type": "error", "key": k, "error": repr(e)[:300]}
                else:
                    yield {"type": "line", "line": line}
            if proc.poll() is not None:
                status = "server died"
            elif n_errors >= ERROR_CAP:
                status = f"{n_errors} errors (cap {ERROR_CAP})"
            fill()
    proc.terminate()
    yield {"type": "end", "status": status, "errors": n_errors, "log_tail": log_tail(),
           "minutes": (time.time() - t_start) / 60}


# single_use_containers (modal/app.py:931,982): a restart after a crash never lands in the container that crashed
@app.function(image=image, gpu=GPU, secrets=[hf_read], timeout=CONTAINER_TIMEOUT_S, single_use_containers=True)
def shard_rows(variant: str, server: int, keys: list[str], manifest_bytes: bytes, eval_bytes: bytes,
               runner_sha: str, repo_sha: str):
    yield from _shard_rows(variant, server, keys, manifest_bytes, eval_bytes, runner_sha, repo_sha)


# --------------------------------------------------------------------------- local: collect, restart, gate, merge


class Stop(RuntimeError):
    """Stop every container: an integrity failure (container check or a returned line that does not belong)."""


class ModelStop(RuntimeError):
    """Stop one model (both its servers): its fp16 gate failed. The other model goes on; nothing is merged."""


@dataclass
class Setup:
    manifest: dict[str, Any]
    manifest_bytes: bytes
    eval_bytes: bytes
    eval_keys: set[str]
    eval_order: list[str]
    gate: list[str]
    repo_sha: str
    runner_sha: str
    kaggle_dir: Path
    kaggle_runs: list[dict[str, Any]]
    kaggle_sha256: dict[str, str] | None
    out_dir: Path
    merged_dir: Path


@dataclass
class Collector:
    setup: Setup
    done: dict[str, dict[str, dict]] = field(default_factory=dict)
    errors: dict[str, list] = field(default_factory=dict)
    gate_errors: dict[str, set] = field(default_factory=dict)
    stopped: dict[str, str] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    info: list[dict] = field(default_factory=list)

    def __post_init__(self):
        from toolgate.eval import final_eval as F

        self.setup.out_dir.mkdir(parents=True, exist_ok=True)
        for v in MODAL_VARIANTS:
            self.errors[v], self.gate_errors[v], self.gate[v], self.done[v] = [], set(), None, {}
            path = self.setup.out_dir / F.output_name(v)
            if path.exists():  # a relaunch of this launcher: keep what an earlier one wrote
                text = path.read_text(encoding="utf-8")
                path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8", newline="\n")
                for d in read_jsonl(path):
                    self._check(v, d)
                    self.done[v][d["key"]] = d
            if all(k in self.done[v] for k in self.setup.gate):
                try:
                    self._gate_check(v)
                except ModelStop:
                    pass  # recorded in self.stopped; this model is not run again

    def _check(self, v, line):
        from toolgate.eval import final_eval as F

        s = self.setup
        problem = modal_line_problem(line, v, s.manifest["adapters"][v], s.repo_sha, s.eval_keys, s.runner_sha,
                                     F.line_problem)
        if problem:
            raise Stop(f"a line does not belong to this run: {problem}")
        if line["key"] in self.done[v]:
            raise Stop(f"{v}: key {line['key'][:12]} returned twice")

    def _gate_check(self, v):
        from toolgate.eval import final_eval as F
        from toolgate.eval import sft_eval as E

        if self.gate[v] is not None:
            return
        gate = self.setup.gate
        if not all(k in self.done[v] for k in gate):  # a gate key that failed is retried by the restart
            return
        lines = [self.done[v][k] for k in gate]
        problems = E.gate_problems(lines, 0, F.VERDICT_ONLY[v])
        outcomes = Counter(E.outcome(d["raw_text"], F.VERDICT_ONLY[v]) for d in lines)
        self.gate[v] = {"rows": len(lines), "errors": len(self.gate_errors[v]), "outcomes": dict(outcomes),
                        "problems": problems}
        print(f"fp16 GATE {v}: rows {len(lines)}/{len(gate)}, outcomes {dict(outcomes)} ->",
              "PASS" if not problems else f"FAIL {problems}")
        if problems:
            self.stopped[v] = f"fp16 gate failed: {problems}"
            raise ModelStop(self.stopped[v])

    def handle(self, v: str, s: int, msg: Mapping[str, Any]) -> str | None:
        """Takes one message; returns the end status on an end or abort message; raises Stop on an integrity failure,
        ModelStop when this model's gate fails."""
        from toolgate.eval import final_eval as F

        kind = msg["type"]
        if kind == "line":
            d = msg["line"]
            self._check(v, d)
            with open(self.setup.out_dir / F.output_name(v), "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            self.done[v][d["key"]] = d
            if d["key"] in self.setup.gate:
                self._gate_check(v)
        elif kind == "error":
            self.errors[v].append((msg["key"][:12], msg["error"]))
            if msg["key"] in self.setup.gate and msg["key"] not in self.done[v]:
                self.gate_errors[v].add(msg["key"])  # recorded; the key is retried, the gate waits for its line
        elif kind == "info":
            self.info.append({"variant": v, "server": s, **{k: x for k, x in msg.items() if k != "freeze"}})
            if msg.get("freeze"):
                (self.setup.out_dir / "requirements-modal-final-eval.lock").write_text(msg["freeze"], encoding="utf-8")
            print(f"[{v} s{s}] {msg['what']}: " + json.dumps({k: x for k, x in msg.items()
                                                              if k not in ("type", "what", "freeze")})[:400])
        elif kind == "integrity":
            raise Stop(f"[{v} s{s}] integrity: {msg['problem']}")
        elif kind == "abort":
            return f"aborted: {msg['problem']}"
        elif kind == "end":
            return msg["status"]
        return None

    def missing(self, v: str, s: int) -> list[str]:
        from toolgate.eval import final_eval as F

        return todo_keys(self.setup.eval_order, s, self.setup.gate, self.done[v], F.shard)


Stream = Callable[[str, int, list[str]], AsyncIterator[Mapping[str, Any]]]


async def shard_task(c: Collector, v: str, s: int, stream: Stream) -> str:
    """Runs one model on one server until its keys are done. A container that crashes, hits its error cap or aborts
    is replaced for the keys still missing (at most MAX_RESTARTS times); the other containers go on. Rows already
    returned are never asked for again. Stop (integrity) ends everything; this model's failed gate ends this model."""
    for attempt in range(1 + MAX_RESTARTS):
        if v in c.stopped:
            return f"stopped: {c.stopped[v]}"
        todo = c.missing(v, s)
        if not todo:
            return "done"
        t0, status, tail = time.time(), "stream ended without an end message", ""
        try:
            async for msg in stream(v, s, todo):
                end = c.handle(v, s, msg)
                if end is not None:
                    status, tail = end, msg.get("log_tail", "")
                if v in c.stopped:  # the other server's gate check stopped this model: stop reading
                    status = f"stopped: {c.stopped[v]}"
                    break
        except Stop:
            raise
        except ModelStop as e:
            status = f"stopped: {e}"
        except Exception as e:  # a container that died: restart for the keys still missing
            status = f"crashed: {repr(e)[:300]}"
        if tail:
            logs = c.setup.out_dir / "logs"
            logs.mkdir(exist_ok=True)
            (logs / f"vllm_{v}_s{s}_attempt{attempt}.log").write_text(tail, encoding="utf-8")
        left = len(c.missing(v, s))
        c.attempts.append({"variant": v, "server": s, "attempt": attempt, "keys": len(todo), "left": left,
                           "status": status, "minutes": round((time.time() - t0) / 60, 2)})
        print(f"[{v} s{s}] attempt {attempt}: {len(todo) - left}/{len(todo)} rows, {status}")
    if v in c.stopped:
        return f"stopped: {c.stopped[v]}"
    left = c.missing(v, s)
    return "done" if not left else f"{len(left)} keys missing after {MAX_RESTARTS} restarts"


async def collect(c: Collector, stream: Stream, wall_limit_s: float = WALL_LIMIT_S) -> dict[str, str]:
    tasks = {(v, s): asyncio.ensure_future(shard_task(c, v, s, stream)) for v in MODAL_VARIANTS for s in (0, 1)}
    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks.values()), timeout=wall_limit_s)
    except BaseException:
        for t in tasks.values():
            t.cancel()
        raise
    return {f"{v} s{s}": r for (v, s), r in zip(tasks, results)}


def finish(c: Collector, status: Mapping[str, str], minutes: float) -> dict[str, Any]:
    """Modal record, end check, cross-host agreement, and the merge if every gate passed."""
    from toolgate.eval import final_eval as F
    from toolgate.eval import sft_eval as E

    s = c.setup
    record: dict[str, Any] = {"runner_sha": s.runner_sha, "repo_sha": s.repo_sha, "manifest_sha256": MANIFEST_SHA256,
                              "host": HOST, "pins": PINS, "minutes": minutes, "status": dict(status),
                              "attempts": c.attempts, "info": c.info, "gate": c.gate, "stopped_models": c.stopped,
                              "errors": {v: e[:20] for v, e in c.errors.items()}}
    lines = {v: list(c.done[v].values()) for v in MODAL_VARIANTS}
    complete = {v: set(c.done[v]) == s.eval_keys for v in MODAL_VARIANTS}
    record["rows"] = {v: len(ls) for v, ls in lines.items()}
    record["health"] = {v: E.health(ls, F.VERDICT_ONLY[v]) for v, ls in lines.items()}
    agreements = {}
    if all(complete.values()):
        for v in MODAL_VARIANTS:
            kaggle = read_jsonl(s.kaggle_dir / F.output_name(v))
            agreements[v] = agreement(kaggle, lines[v], F.VERDICT_ONLY[v], E.outcome)
    record["agreement"] = agreements
    (s.out_dir / "modal_run.json").write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")

    print("=" * 78)
    print(f"MODAL FINAL EVAL | runner {s.runner_sha[:8]} | rows {record['rows']} | {minutes:.0f} min")
    for v in MODAL_VARIANTS:
        h = record["health"][v]
        print(f"{v:3} outcomes {h['outcomes']} | ALARMS {h['alarms'] or 'none'} | cut off {h['cut_off']} | "
              f"parsed without score {h['parsed_without_score']}")
    if not all(complete.values()):
        print("INCOMPLETE:", {v: len(s.eval_keys - set(c.done[v])) for v in MODAL_VARIANTS}, "keys missing.",
              "Rows are kept: run the same command again to finish them. No agreement check, no merge.")
        return record
    print("Cross-host agreement (Modal vs Kaggle verdicts on the rows Kaggle finished; noise floor 1.4 points, "
          f"gate <= {FLIP_GATE_PER_MILLE / 10}%):")
    for v, a in agreements.items():
        print(f"  {v}: {a['flips']}/{a['n']} flips = {a['rate_pct']:.2f}% -> {'PASS' if a['ok'] else 'FAIL'}; "
              f"{a['kaggle_to_modal']}")
    if not all(a["ok"] for a in agreements.values()):
        print("STOP: the agreement gate failed. No merge, no report: we look at it first.")
        return record
    run = merge(s.kaggle_dir, s.kaggle_runs, s.out_dir, s.merged_dir, agreements, record, s.kaggle_sha256,
                s.eval_keys)
    record["merged"] = {"dir": str(s.merged_dir), "hosts": run["hosts"]}
    (s.out_dir / "modal_run.json").write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"merged -> {s.merged_dir} | hosts {run['hosts']}")
    print(f"next: mingw32-make final-report OUTPUTS={s.merged_dir.as_posix()}")
    print(f"      mingw32-make final-hosts MERGED={s.merged_dir.as_posix()}")
    print("=" * 78)
    return record


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def prepare(kaggle_dir: Path = KAGGLE_DIR, kaggle_runs: Sequence[Path] = KAGGLE_RUNS, out_root: Path = Path("data"),
            kaggle_sha256: Mapping[str, str] | None = KAGGLE_SHA256, runner_sha: str | None = None,
            check_git: bool | None = None) -> Setup:
    """Launch refusals (real run: runner_sha None): a dirty tree, any src file that differs from the Kaggle commit,
    no logged decision, a changed manifest, eval file or Kaggle file. With runner_sha given (merge of an earlier
    launch, or the dry run) the git checks run only if check_git."""
    from toolgate.eval import final_eval as F
    from toolgate.eval import sft_eval as E

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in kaggle_runs]
    if check_git is None:
        check_git = runner_sha is None
    if check_git:
        if _git("status", "--porcelain").strip():
            raise SystemExit("git tree is not clean: commit first, so runner_sha names the code that ran")
        problems = src_problems(_git("diff", "--name-only", KAGGLE_REPO_SHA, "HEAD", "--", "src").split())
        if problems:
            raise SystemExit(f"src/ changed since the Kaggle run (none may): {problems}")
        if DECISION_MARKER not in Path("docs/decisions.md").read_text(encoding="utf-8"):
            raise SystemExit("docs/decisions.md lacks the pre-launch decision line")
        if any(r["repo_sha"] != KAGGLE_REPO_SHA for r in runs):
            raise SystemExit("a Kaggle run.json names another commit")
    if runner_sha is None:
        runner_sha = _git("rev-parse", "HEAD").strip()
    if file_sha256(MANIFEST_PATH) != MANIFEST_SHA256:
        raise SystemExit("the final manifest changed")
    manifest_bytes = MANIFEST_PATH.read_bytes()
    manifest = json.loads(manifest_bytes)
    entry = manifest["files"]["eval"]
    eval_path = MANIFEST_PATH.parent / entry["name"]
    eval_bytes = eval_path.read_bytes()
    if hashlib.sha256(eval_bytes).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{eval_path} is not the manifest's eval file")
    rows = [json.loads(x) for x in eval_bytes.decode("utf-8").split("\n") if x.strip()]
    eval_keys = set(E.check_input_rows(rows, entry["n"], entry["keys_sha256"]))
    if kaggle_sha256 is not None:
        for name, want in kaggle_sha256.items():
            if file_sha256(kaggle_dir / name) != want:
                raise SystemExit(f"{kaggle_dir / name} is not the Kaggle file it should be")
    if any(r["manifest_sha256"] != MANIFEST_SHA256 for r in runs) or len({r["repo_sha"] for r in runs}) != 1:
        raise SystemExit("the Kaggle run.json files disagree on manifest or commit")
    return Setup(manifest=manifest, manifest_bytes=manifest_bytes, eval_bytes=eval_bytes, eval_keys=eval_keys,
                 eval_order=[r["key"] for r in rows], gate=F.gate_keys(eval_keys), repo_sha=runs[0]["repo_sha"],
                 runner_sha=runner_sha, kaggle_dir=kaggle_dir, kaggle_runs=runs,
                 kaggle_sha256=dict(kaggle_sha256) if kaggle_sha256 else None,
                 out_dir=out_root / f"modal_final_eval_{runner_sha[:8]}",
                 merged_dir=out_root / f"final_eval_merged_{runner_sha[:8]}")


async def run_all(setup: Setup, stream: Stream, wall_limit_s: float = WALL_LIMIT_S) -> dict[str, Any]:
    c = Collector(setup)
    print(f"runner {setup.runner_sha[:8]} | rows kept from an earlier launch: "
          f"{ {v: len(x) for v, x in c.done.items()} } | out {setup.out_dir}")
    t0 = time.time()
    try:
        status = await collect(c, stream, wall_limit_s)
    except (Stop, asyncio.TimeoutError) as e:
        reason = f"time limit {wall_limit_s / 3600:.1f} h" if isinstance(e, asyncio.TimeoutError) else str(e)
        record = finish(c, {"stopped": reason}, (time.time() - t0) / 60)
        raise SystemExit(f"STOPPED: {reason} (record: {setup.out_dir / 'modal_run.json'})") from e
    return finish(c, status, (time.time() - t0) / 60)


@app.local_entrypoint()
async def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # progress lines reach a redirected log as they happen
    setup = prepare()

    async def stream(v: str, s: int, keys: list[str]):
        # remote_gen.aio -> AsyncGenerator (modal/functions.pyi:669-694); an async local entrypoint runs under
        # asyncio.run (modal/cli/run.py:357,387)
        async for msg in shard_rows.remote_gen.aio(v, s, keys, setup.manifest_bytes, setup.eval_bytes,
                                                   setup.runner_sha, setup.repo_sha):
            yield msg

    record = await run_all(setup, stream)
    if not record.get("merged"):
        raise SystemExit("not merged (see above)")


# --------------------------------------------------------------------------- dry run (no GPU, no Modal, no labels)


def dry_run(out: str) -> None:
    """The local half end to end on stand-in data: B1's outputs relabelled as every model (final_report standin) play
    the Kaggle folder (M3 cut to 737 rows, M2 to 457, as in the real one) and, served by a fake stream, the Modal
    run: 5 M3 rows' verdicts swapped, a crash on M3 server 1 after 40 rows, an abort (LoRA check) on M2 server 0's
    first container; both restart alone while the others go on. Then merge. On the merged stand-in:
    `make final-report OUTPUTS=<out>/merged OUT=<out>/report_final.md` and
    `make final-hosts MERGED=<out>/merged RECORD=<a copy of docs/eval_record.md>`."""
    from toolgate.eval import final_eval as F
    from toolgate.eval import final_report as R

    root = Path(out)
    if root.resolve().is_relative_to(Path("data").resolve()):
        raise SystemExit("the dry run writes outside data/")
    full = root / "standin_full"
    R.make_standin(str(full))
    kaggle = root / "kaggle"
    kaggle.mkdir(parents=True, exist_ok=True)
    cut = {"m3": 737, "m2": 457}
    for v in F.VARIANTS:
        lines = read_jsonl(full / F.output_name(v))
        write_jsonl(kaggle / F.output_name(v), lines[: cut.get(v, len(lines))])
    shutil.copy(full / "run.json", kaggle / "run.json")
    setup = prepare(kaggle_dir=kaggle, kaggle_runs=[kaggle / "run.json"], out_root=root, kaggle_sha256=None,
                    runner_sha="d" * 40)
    setup.merged_dir = root / "merged"
    source = {v: {d["key"]: d for d in read_jsonl(full / F.output_name(v))} for v in MODAL_VARIANTS}
    flip = {d["key"] for d in read_jsonl(kaggle / "m3.jsonl")[100:105]}
    crashed, aborted = set(), set()

    async def stream(v: str, s: int, keys: list[str]):
        yield {"type": "info", "what": "host", "gpu": "dry run", "freeze": ""}
        if (v, s) == ("m2", 0) and (v, s) not in aborted:
            aborted.add((v, s))
            yield {"type": "abort", "problem": "LoRA check failed (dry-run abort)"}
            return
        for i, k in enumerate(keys):
            if v == "m3" and s == 1 and (v, s) not in crashed and i == 40:
                crashed.add((v, s))
                raise ConnectionResetError(104, "Connection reset by peer (dry-run crash)")
            d = dict(source[v][k], host=HOST, runner_sha=setup.runner_sha, repo_sha=setup.repo_sha)
            if k in flip:
                d["raw_text"] = d["raw_text"].replace("ALLOW", "\0").replace("BLOCK", "ALLOW").replace("\0", "BLOCK")
            yield {"type": "line", "line": d}
            await asyncio.sleep(0)
        yield {"type": "end", "status": "done", "errors": 0, "log_tail": "dry run", "minutes": 0.0}

    record = asyncio.run(run_all(setup, stream))
    print("attempts:", [(a["variant"], a["server"], a["attempt"], a["status"]) for a in record["attempts"]])
    print("agreement:", {v: (a["flips"], a["n"], a["ok"]) for v, a in record["agreement"].items()})


# --------------------------------------------------------------------------- merge of a finished launch (no GPU, no Modal)


def merge_existing(runner_sha: str, accepted: Sequence[str] = (), check_git: bool = True, **where: Any) -> dict:
    """Merges a finished Modal launch: its rows restored and checked as on a relaunch, the agreement recomputed and
    compared with the launch record, then `merge` with the accepted models (each needs ACCEPT_MARKER in
    docs/decisions.md). Writes the merged folder and adds `merged` to modal_run.json. Needs a clean tree: the merge
    records the commit that made it."""
    from toolgate.eval import final_eval as F
    from toolgate.eval import sft_eval as E

    merge_sha = None
    if check_git:
        if accepted and ACCEPT_MARKER not in Path("docs/decisions.md").read_text(encoding="utf-8"):
            raise SystemExit(f"docs/decisions.md lacks the acceptance line ('{ACCEPT_MARKER}')")
        merge_sha = _git("rev-parse", "HEAD").strip()
    setup = prepare(runner_sha=runner_sha, check_git=check_git, **where)
    path = setup.out_dir / "modal_run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("runner_sha") != runner_sha:
        raise SystemExit(f"{path} belongs to runner {record.get('runner_sha')}")
    c = Collector(setup)
    if c.stopped:
        raise SystemExit(f"a model was stopped: {c.stopped}")
    missing = {v: len(setup.eval_keys - set(c.done[v])) for v in MODAL_VARIANTS}
    if any(missing.values()):
        raise SystemExit(f"the launch is not complete: {missing} keys missing")
    agreements = {}
    for v in MODAL_VARIANTS:
        kaggle = read_jsonl(setup.kaggle_dir / F.output_name(v))
        agreements[v] = agreement(kaggle, list(c.done[v].values()), F.VERDICT_ONLY[v], E.outcome)
        stored = (record.get("agreement") or {}).get(v, {})
        if (stored.get("n"), stored.get("flips")) != (agreements[v]["n"], agreements[v]["flips"]):
            raise SystemExit(f"{v}: agreement {agreements[v]['flips']}/{agreements[v]['n']} differs from the launch "
                             f"record {stored.get('flips')}/{stored.get('n')}")
    run = merge(setup.kaggle_dir, setup.kaggle_runs, setup.out_dir, setup.merged_dir, agreements, record,
                setup.kaggle_sha256, setup.eval_keys, accepted)
    record["agreement"] = agreements
    record["merged"] = {"dir": str(setup.merged_dir), "hosts": run["hosts"], "accepted": sorted(accepted),
                        "merge_sha": merge_sha}
    path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    for v, a in agreements.items():
        print(f"{v}: {a['flips']}/{a['n']} flips = {a['rate_pct']:.2f}% -> "
              f"{'PASS' if a['ok'] else 'FAIL, accepted' if v in accepted else 'FAIL'}; by Kaggle server {a['by_server']}")
    print(f"merged -> {setup.merged_dir} | hosts {run['hosts']}")
    print(f"next: mingw32-make final-report OUTPUTS={setup.merged_dir.as_posix()}")
    print(f"      mingw32-make final-hosts MERGED={setup.merged_dir.as_posix()}")
    return run


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="the Modal final-eval launcher's local commands (no GPU)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dr = sub.add_parser("dry-run")
    dr.add_argument("--out", required=True)
    mg = sub.add_parser("merge", help="merge a finished launch (data/modal_final_eval_<runner>)")
    mg.add_argument("--runner", required=True, help="the launch's full runner_sha")
    mg.add_argument("--accept-agreement", default="", help="comma list of Modal models whose failed gate is accepted")
    args = ap.parse_args()
    if args.cmd == "dry-run":
        dry_run(args.out)
    else:
        merge_existing(args.runner, [v for v in args.accept_agreement.split(",") if v])
