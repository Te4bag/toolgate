"""Modal job for GRPO (train/grpo.py): M2, M3 or M4 on one L40S each. Spec: plan.md §6.2-6.3, docs/grpo_plan.md.

    .venv\\Scripts\\python -m modal run modal_jobs/grpo_job.py --variants m3 --smoke   (make train-grpo-smoke)
    .venv\\Scripts\\python -m modal run modal_jobs/grpo_job.py --variants m3,m4,m2         (mingw32-make train-grpo)
    .venv\\Scripts\\python -m modal run --detach modal_jobs/grpo_job.py --variants m3 --no-wait
                                                   (mingw32-make train-grpo DETACH=1: one detached app per variant)

Before anything is launched, the local entrypoint refuses a dirty git tree, checks the draw and val files against
data/grpo's manifest, renders every prompt and checks it against TRL's tokenisation, and prints the expected time and
cost per run (train/grpo.py plan_run). Full runs also need a finished smoke-run record (data/grpo/runs/m3-smoke-*.json)
without a collapse alarm (docs/grpo_plan.md). Then a CPU-only pre-flight per run checks the HF token (write access;
for a full run, a free target repo and no folder of the same run on toolgate-ckpt) and the W&B key on the pinned
host, downloads the pinned base and, for M3/M4,
the starting adapter (pinned commit, sha256 checked) into the toolgate-hf-cache volume. GPU functions start only if
every pre-flight passes; full runs start in parallel (one L40S each) and each is pushed when it finishes.
The Modal timeout is limit_factor x the expected job time; a callback stops training at limit_factor x the expected
training time. Smoke runs save to the volume only.

A run that stops early (collapse alarm, time limit) still writes run_config.json with its status, the step reached,
the reason and the last metrics; it is never pushed. push-grpo (--push-only) refuses such a run but still writes the
local record in data/grpo/runs. --no-wait (detached launches) starts the run and returns: Modal keeps only the last
triggered function of a detached local entrypoint alive (modal/cli/run.py:363-367), so each variant gets its own app,
and each finished run is pushed later with push-grpo.

Generation is transformers continuous batching inside TRL (no vLLM: decision 2026-12-05), so the image is the SFT image.
Modal secrets: `toolgate-hf` (HF_TOKEN, write), `toolgate-wandb` (WANDB_API_KEY, WANDB_ENTITY).
"""

import json
import os
import time
from pathlib import Path

import modal

# Must equal pyproject.toml [project.optional-dependencies] train (tests/test_grpo.py checks it): the SFT stack.
TRAIN_PINS = [
    "torch==2.15.0",
    "transformers==5.26.0",
    "trl==1.19.0",
    "peft==0.22.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "huggingface_hub==2.5.0",
    "wandb==0.31.3",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "numpy==2.5.5",
    "kernels==0.19.1",
]
GPU = "L40S"  # configs/grpo.yaml training.gpu
CKPT = "/ckpt"
HF_CACHE = "/hf-cache"
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "run_config.json", "push.json", "README.md"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*TRAIN_PINS)
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_CACHE": HF_CACHE,
          "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0"})
    .add_local_python_source("toolgate")
)
CPU_LIBS = ("huggingface_hub", "wandb", "safetensors", "numpy")
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*[p for p in TRAIN_PINS if p.split("==")[0] in CPU_LIBS])
    .env({"HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_python_source("toolgate")
)
app = modal.App("toolgate-grpo")
hf_secret = modal.Secret.from_name("toolgate-hf", required_keys=["HF_TOKEN"])
wandb_secret = modal.Secret.from_name("toolgate-wandb", required_keys=["WANDB_API_KEY"])
volume = modal.Volume.from_name("toolgate-ckpt", create_if_missing=True)
hf_cache = modal.Volume.from_name("toolgate-hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, secrets=[hf_secret, wandb_secret], volumes={CKPT: volume, HF_CACHE: hf_cache},
              timeout=3600)  # replaced per call by the limit_factor x limit (with_options)
def train(variant: str, data: bytes, val: bytes, meta: dict, smoke: bool, adapter_dir: str | None) -> dict:
    start = time.monotonic()
    hf_cache.reload()
    volume.reload()  # a checkpoint of the same run left by an interrupted container
    from toolgate.train.grpo import run

    try:
        result = run(variant, data, val, meta, out_root=CKPT, adapter_dir=adapter_dir, smoke=smoke,
                     commit=volume.commit)
        result["timings"]["function_s"] = round(time.monotonic() - start)
        return result
    finally:
        volume.commit()


@app.function(image=image, gpu=GPU, secrets=[hf_secret, wandb_secret], volumes={HF_CACHE: hf_cache}, timeout=3600)
def timing(data: bytes, val: bytes, meta: dict, adapter_dir: str | None) -> dict:
    """Timing run (M3 settings): generation benchmark, E correctness, two timed steps. Saves nothing."""
    hf_cache.reload()
    from toolgate.train.grpo import run_timing

    return run_timing(data, val, meta, adapter_dir)


@app.function(image=cpu_image, secrets=[hf_secret, wandb_secret], volumes={CKPT: volume, HF_CACHE: hf_cache},
              timeout=1800)
def preflight(meta: dict, repo_name: str | None, run_folder: str | None = None) -> dict:
    """CPU only, before any GPU: HF token, W&B, base snapshot, the starting adapter at its pinned commit and, for full
    runs (run_folder), no folder of the same run on the checkpoint volume."""
    os.environ["WANDB_BASE_URL"] = meta["wandb"]["base_url"]
    from huggingface_hub import snapshot_download

    from toolgate.eval.sft_eval import adapter_problems
    from toolgate.train.grpo import fetch_kernel, run_folder_problems
    from toolgate.train.sft import fetch_base, hf_preflight, wandb_preflight

    folder_problems = []
    if run_folder:
        volume.reload()
        folder_problems = run_folder_problems(CKPT, run_folder)
    hf = hf_preflight(os.environ["HF_TOKEN"], repo_name)
    hf["problems"] = folder_problems + hf["problems"]
    wb = wandb_preflight(meta["wandb"]["base_url"], os.environ.get("WANDB_ENTITY") or None)
    if hf["problems"] or wb["problems"]:
        return {"hf": hf, "wandb": wb, "base": None, "adapter_dir": None, "kernel": None,
                "problems": hf["problems"] + wb["problems"]}
    base, problems = fetch_base(meta, HF_CACHE, os.environ["HF_TOKEN"])
    kernel = None
    kcfg = meta["config"]["sampling"]["flash_kernel"]
    if kcfg["enabled"] or meta.get("timing"):  # option E: FlashAttention 2 for generation, pinned (grpo.yaml)
        kernel, kernel_problems = fetch_kernel(kcfg, HF_CACHE)
        problems += [f"flash kernel: {p}" for p in kernel_problems]
    adapter_dir = None
    if meta["start_adapter"]:
        a = meta["start_adapter"]
        adapter_dir = snapshot_download(a["repo"], revision=a["revision"], cache_dir=HF_CACHE,
                                        token=os.environ["HF_TOKEN"], allow_patterns=ADAPTER_FILES)
        problems += [f"start adapter: {p}" for p in
                     adapter_problems(adapter_dir, a, meta["base_model"], meta["base_revision"])]
    hf_cache.commit()
    return {"hf": hf, "wandb": wb, "base": base, "adapter_dir": adapter_dir, "kernel": kernel, "problems": problems}


@app.function(image=cpu_image, secrets=[hf_secret], volumes={CKPT: volume, HF_CACHE: hf_cache}, timeout=900)
def push_adapter(run_name: str) -> dict:
    """CPU only, online: check the run on the volume (finished, budget reached, no alarm, vLLM LoRA check) and upload
    it to the variant's private HF repo; push.json stays on the volume. A refused run returns its run config and the
    reasons instead of raising, so the launcher can record it."""
    volume.reload()
    from toolgate.train.grpo import push_saved

    try:
        return push_saved(f"{CKPT}/{run_name}", os.environ["HF_TOKEN"], HF_CACHE)
    finally:
        volume.commit()


def pins_match(versions: dict) -> bool:
    """Local library versions equal the image pins, in any order (TRAIN_LIBS and TRAIN_PINS list them differently)."""
    return sorted(f"{k}=={v}" for k, v in versions.items()) == sorted(TRAIN_PINS)


RUNS = Path("data/grpo/runs")


def _write_run(name: str, record: dict) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{name}.json"
    out.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    return out


def smoke_record() -> tuple[Path | None, str]:
    """The latest finished smoke-run record and why it does not clear full runs ("" if it does)."""
    found = sorted(RUNS.glob("m3-smoke-*.json"), key=lambda p: p.stat().st_mtime) if RUNS.is_dir() else []
    if not found:
        return None, "no smoke-run record in data/grpo/runs; run `mingw32-make train-grpo-smoke` first"
    rec = json.loads(found[-1].read_text(encoding="utf-8"))
    result = rec.get("result") or {}
    if result.get("alarms"):
        return found[-1], f"the smoke run stopped on a collapse alarm: {result['alarms']}"
    if result.get("steps") != result.get("planned_steps"):
        return found[-1], f"the smoke run did not finish ({result.get('steps')} of {result.get('planned_steps')} steps)"
    return found[-1], ""


def _print_preflight(name: str, pre: dict, meta: dict) -> None:
    hf, wb = pre["hf"], pre["wandb"]
    print(f"[{name}] HF: user {hf['user']}, role {hf['role']}" + (f", target {hf['repo_id']}" if hf["repo_id"] else ""))
    print(f"[{name}] W&B on {wb['base_url']}: viewer {wb['username']}, entity {wb['entity']!r} "
          f"-> project {meta['wandb']['project']!r}")
    if pre["base"]:
        print(f"[{name}] base cache: {len(pre['base']['files'])} files, chat template "
              f"{pre['base']['chat_template_sha256'][:12]} (= local)")
    if pre.get("kernel"):
        k = pre["kernel"]
        print(f"[{name}] flash kernel {k['id']} (version {k['version']}, archs {k['archs']}): pinned commit checked")
    if pre["adapter_dir"]:
        a = meta["start_adapter"]
        print(f"[{name}] start adapter {a['repo']} @ {a['revision'][:8]} sha256 {a['adapter_sha256'][:12]}: checked")


@app.local_entrypoint()
def main(variants: str = "m3", smoke: bool = False, push_only: str = "", timing_run: bool = False,
         no_wait: bool = False) -> None:
    from toolgate.train.grpo import _git, format_estimate, plan_run

    if no_wait and (smoke or timing_run or push_only):
        raise RuntimeError("--no-wait is for full runs only: smoke and timing records are written by this process")
    if push_only:
        if _git("status", "--porcelain"):
            raise RuntimeError("git tree is not clean; commit first so the push records its code")
        pushed = push_adapter.remote(push_only)
        out = _write_run(push_only, {**pushed["run_config"], "push": pushed["push"],
                                     "push_refused": pushed["refused"], "push_git_sha": _git("rev-parse", "HEAD")})
        if pushed["refused"]:
            raise RuntimeError(f"not pushed (local record written to {out}): {pushed['refused']}")
        print(json.dumps(pushed["push"], indent=1))
        print(f"-> {out}")
        return

    if timing_run:  # M3 settings; never pushed, never counted as a smoke run
        data, val, meta = plan_run("m3", smoke=False, timing=True)
        if not pins_match(meta["versions"]):
            raise RuntimeError(f"local libraries {meta['versions']} differ from the image pins")
        pre = preflight.remote(meta, None)
        _print_preflight(meta["run_name"], pre, meta)
        if pre["problems"]:
            raise RuntimeError(f"pre-flight failed, nothing launched on a GPU: {pre['problems']}")
        result = timing.remote(data, val, meta, pre["adapter_dir"])
        out = _write_run(meta["run_name"], {"meta": meta, "preflight": pre, "timing": result})
        shown = ("benchmark", "split", "train_s", "kernel", "attn_problems")
        print(json.dumps({k: result[k] for k in shown}, indent=1))
        print("E correctness:", json.dumps({k: v for k, v in result["e_correctness"].items() if k != "verdicts"}))
        print(f"-> {out}")
        return

    names = [v.strip() for v in variants.split(",") if v.strip()]
    if smoke and names != ["m3"]:
        raise RuntimeError("the smoke run is M3 only (docs/grpo_plan.md decision 5)")
    if not smoke:
        rec, why = smoke_record()
        if why:
            raise RuntimeError(f"full runs need a clean smoke run: {why}")
        print(f"smoke run record: {rec}")

    planned = {}
    for v in names:
        data, val, meta = plan_run(v, smoke)
        if meta["config"]["training"]["gpu"] != GPU:
            raise RuntimeError(f"configs/grpo.yaml asks for {meta['config']['training']['gpu']}, "
                               f"this job runs on {GPU}")
        if not pins_match(meta["versions"]):
            raise RuntimeError(f"local libraries {meta['versions']} differ from the image pins")
        print(f"{meta['run_name']}: git {meta['git_sha'][:8]}, draws {meta['data_sha256'][:12]}, start "
              f"{meta['start'] or 'base + new LoRA'}, mode {meta['mode']}, prompts checked (max "
              f"{meta['prompt_tokens']['max']} tokens)")
        print("Expected:", format_estimate(meta["estimate"]))
        planned[v] = (data, val, meta)

    pres = {}
    for v, (_, _, meta) in planned.items():  # CPU pre-flights, one per run; no GPU has started
        pre = preflight.remote(meta, None if smoke else meta["repo_name"], None if smoke else meta["run_name"])
        _print_preflight(meta["run_name"], pre, meta)
        if pre["problems"]:
            raise RuntimeError(f"[{meta['run_name']}] pre-flight failed, nothing launched on a GPU: {pre['problems']}")
        meta["hf"] = {k: pre["hf"][k] for k in ("user", "role", "repo_id")}
        meta["wandb"] = {**meta["wandb"], "entity": pre["wandb"]["entity"]}
        pres[v] = pre

    calls, started = {}, {}
    for v, (data, val, meta) in planned.items():  # all GPU runs start together (one L40S each)
        fn = train.with_options(timeout=meta["estimate"]["limit_total_s"])
        calls[v] = fn.spawn(v, data, val, meta, smoke, pres[v]["adapter_dir"])
        started[v] = time.monotonic()
        print(f"[{meta['run_name']}] started (call {calls[v].object_id})")
    if no_wait:
        print(f"Not waiting (app {app.app_id}). Follow with `modal app logs {app.app_id}`. When a run has finished "
              "or stopped, record it (and push it if it finished) with:")
        for _, _, meta in planned.values():
            print(f"  mingw32-make push-grpo RUN={meta['run_name']}")
        return

    failures = {}
    for v, call in calls.items():
        _, _, meta = planned[v]
        try:
            result = call.get()
        except Exception as e:  # one failed run does not stop the others
            failures[v] = repr(e)[:500]
            _write_run(meta["run_name"], {"meta": meta, "preflight": pres[v], "error": failures[v]})
            print(f"[{meta['run_name']}] FAILED: {failures[v]}")
            continue
        result["timings"]["remote_wall_s"] = round(time.monotonic() - started[v])
        record = {"meta": meta, "preflight": pres[v], "result": result}
        out = _write_run(meta["run_name"], record)
        first = result.get("first_step") or {}
        print(f"[{meta['run_name']}] {result.get('status')}: steps {result['steps']}/{result['planned_steps']}, alarms "
              f"{result['alarms'] or 'none'}, {result['s_per_step']} s/step "
              f"(expected {meta['estimate']['s_per_step']}), "
              f"first step: median {first.get('median_tokens')} tokens, FAIL share {first.get('fail_share')}, "
              f"W&B {result['wandb_url']}")
        if not smoke and result.get("status") == "finished":
            pushed = push_adapter.remote(meta["run_name"])
            result["repo_id"] = pushed["push"]["repo_id"]
            out = _write_run(meta["run_name"], {**record, "push": pushed["push"]})
        print(f"-> {out}")
    if failures:
        raise RuntimeError(f"runs failed: {failures}")
