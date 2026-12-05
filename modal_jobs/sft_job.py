"""Modal job for SFT (train/sft.py): M1 or M1v on one L40S. Spec: plan.md §6.1, §6.3.

    .venv\\Scripts\\python -m modal run modal_jobs/sft_job.py --variant m1 [--smoke]     (or: mingw32-make train-sft)

Before anything is launched, the local entrypoint refuses a dirty git tree, checks the draw file against the
data/sft manifest, runs the preflight on every draw and prints the expected time and cost (train/sft.py plan_run). Then a CPU-only
pre-flight checks the HF token (write access; for a full run, a free target repo) and the W&B key on the pinned
host (viewer, entity), and downloads the pinned base into the toolgate-hf-cache volume; the GPU function starts only
if all pass, and loads the base from that volume with downloads off.
The Modal timeout is limit_factor x the expected job time; a callback stops training at limit_factor x the expected
training time. A smoke run (10 steps) saves to the volume only; a full run also pushes the adapter to a private HF repo.

Modal secrets (create once): `toolgate-hf` with HF_TOKEN (write), `toolgate-wandb` with WANDB_API_KEY and
WANDB_ENTITY.
"""

import json
import os
import time
from pathlib import Path

import modal

# Must equal pyproject.toml [project.optional-dependencies] train (tests/test_sft.py checks it).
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
GPU = "L40S"  # configs/sft.yaml training.gpu; plan_run's metadata is checked against it before launch
CKPT = "/ckpt"
HF_CACHE = "/hf-cache"  # base snapshot, downloaded once by the CPU pre-flight

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*TRAIN_PINS)
    # Base model from the cache volume only: a missing file fails at once instead of downloading on the GPU.
    # USE_HUB_KERNELS=0: no Hub kernels even if something asks (load_base also passes use_kernels=False).
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_CACHE": HF_CACHE,
          "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0"})
    .add_local_python_source("toolgate")  # last: local sources are mounted at start, not baked into a layer
)
# Small CPU image (online) for the pre-flight (HF token, W&B viewer, base download) before the GPU function, and for
# the adapter push after it. safetensors reads tensor names with framework="numpy" (no torch); it imports numpy.
CPU_LIBS = ("huggingface_hub", "wandb", "safetensors", "numpy")
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*[p for p in TRAIN_PINS if p.split("==")[0] in CPU_LIBS])
    .env({"HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_python_source("toolgate")
)
app = modal.App("toolgate-sft")
hf_secret = modal.Secret.from_name("toolgate-hf", required_keys=["HF_TOKEN"])
wandb_secret = modal.Secret.from_name("toolgate-wandb", required_keys=["WANDB_API_KEY"])  # + WANDB_ENTITY
volume = modal.Volume.from_name("toolgate-ckpt", create_if_missing=True)
hf_cache = modal.Volume.from_name("toolgate-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    secrets=[hf_secret, wandb_secret],
    volumes={CKPT: volume, HF_CACHE: hf_cache},
    timeout=3600,  # replaced per call by the 2x limit (with_options)
)
def train(variant: str, data: bytes, meta: dict, smoke: bool) -> dict:
    start = time.monotonic()
    hf_cache.reload()  # the snapshot the pre-flight just committed
    from toolgate.train.sft import run

    try:
        result = run(variant, data, meta, out_root=CKPT, smoke=smoke)
        result["timings"]["function_s"] = round(time.monotonic() - start)
        return result
    finally:
        volume.commit()  # the adapter (or what was written before a failure) stays on the volume


@app.function(image=cpu_image, secrets=[hf_secret, wandb_secret], volumes={HF_CACHE: hf_cache}, timeout=1800)
def preflight(meta: dict, repo_name: str | None) -> dict:
    """CPU only, before any GPU: HF token write access (+ free target repo on full runs); W&B viewer on the pinned
    host and the entity; base snapshot downloaded into the cache volume and checked against the local tokenizer."""
    os.environ["WANDB_BASE_URL"] = meta["wandb"]["base_url"]
    from toolgate.train.sft import fetch_base, hf_preflight, wandb_preflight

    hf = hf_preflight(os.environ["HF_TOKEN"], repo_name)
    wb = wandb_preflight(meta["wandb"]["base_url"], os.environ.get("WANDB_ENTITY") or None)
    if hf["problems"] or wb["problems"]:
        return {"hf": hf, "wandb": wb, "base": None, "problems": hf["problems"] + wb["problems"]}
    base, problems = fetch_base(meta, HF_CACHE, os.environ["HF_TOKEN"])
    hf_cache.commit()
    return {"hf": hf, "wandb": wb, "base": base, "problems": problems}


@app.function(image=cpu_image, secrets=[hf_secret], volumes={CKPT: volume, HF_CACHE: hf_cache}, timeout=900)
def push_adapter(run_name: str) -> dict:
    """CPU only, online: check the saved full-run adapter folder on the volume (files, not smoke, vLLM LoRA check)
    and upload it to the variant's private HF repo; push.json (repo, adapter sha256) stays on the volume."""
    volume.reload()  # the folder the GPU function just committed
    from toolgate.train.sft import push_saved

    try:
        return push_saved(f"{CKPT}/{run_name}", os.environ["HF_TOKEN"], HF_CACHE)
    finally:
        volume.commit()


def _write_run(name: str, record: dict) -> Path:
    runs = Path("data/sft/runs")
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"{name}.json"
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return out


@app.local_entrypoint()
def main(variant: str = "m1", smoke: bool = False, push_only: str = "") -> None:
    from toolgate.train.sft import REPO_NAMES, _git, format_estimate, plan_run

    if push_only:  # a finished full run already on the volume: upload only, no GPU
        if _git("status", "--porcelain"):
            raise RuntimeError("git tree is not clean; commit first so the push records its code")
        pushed = push_adapter.remote(push_only)
        out = _write_run(push_only, {**pushed["run_config"], "push": pushed["push"],
                                     "push_git_sha": _git("rev-parse", "HEAD")})
        print(json.dumps(pushed["push"], indent=1))
        print(f"-> {out}")
        return

    data, meta = plan_run(variant, smoke)
    if meta["gpu"] != GPU:
        raise RuntimeError(f"configs/sft.yaml asks for {meta['gpu']}, this job runs on {GPU}")
    if sorted(f"{k}=={v}" for k, v in meta["versions"].items()) != sorted(TRAIN_PINS):  # order-free
        raise RuntimeError(f"local libraries {meta['versions']} differ from the image pins")
    p = meta["preflight_all"]
    print(f"{meta['run_name']}: git {meta['git_sha'][:8]}, {meta['data_file']} sha256 {meta['data_sha256'][:12]}, "
          f"preflight passed on {p['n']} draws (max {p['max_tokens']} tokens)")
    print("Expected:", format_estimate(meta["estimate"]))

    mark = time.monotonic()
    pre = preflight.remote(meta, None if smoke else REPO_NAMES[variant])  # CPU; no GPU has started
    pre_s = round(time.monotonic() - mark)
    hf, wb = pre["hf"], pre["wandb"]
    print(f"HF token: user {hf['user']}, role {hf['role']}" + (f", target {hf['repo_id']}" if hf["repo_id"] else ""))
    print(f"W&B on {wb['base_url']}: viewer {wb['username']}, default entity {wb['default_entity']!r}, "
          f"teams {wb['teams']}")
    info = wb["entity_info"]
    print(f"W&B entity from {wb['entity_source']}: {wb['entity']!r}; " + (
        "does not exist" if info is None else
        f"is_team {info['is_team']}, type {info['entity_type']}, members {info['members']}, "
        f"default_access {info['default_access']}") + f" -> wandb.init(entity={wb['entity']!r}, "
        f"project={meta['wandb']['project']!r})")
    if pre["base"]:
        b = pre["base"]
        print(f"Base cache: {len(b['files'])} files, {sum(b['files'].values()) / 1e9:.2f} GB, "
              f"chat template {b['chat_template_sha256'][:12]} (= local), download {b['download_s']} s; "
              f"pre-flight {pre_s} s")
    if pre["problems"]:
        raise RuntimeError(f"pre-flight failed, nothing launched on a GPU: {pre['problems']}")
    meta["hf"] = {"user": hf["user"], "role": hf["role"], "repo_id": hf["repo_id"]}
    meta["wandb"] = {**meta["wandb"], "entity": wb["entity"]}

    mark = time.monotonic()
    result = train.with_options(timeout=meta["estimate"]["limit_total_s"]).remote(variant, data, meta, smoke)
    result["timings"]["remote_wall_s"] = round(time.monotonic() - mark)  # queue + cold start + function
    result["timings"]["preflight_wall_s"] = pre_s
    record = {"meta": meta, "preflight": pre, "result": result}
    out = _write_run(meta["run_name"], record)  # written before the push, so a failed push keeps the record
    if not smoke:
        pushed = push_adapter.remote(meta["run_name"])
        result["repo_id"] = pushed["push"]["repo_id"]
        out = _write_run(meta["run_name"], {**record, "push": pushed["push"]})
    print(json.dumps({k: result[k] for k in ("steps", "train_loss", "train_s", "wandb_url", "wandb", "model_load",
                                             "repo_id", "timings")}, indent=1))
    print(f"-> {out}")
