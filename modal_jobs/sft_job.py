"""Modal job for SFT (train/sft.py): M1 or M1v on one L40S. Spec: plan.md §6.1, §6.3.

    .venv\\Scripts\\python -m modal run modal_jobs/sft_job.py --variant m1 [--smoke]     (or: mingw32-make train-sft)

Before anything is launched, the local entrypoint refuses a dirty git tree, checks the draw file against the
data/sft manifest, runs the preflight on every draw and prints the expected time and cost (train/sft.py plan_run). Then a CPU-only
function checks that the HF token in toolgate-hf has write access and, for a full run, that the target repo is free;
the GPU function starts only if both pass.
The Modal timeout is limit_factor x the expected job time; a callback stops training at limit_factor x the expected
training time. A smoke run (10 steps) saves to the volume only; a full run also pushes the adapter to a private HF repo.

Modal secrets (create once): `toolgate-hf` with HF_TOKEN (write), `toolgate-wandb` with WANDB_API_KEY.
"""

import json
import os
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
]
GPU = "L40S"  # configs/sft.yaml training.gpu; plan_run's metadata is checked against it before launch
CKPT = "/ckpt"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*TRAIN_PINS)
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("toolgate")  # last: local sources are mounted at start, not baked into a layer
)
# Small CPU image for the HF token check that runs before the GPU function.
hub_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*[p for p in TRAIN_PINS if p.startswith("huggingface_hub==")])
    .add_local_python_source("toolgate")
)
app = modal.App("toolgate-sft")
hf_secret = modal.Secret.from_name("toolgate-hf", required_keys=["HF_TOKEN"])
volume = modal.Volume.from_name("toolgate-ckpt", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    secrets=[hf_secret, modal.Secret.from_name("toolgate-wandb", required_keys=["WANDB_API_KEY"])],
    volumes={CKPT: volume},
    timeout=3600,  # replaced per call by the 2x limit (with_options)
)
def train(variant: str, data: bytes, meta: dict, smoke: bool) -> dict:
    from toolgate.train.sft import run

    try:
        return run(variant, data, meta, out_root=CKPT, smoke=smoke, hf_token=os.environ.get("HF_TOKEN"))
    finally:
        volume.commit()  # the adapter (or what was written before a failure) stays on the volume


@app.function(image=hub_image, secrets=[hf_secret], timeout=120)
def check_hf(repo_name: str | None) -> dict:
    """CPU only: does the HF token in toolgate-hf have write access (whoami role)? Full runs: is the target repo free?"""
    from toolgate.train.sft import hf_preflight

    return hf_preflight(os.environ["HF_TOKEN"], repo_name)


@app.local_entrypoint()
def main(variant: str = "m1", smoke: bool = False) -> None:
    from toolgate.train.sft import REPO_NAMES, format_estimate, plan_run

    data, meta = plan_run(variant, smoke)
    if meta["gpu"] != GPU:
        raise RuntimeError(f"configs/sft.yaml asks for {meta['gpu']}, this job runs on {GPU}")
    if [f"{k}=={v}" for k, v in meta["versions"].items()] != TRAIN_PINS:
        raise RuntimeError(f"local libraries {meta['versions']} differ from the image pins")
    p = meta["preflight_all"]
    print(f"{meta['run_name']}: git {meta['git_sha'][:8]}, {meta['data_file']} sha256 {meta['data_sha256'][:12]}, "
          f"preflight passed on {p['n']} draws (max {p['max_tokens']} tokens)")
    print("Expected:", format_estimate(meta["estimate"]))
    hf = check_hf.remote(None if smoke else REPO_NAMES[variant])  # before any GPU starts
    print(f"HF token: user {hf['user']}, role {hf['role']}" + (f", target {hf['repo_id']}" if hf["repo_id"] else ""))
    if hf["problems"]:
        raise RuntimeError(f"HF pre-flight failed, nothing launched on a GPU: {hf['problems']}")
    meta["hf"] = {"user": hf["user"], "role": hf["role"], "repo_id": hf["repo_id"]}
    result = train.with_options(timeout=meta["estimate"]["limit_total_s"]).remote(variant, data, meta, smoke)
    runs = Path("data/sft/runs")
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"{meta['run_name']}.json"
    out.write_text(json.dumps({"meta": meta, "result": result}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("steps", "train_loss", "train_s", "wandb_url", "repo_id")}, indent=1))
    print(f"-> {out}")
