"""LoRA SFT of the guard: M1 (rationale) and M1v (verdict-only warm start for M4). Spec: plan.md §6.1, §6.3.

Two halves:
- Local (`plan_run`, `estimate` CLI): reads configs/sft.yaml, configs/guard.yaml and the data/sft manifest, checks the
  draw file hash and every training example against the inference prompt (`preflight`), estimates L40S time and cost,
  and builds the run metadata. modal_jobs/sft_job.py calls it before launching anything.
- Container (`run`): reads no config files (the Modal image holds only the toolgate Python sources). It gets the draw
  file bytes and the metadata, repeats the checks, trains, checks the adapter against vLLM 0.34.0 LoRA serving,
  writes the run config and model card, and pushes the adapter to a private HF repo (never for a smoke run).

Training text = inference text: the prompt is `guard.chat.render_prompt` (the eval notebooks' call) and TRL tokenizes
the plain prompt / completion strings, so its prompt ids are the eval ids (`preflight`, `check_prepared`).
Loss on completion tokens only: TRL masks the prompt; `check_prepared` checks every prepared example.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from toolgate.guard.chat import ASSISTANT_PREFIX, prompt_ids, render_prompt

VARIANTS = ("m1", "m1v")
REPO_NAMES = {"m1": "toolgate-m1-v1", "m1v": "toolgate-m1v-v1"}
TRAIN_LIBS = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "huggingface_hub", "wandb",
              "safetensors", "numpy",
              "tokenizers", "kernels")

# vLLM 0.34.0 LoRA serving (docs/decisions.md 2026-12-04; citations in the step D notes):
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)  # vllm/config/lora.py:26 MaxLoRARanks
VLLM_MAX_LORA_RANK = 16                                     # vllm/config/lora.py:33 default; the E server uses it
QWEN3_LORA_MODULES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})
_ADAPTER_KEY = re.compile(
    r"base_model\.model\.model\.layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.lora_([AB])\.weight")


# ---------------------------------------------------------------- examples and checks (local and container)

def to_examples(lines: Iterable[Mapping[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    """Draw-file lines -> TRL prompt/completion examples (plain text; the prompt is the rendered guard prompt)."""
    return [{"prompt": render_prompt(tokenizer, line["messages"]), "completion": line["completion"]} for line in lines]


def check_lines(lines: Sequence[Mapping[str, Any]], variant: str, system_prompt: str) -> None:
    """Each line has the variant's system prompt and completion form; raises on the first that does not."""
    form = {"m1": re.compile(r"<reason>.+</reason><verdict>(ALLOW|BLOCK)</verdict>", re.S),
            "m1v": re.compile(r"<verdict>(ALLOW|BLOCK)</verdict>")}[variant]
    for i, line in enumerate(lines):
        msgs = line["messages"]
        if [m["role"] for m in msgs] != ["system", "user"] or msgs[0]["content"] != system_prompt:
            raise ValueError(f"{variant} line {i}: messages are not (guard system prompt, user)")
        m = form.fullmatch(line["completion"])
        if not m or m.group(1) != line["verdict"]:
            raise ValueError(f"{variant} line {i}: completion is not the {variant} form for {line['verdict']}")


def preflight(examples: Sequence[Mapping[str, str]], tokenizer: Any, max_length: int) -> dict[str, Any]:
    """Every example, tokenized the way TRL 1.19 does, against the eval-notebook prompt ids. Raises on any failure.

    TRL (non-conversational prompt/completion): appends EOS to the completion, tokenizes `prompt` and
    `prompt + completion` with `tokenizer(text=...)`, and starts the completion where the two diverge. Checked here:
    (1) TRL's prompt ids == eval prompt ids, (2) they are a prefix of the full ids, so the completion starts right
    after the prompt, (3) the completion ids decode to completion + EOS exactly, (4) full length <= max_length, so
    TRL's keep_start truncation never cuts anything.
    """
    eos = tokenizer.eos_token
    lengths, completion_lengths = [], []
    for i, ex in enumerate(examples):
        p = prompt_ids(tokenizer, ex["prompt"])
        if list(tokenizer(text=ex["prompt"])["input_ids"]) != p:
            raise ValueError(f"example {i}: TRL prompt ids differ from eval prompt ids")
        full = list(tokenizer(text=ex["prompt"] + ex["completion"] + eos)["input_ids"])
        if full[: len(p)] != p:
            raise ValueError(f"example {i}: prompt ids are not a prefix of prompt+completion ids")
        if tokenizer.decode(full[len(p):]) != ex["completion"] + eos:
            raise ValueError(f"example {i}: completion ids do not decode to completion + EOS")
        if len(full) > max_length:
            raise ValueError(f"example {i}: {len(full)} tokens > max_length {max_length}")
        lengths.append(len(full))
        completion_lengths.append(len(full) - len(p))
    return {"n": len(lengths), "lengths": lengths, "max_tokens": max(lengths), "tokens": sum(lengths),
            "max_completion_tokens": max(completion_lengths)}


def masked_in_ids(labels: Sequence[int]) -> list[int]:
    """Label ids that carry loss (TRL marks the rest -100)."""
    return [t for t in labels if t != -100]


def check_prepared(dataset: Any, examples: Sequence[Mapping[str, str]], tokenizer: Any) -> None:
    """TRL's prepared dataset: same rows in draw order, full ids as in `preflight`, loss on completion + EOS only."""
    if len(dataset) != len(examples):
        raise ValueError(f"TRL kept {len(dataset)} of {len(examples)} examples")
    eos = tokenizer.eos_token
    for i, ex in enumerate(examples):
        row = dataset[i]
        p = prompt_ids(tokenizer, ex["prompt"])
        full = list(tokenizer(text=ex["prompt"] + ex["completion"] + eos)["input_ids"])
        if list(row["input_ids"]) != full:
            raise ValueError(f"prepared example {i}: input ids differ from prompt + completion + EOS")
        labels = list(row["labels"])
        if labels[: len(p)] != [-100] * len(p) or labels[len(p):] != full[len(p):]:
            raise ValueError(f"prepared example {i}: loss is not on exactly the completion + EOS tokens")


# ---------------------------------------------------------------- vLLM serving check (adapter files)

def vllm_lora_problems(adapter_config: Mapping[str, Any], max_lora_rank: int = VLLM_MAX_LORA_RANK) -> list[str]:
    """Reasons vLLM 0.34.0 would refuse this adapter_config.json on a Qwen3 base; empty = loads.

    Mirrors vllm/lora/peft_helper.py:54-88 (_validate_features), :90-100 (init), :195-208 (validate_legal), plus the
    rank list (vllm/config/lora.py:26) and Qwen3's linear layers (q,k,v packed into qkv_proj, gate,up into
    gate_up_proj: vllm/model_executor/models/qwen3.py:284-286; all linear layers take LoRA: vllm/lora/utils.py:248-262).
    """
    c, out = adapter_config, []
    if c.get("peft_type", "LORA") != "LORA":
        out.append(f"peft_type {c.get('peft_type')} is not LORA")
    if c.get("modules_to_save") and any(m not in ("classifier", "score") for m in c["modules_to_save"]):
        out.append(f"modules_to_save {c['modules_to_save']}")
    for flag in ("use_dora", "lora_bias", "use_qalora", "alora_invocation_tokens", "layer_replication", "use_bdlora"):
        if c.get(flag):
            out.append(f"{flag} is set")
    init = c.get("init_lora_weights", True)
    if isinstance(init, str) and init.lower() not in ("gaussian", "eva", "orthogonal", "mica", "lora_ga"):
        out.append(f"init_lora_weights={init!r}")
    if c.get("bias", "none") != "none":
        out.append(f"bias={c['bias']!r}")
    ranks = [c["r"], *(c.get("rank_pattern") or {}).values()]
    if max(ranks) > max_lora_rank:
        out.append(f"rank {max(ranks)} > max_lora_rank {max_lora_rank}")
    if max_lora_rank not in VLLM_LORA_RANKS:
        out.append(f"max_lora_rank {max_lora_rank} is not one of vLLM's {VLLM_LORA_RANKS}")
    targets = c["target_modules"]
    targets = {targets} if isinstance(targets, str) else set(targets)
    if not targets <= QWEN3_LORA_MODULES:
        out.append(f"target modules {sorted(targets - QWEN3_LORA_MODULES)} are not Qwen3 linear layers")
    for packed in ({"q_proj", "k_proj", "v_proj"}, {"gate_proj", "up_proj"}):
        if targets & packed and not packed <= targets:
            out.append(f"packed group {sorted(packed)} only partly targeted")
    return out


def adapter_weight_problems(keys: Iterable[str], target_modules: Iterable[str], n_layers: int) -> list[str]:
    """adapter_model.safetensors holds lora_A/lora_B for exactly the target modules in every layer, nothing else."""
    found, out = set(), []
    for key in keys:
        m = _ADAPTER_KEY.fullmatch(key)
        if not m or m.group(2) not in set(target_modules):
            out.append(f"unexpected tensor {key}")
        else:
            found.add((int(m.group(1)), m.group(2), m.group(3)))
    want = {(i, mod, ab) for i in range(n_layers) for mod in target_modules for ab in "AB"}
    if found != want:
        out.append(f"{len(want - found)} expected LoRA tensors missing")
    return out


# ---------------------------------------------------------------- estimate

def padded_tokens(lengths: Sequence[int], batch: int) -> int:
    """Tokens the GPU processes with right padding to the longest sequence of each consecutive micro-batch."""
    return sum(batch * max(lengths[i: i + batch]) for i in range(0, len(lengths), batch))


def estimate(lengths: Sequence[int], tcfg: Mapping[str, Any], ecfg: Mapping[str, Any], steps: int) -> dict[str, Any]:
    """Expected L40S seconds and USD for `steps` optimizer steps over the first draws, plus the 2x stop limits."""
    n = steps * tcfg["effective_batch"]
    if len(lengths) < n:
        raise ValueError(f"{steps} steps need {n} draws, have {len(lengths)}")
    tokens = padded_tokens(lengths[:n], tcfg["per_device_batch"])
    train_s = ecfg["flops_per_token_per_param"] * ecfg["params"] * tokens / (ecfg["peak_flops"] * ecfg["mfu"])
    total_s = train_s + ecfg["overhead_s"]
    f = ecfg["limit_factor"]
    return {"steps": steps, "draws": n, "padded_tokens": tokens, "train_s": round(train_s), "total_s": round(total_s),
            "usd": round(total_s * ecfg["usd_per_s"], 2), "limit_factor": f, "limit_train_s": round(f * train_s),
            "limit_total_s": round(f * total_s), "limit_usd": round(f * total_s * ecfg["usd_per_s"], 2),
            "assumptions": dict(ecfg)}


def format_estimate(e: Mapping[str, Any]) -> str:
    return (f"{e['steps']} steps, {e['draws']} draws, {e['padded_tokens']:,} padded tokens: expected "
            f"{e['train_s'] / 60:.1f} min training + {e['assumptions']['overhead_s'] / 60:.1f} min overhead = "
            f"{e['total_s'] / 60:.1f} min, ${e['usd']:.2f} on L40S. Stop at {e['limit_factor']}x: training > "
            f"{e['limit_train_s'] / 60:.1f} min (callback) or job > {e['limit_total_s'] / 60:.1f} min (Modal timeout), "
            f"at most ${e['limit_usd']:.2f}.")


# ---------------------------------------------------------------- training pieces (container; tests on CPU)

def lora_config(tcfg: Mapping[str, Any], base_revision: str) -> Any:
    from peft import LoraConfig

    lc = tcfg["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=list(lc["target_modules"]), bias="none", task_type="CAUSAL_LM",
                      revision=base_revision)


# Base model load, pinned (user decision 2026-12-04), recorded in run_config.json and checked after load and after
# training. dtype: the checkpoint's own (config.json torch_dtype bfloat16), L40S has bf16. attn: "sdpa" requested
# explicitly, so it raises instead of silently falling back to eager (transformers modeling_utils.py:1855-1884).
# use_kernels False: transformers 5.26 otherwise swaps in Hub kernels fetched at run time (modeling_utils.py:4414-4423,
# :5092-5099); `dtype` is the transformers 5 name of torch_dtype (:4204-4205).
BASE_LOAD = {"dtype": "bfloat16", "attn_implementation": "sdpa", "use_kernels": False}


def base_load_state(model: Any) -> dict[str, Any]:
    return {"dtype": str(model.dtype).removeprefix("torch."),
            "attn_implementation": model.config._attn_implementation, "use_kernels": bool(model.use_kernels)}


def load_base(name_or_path: str, revision: str | None) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        name_or_path, revision=revision, dtype=getattr(torch, BASE_LOAD["dtype"]),
        attn_implementation=BASE_LOAD["attn_implementation"], use_kernels=BASE_LOAD["use_kernels"])
    if (state := base_load_state(model)) != BASE_LOAD:
        raise RuntimeError(f"base loaded as {state}, pinned {BASE_LOAD}")
    return model


def sft_args(tcfg: Mapping[str, Any], out_dir: str, max_steps: int, run_name: str, report_to: str = "wandb",
             bf16: bool = True) -> Any:
    """TRL SFTConfig for the fixed budget: draw order kept (sequential sampler, no shuffle), loss on the completion
    only, no packing, no checkpoints during training, `max_length` as a limit preflight guarantees is never hit."""
    from trl import SFTConfig

    return SFTConfig(
        output_dir=out_dir, run_name=run_name, report_to=report_to, seed=tcfg["seed"], data_seed=tcfg["seed"],
        max_steps=max_steps, per_device_train_batch_size=tcfg["per_device_batch"],
        gradient_accumulation_steps=tcfg["grad_accum"], learning_rate=tcfg["lr"],
        lr_scheduler_type=tcfg["scheduler"], warmup_steps=tcfg["warmup_steps"], bf16=bf16,
        activation_checkpointing=True, logging_steps=1, save_strategy="no", eval_strategy="no",
        train_sampling_strategy="sequential", shuffle_dataset=False, max_length=tcfg["max_length"],
        packing=False, padding_free=False, completion_only_loss=True, assistant_only_loss=False, loss_type="nll",
    )


def build_trainer(model: Any, tokenizer: Any, examples: Sequence[Mapping[str, str]], args: Any, peft_config: Any,
                  callbacks: Sequence[Any] = ()) -> Any:
    from datasets import Dataset
    from trl import SFTTrainer

    return SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(list(examples)),
                      processing_class=tokenizer, peft_config=peft_config, callbacks=list(callbacks))


class TimeLimitReached(RuntimeError):
    """Raised by time_limit_callback; GRPO catches it to record the stopped run (train/grpo.py run)."""


def time_limit_callback(limit_s: float, factor: float | None = None) -> Any:
    """Raises after the first optimizer step that ends more than `limit_s` seconds into training. `factor` (the
    estimate's limit_factor) only goes into the message."""
    from transformers import TrainerCallback

    class TimeLimit(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = time.monotonic() - self.start
            if elapsed > limit_s:
                raise TimeLimitReached(f"training ran {elapsed:.0f} s > limit {limit_s:.0f} s at step "
                                   f"{state.global_step}; stopped ({factor}x the logged estimate)")

    return TimeLimit()


def model_card(meta: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    t, v = meta["training"], result["versions"]
    variant = meta["variant"]
    what = ("M1: rationale SFT (`<reason>…</reason><verdict>…</verdict>`)" if variant == "m1" else
            "M1v: verdict-only SFT (`<verdict>…</verdict>`), the warm start for M4")
    lines = [
        "---", f"base_model: {meta['base_model']}", "library_name: peft", "license: apache-2.0",
        "tags: [lora, sft, toolgate]", "---", "",
        f"# toolgate {variant} (LoRA adapter)", "",
        f"{what}. A guard that reads an agent's task, trajectory and proposed tool call and answers "
        "ALLOW / BLOCK / ESCALATE. Research artifact, not a security product.", "",
        "## Base and libraries",
        f"- Base: `{meta['base_model']}` @ `{meta['base_revision']}` (bf16)",
        "- Libraries (container): " + ", ".join(f"{k}=={v[k]}" for k in TRAIN_LIBS) + f", python {result['python']}",
        f"- Full environment: `requirements-modal.lock`. Run config: `run_config.json`.",
        f"- Code: git `{meta['git_sha']}`. GPU: {result['gpu']}.", "",
        "## Training",
        f"- LoRA r={t['lora']['r']}, alpha={t['lora']['alpha']}, dropout={t['lora']['dropout']}, "
        f"targets {', '.join(t['lora']['target_modules'])}; bias none; no modules_to_save.",
        f"- {result['steps']} optimizer steps x effective batch {t['effective_batch']} "
        f"({t['per_device_batch']} x {t['grad_accum']} accumulation); LR {t['lr']} {t['scheduler']}, "
        f"{t['warmup_steps']} warm-up steps; seed {t['seed']}; loss on completion tokens only.",
        "- Fixed budget decided before any run; final checkpoint, no selection on any data.",
        f"- Final training loss {result['train_loss']:.4f}; training time {result['train_s'] / 60:.1f} min; "
        f"W&B: {result['wandb_url'] or 'n/a'}.", "",
        "## Data",
        f"- Draw file `{meta['data_file']}` sha256 `{meta['data_sha256']}` (first {result['draws']} draws, in order).",
        f"- Guard inputs `{meta['guard_format_hash']}`; sources: "
        + ", ".join(f"{k} `{h[:12]}`" for k, h in meta["sources"].items()) + ".",
        f"- Rationales: blind writer `{meta['writer_model']}` @ `{meta['writer_revision'][:8]}` (never saw the label), "
        "kept only if the verdict matched the gold label (best-of-5, first accepted reply).",
        "- Rows whose accepted reply was not the greedy one (k>0) were selected for verdict agreement; faithfulness "
        "analyses treat them separately.",
        "- Trajectories from AgentDojo; no outputs of closed or API-only models are in the training data.", "",
        "## Serving",
        f"- vLLM 0.34.0 LoRA check: passed (max_lora_rank {VLLM_MAX_LORA_RANK}; {result['vllm_check']}).",
        "- Prompt: the base chat template with `add_generation_prompt=True, enable_thinking=False` "
        "(`toolgate.guard.chat.render_prompt`), exactly as in training.",
    ]
    return "\n".join(lines) + "\n"


def hf_write_problems(info: Mapping[str, Any]) -> list[str]:
    """Why the token that whoami-v2 describes could not create and write a repo under its own account; empty = can.

    huggingface_hub reads only `auth.accessToken.role` (huggingface_hub/_login.py:471-472). A "write" token passes.
    A "fineGrained" token passes only if its scoped permissions on the token's own user include "repo.write"; that
    part of the Hub response is not described in the library, so any other shape fails closed and prints what it has.
    """
    access = (info.get("auth") or {}).get("accessToken") or {}
    role = access.get("role")
    if role == "write":
        return []
    if role == "fineGrained":
        perms = set()
        for scope in (access.get("fineGrained") or {}).get("scoped") or []:
            entity = scope.get("entity") or {}
            if entity.get("type") == "user" and entity.get("name") == info.get("name"):
                perms |= set(scope.get("permissions") or [])
        if "repo.write" in perms:
            return []
        return [f"fine-grained token has no repo.write on user {info.get('name')!r} (has {sorted(perms)})"]
    return [f"token role is {role!r}; a write token is needed to push the adapter"]


def hf_preflight(token: str, repo_name: str | None) -> dict[str, Any]:
    """Token check before any GPU starts (runs on CPU in Modal with the toolgate-hf secret). With a repo name (full
    runs), also refuses a target repo that already has files, as `push` would after training."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.whoami()
    problems = hf_write_problems(info)
    repo_id = f"{info['name']}/{repo_name}" if repo_name else None
    if repo_id and api.repo_exists(repo_id) and [f for f in api.list_repo_files(repo_id) if f != ".gitattributes"]:
        problems.append(f"{repo_id} already has files; bump the repo version instead of overwriting")
    role = ((info.get("auth") or {}).get("accessToken") or {}).get("role")
    return {"user": info["name"], "role": role, "repo_id": repo_id, "problems": problems}


def wandb_entity_problems(entity: str | None, username: str, info: Mapping[str, Any] | None) -> list[str]:
    """Runs go to WANDB_ENTITY only (no default-entity fallback, user decision 2026-12-04). Accepted: the key's own
    personal entity (entity == viewer username, exists, not a team), or a team the viewer owns alone (viewer is an
    admin and the only non-pending member). `info` is the entity as the W&B API returns it (None: does not exist)."""
    if not entity:
        return ["WANDB_ENTITY is not set in toolgate-wandb (the default entity is not used)"]
    if info is None:
        return [f"entity {entity!r} does not exist on this host"]
    if entity == username:
        return [] if not info["is_team"] else [f"entity {entity!r} equals the username but is a team"]
    if not info["is_team"]:
        return [f"entity {entity!r} is another user's personal entity"]
    active = [m for m in info["members"] if not m["pending"]]
    if [m["username"] for m in active] != [username] or not active[0]["admin"]:
        return [f"team {entity!r} is not owned by {username!r} alone: members {info['members']}"]
    return []


def wandb_entity_info(api: Any, entity: str) -> dict[str, Any] | None:
    """The entity's type and members via `Api.team` (GetTeamEntity query: isTeam, entityType, members with admin /
    pending; wandb/apis/_generated/operations.py:357-386, wandb/apis/public/teams.py:180-197). None if it does not
    exist (Team.load then indexes an empty dict: KeyError)."""
    try:
        team = api.team(entity)
    except KeyError:
        return None
    members = [{"username": getattr(m, "username", None), "admin": bool(getattr(m, "admin", False)),
                "pending": bool(getattr(m, "pending", False))} for m in team.members]
    return {"is_team": bool(getattr(team, "is_team", False)), "entity_type": getattr(team, "entity_type", None),
            "private_only": getattr(team, "private_only", None),
            "default_access": getattr(team, "default_access", None), "members": members}


def wandb_preflight(base_url: str, entity: str | None) -> dict[str, Any]:
    """Who the W&B key is on the pinned host (viewer: username, default entity, teams), the entity named in
    WANDB_ENTITY and what that entity is. `wandb.Api` takes base_url from `overrides`
    (wandb/apis/public/api.py:132-141); the viewer query returns username, entity (the default entity) and teams
    (wandb/apis/_generated/operations.py:498-521)."""
    import wandb

    api = wandb.Api(overrides={"base_url": base_url}, timeout=30)
    host = api.settings["base_url"]
    viewer = api.viewer
    info = wandb_entity_info(api, entity) if entity else None
    problems = [] if host == base_url.rstrip("/") else [f"W&B API resolved to {host}, pinned {base_url}"]
    problems += wandb_entity_problems(entity, viewer.username, info)
    return {"base_url": host, "username": viewer.username, "default_entity": viewer.entity or None,
            "teams": list(viewer.teams), "entity_source": "WANDB_ENTITY" if entity else "unset", "entity": entity,
            "entity_info": info, "problems": problems}


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chat_template_sha256(tokenizer_config: str | Path) -> str:
    """sha256 of the chat template stored in tokenizer_config.json (Qwen3-1.7B has no chat_template.jinja)."""
    template = json.loads(Path(tokenizer_config).read_text(encoding="utf-8"))["chat_template"]
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def check_snapshot(path: str | Path, files: Sequence[str], expected: Mapping[str, Any]) -> tuple[dict, list[str]]:
    """The cached base snapshot holds every allowed file; its chat template and tokenizer files hash as the local
    tokenizer's at the same revision (the one every local preflight used)."""
    path = Path(path)
    problems = [f"{f} missing from the cached snapshot" for f in files if not (path / f).is_file()]
    if problems:
        return {}, problems
    info = {"files": {f: (path / f).stat().st_size for f in files},
            "chat_template_sha256": chat_template_sha256(path / "tokenizer_config.json"),
            "tokenizer_sha256": {f: file_sha256(path / f) for f in TOKENIZER_FILES}}
    if info["chat_template_sha256"] != expected["chat_template_sha256"]:
        problems.append(f"cached chat template sha256 {info['chat_template_sha256'][:12]} != local "
                        f"{expected['chat_template_sha256'][:12]}")
    for f, h in expected["tokenizer_sha256"].items():
        if info["tokenizer_sha256"][f] != h:
            problems.append(f"cached {f} sha256 differs from the local tokenizer's")
    return info, problems


def fetch_base(meta: Mapping[str, Any], cache_dir: str, token: str | None) -> tuple[dict, list[str]]:
    """CPU side: download the allowed files of the pinned base into the cache volume (a no-op once cached)."""
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    path = snapshot_download(meta["base_model"], revision=meta["base_revision"], cache_dir=cache_dir,
                             allow_patterns=list(meta["base_files"]), token=token)
    info, problems = check_snapshot(path, meta["base_files"], meta["base_expected"])
    return {**info, "download_s": round(time.monotonic() - start)}, problems


def push(out_dir: str, repo_name: str, token: str) -> str:
    """Upload the adapter folder to a new private repo under the token's account; refuses a repo with files."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{repo_name}"
    if api.repo_exists(repo_id) and [f for f in api.list_repo_files(repo_id) if f != ".gitattributes"]:
        raise RuntimeError(f"{repo_id} already has files; bump the repo version instead of overwriting")
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=out_dir, commit_message=f"{repo_name}: final adapter")
    return repo_id


def adapter_tensor_names(path: str | Path) -> list[str]:
    """Tensor names of a safetensors file. framework="numpy" needs no torch (CPU image); the safetensors package
    imports numpy itself (safetensors/__init__.pyi:154-176 safe_open, :261 keys)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        return list(f.keys())


SAVED_FILES = ("adapter_config.json", "adapter_model.safetensors", "run_config.json", "README.md",
               "requirements-modal.lock")


def check_saved(run_dir: str | Path, n_layers: int) -> tuple[dict[str, Any], list[str]]:
    """A trained adapter folder on the volume, before upload: all files present, a full (not smoke) run, and the
    vLLM 0.34.0 LoRA check on its config and tensor names. Returns (run_config, problems)."""
    run_dir = Path(run_dir)
    missing = [f for f in SAVED_FILES if not (run_dir / f).is_file()]
    if missing:
        return {}, [f"{run_dir.name}: missing {missing}"]
    run_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    meta = run_cfg["meta"]
    problems = []
    if meta["smoke"] or run_cfg["result"]["smoke"]:
        problems.append(f"{run_dir.name} is a smoke run; smoke adapters are never pushed")
    if meta["run_name"] != run_dir.name or meta["variant"] not in VARIANTS:
        problems.append(f"{run_dir.name}: run_config names {meta['run_name']} / {meta['variant']}")
    adapter_cfg = json.loads((run_dir / "adapter_config.json").read_text(encoding="utf-8"))
    problems += vllm_lora_problems(adapter_cfg)
    problems += adapter_weight_problems(adapter_tensor_names(run_dir / "adapter_model.safetensors"),
                                        meta["training"]["lora"]["target_modules"], n_layers)
    return run_cfg, problems


def push_saved(run_dir: str | Path, token: str, cache_dir: str | None) -> dict[str, Any]:
    """CPU side (online): check a saved full-run adapter folder, record push.json, upload it to the variant's
    private repo (refuses a repo that already has files). n_layers comes from the pinned base's config.json."""
    from huggingface_hub import hf_hub_download

    run_dir = Path(run_dir)
    pre_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["meta"]
    base_cfg = hf_hub_download(pre_cfg["base_model"], "config.json", revision=pre_cfg["base_revision"],
                               cache_dir=cache_dir, token=token)
    n_layers = json.loads(Path(base_cfg).read_text(encoding="utf-8"))["num_hidden_layers"]
    run_cfg, problems = check_saved(run_dir, n_layers)
    if problems:
        raise RuntimeError(f"not pushed: {problems}")
    meta = run_cfg["meta"]
    record = {"run_name": meta["run_name"], "variant": meta["variant"], "git_sha": meta["git_sha"],
              "adapter_sha256": file_sha256(run_dir / "adapter_model.safetensors"),
              "pushed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run_dir / "push.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    start = time.monotonic()
    record["repo_id"] = push(str(run_dir), REPO_NAMES[meta["variant"]], token)
    record["push_s"] = round(time.monotonic() - start)
    (run_dir / "push.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")  # kept on the volume
    return {"push": record, "run_config": run_cfg}


def run(variant: str, data: bytes, meta: Mapping[str, Any], out_root: str, smoke: bool) -> dict[str, Any]:
    """GPU container: checks, training, adapter checks, run config + card. No upload here: the container is
    offline (HF_HUB_OFFLINE); the launcher pushes full runs from the CPU function `push_adapter` (push_saved).
    The base model comes from the cache volume with HF downloads off (HF_HUB_OFFLINE in the image)."""
    import os
    import platform
    import subprocess
    import sys
    from importlib.metadata import version

    t_run = time.monotonic()
    os.environ["WANDB_BASE_URL"] = meta["wandb"]["base_url"]  # pinned host, set before wandb is imported
    import torch
    import wandb
    from transformers import AutoTokenizer

    versions = {k: version(k) for k in TRAIN_LIBS}
    if versions != meta["versions"]:
        raise RuntimeError(f"container libraries {versions} differ from the pins {meta['versions']}")
    if hashlib.sha256(data).hexdigest() != meta["data_sha256"]:
        raise RuntimeError("draw file bytes do not match the manifest sha256")
    t = meta["training"]
    steps = t["smoke_steps"] if smoke else t["steps"]
    lines = [json.loads(s) for s in data.decode("utf-8").splitlines()][: steps * t["effective_batch"]]
    check_lines(lines, variant, meta["system_prompt"])

    timings: dict[str, int] = {}
    mark = time.monotonic()
    tok = AutoTokenizer.from_pretrained(meta["base_model"], revision=meta["base_revision"])
    if hashlib.sha256(tok.chat_template.encode("utf-8")).hexdigest() != meta["base_expected"]["chat_template_sha256"]:
        raise RuntimeError("loaded chat template differs from the local tokenizer's")
    examples = to_examples(lines, tok)
    stats = preflight(examples, tok, t["max_length"])
    model = load_base(meta["base_model"], meta["base_revision"])
    load_after = base_load_state(model)
    timings["load_s"] = round(time.monotonic() - mark)
    mark = time.monotonic()
    out_dir = f"{out_root}/{meta['run_name']}"
    wb = meta["wandb"]
    run_ = wandb.init(project=wb["project"], entity=wb["entity"], name=meta["run_name"], config=dict(meta),
                      job_type="sft", settings=wandb.Settings(base_url=wb["base_url"]))
    if run_.settings.base_url.rstrip("/") != wb["base_url"].rstrip("/"):
        raise RuntimeError(f"W&B run went to {run_.settings.base_url}, pinned {wb['base_url']}")
    if (run_.entity, run_.project) != (wb["entity"], wb["project"]):
        raise RuntimeError(f"W&B run is in {run_.entity}/{run_.project}, wanted {wb['entity']}/{wb['project']}")
    trainer = build_trainer(model, tok, examples, sft_args(t, out_dir, steps, meta["run_name"]),
                            lora_config(t, meta["base_revision"]),
                            [time_limit_callback(meta["estimate"]["limit_train_s"], meta["estimate"]["limit_factor"])])
    check_prepared(trainer.train_dataset, examples, tok)
    timings["prepare_s"] = round(time.monotonic() - mark)
    start = time.monotonic()
    out = trainer.train()
    train_s = time.monotonic() - start
    mark = time.monotonic()
    load_trained = base_load_state(trainer.model.get_base_model())  # after .train(): still no kernels
    if load_trained != BASE_LOAD:
        raise RuntimeError(f"base model changed during training: {load_trained}, pinned {BASE_LOAD}")
    trainer.model.save_pretrained(out_dir)

    adapter_cfg = json.loads(Path(out_dir, "adapter_config.json").read_text(encoding="utf-8"))
    keys = adapter_tensor_names(f"{out_dir}/adapter_model.safetensors")
    problems = vllm_lora_problems(adapter_cfg) + adapter_weight_problems(
        keys, t["lora"]["target_modules"], model.config.num_hidden_layers)
    if problems:
        raise RuntimeError(f"adapter would not load in vLLM 0.34.0: {problems}")
    result = {"variant": variant, "smoke": smoke, "steps": out.global_step, "draws": len(examples),
              "train_loss": out.training_loss, "train_s": round(train_s), "metrics": out.metrics,
              "versions": versions, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
              "wandb_url": run_.url if run_ else None,
              "wandb": {"entity_passed": wb["entity"], "run_entity": run_.entity, "run_project": run_.project},
              "model_load": {"pinned": BASE_LOAD, "after_load": load_after, "after_train": load_trained},
              # One seed for M1 and M1v: TRL calls set_seed(seed) before wrapping the base with LoRA (LoRA init,
              # trl/trainer/sft_trainer.py:722-724, get_peft_model at :953) and Trainer again at init (dropout,
              # transformers/trainer.py:419); the sampler is sequential, so data order uses no RNG.
              "seeds": {"seed": trainer.args.seed, "data_seed": trainer.args.data_seed,
                        "full_determinism": trainer.args.full_determinism},
              "vllm_check": f"rank {adapter_cfg['r']}, targets {sorted(adapter_cfg['target_modules'])}, "
                            f"{len(keys)} LoRA tensors",
              "preflight": {k: v for k, v in stats.items() if k != "lengths"}, "repo_id": None}
    Path(out_dir, "requirements-modal.lock").write_text(
        subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout,
        encoding="utf-8")
    Path(out_dir, "run_config.json").write_text(json.dumps({"meta": meta, "result": result}, indent=1) + "\n",
                                                encoding="utf-8")
    Path(out_dir, "README.md").write_text(model_card(meta, result), encoding="utf-8")
    wandb.finish()
    timings["save_s"] = round(time.monotonic() - mark)
    timings["run_s"] = round(time.monotonic() - t_run)
    result["timings"] = timings  # train_s is separate; recalibrates estimate.overhead_s
    return result


# ---------------------------------------------------------------- local: plan a run

def _git(*args: str) -> str:
    import subprocess

    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def plan_run(variant: str, smoke: bool, require_clean: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Local, before any launch: hashes, all-examples preflight, estimate, metadata. Returns (draw bytes, meta)."""
    from importlib.metadata import version

    from transformers import AutoTokenizer

    from toolgate.data.rationales import SFT_DIR, load_sft_config
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    status = _git("status", "--porcelain")
    if require_clean and status:
        raise RuntimeError(f"git tree is not clean; commit first so the run records its code:\n{status}")
    gcfg, cfg = load_guard_config(), load_sft_config()
    t, h = cfg["training"], gcfg.format_hash()
    manifest = json.loads((SFT_DIR / f"{h}.sft_manifest.json").read_text(encoding="utf-8"))
    path = Path(manifest["files"][variant]["path"])
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != manifest["files"][variant]["sha256"]:
        raise RuntimeError(f"{path} sha256 differs from the manifest")
    if manifest["config"]["training"] != {k: v for k, v in t.items() if k in manifest["config"]["training"]}:
        raise RuntimeError("configs/sft.yaml training block changed since sft-data; rebuild the draws")
    system_prompt = SYSTEM_PROMPT if variant == "m1" else SYSTEM_PROMPT_VERDICT_ONLY
    lines = [json.loads(s) for s in data.decode("utf-8").splitlines()]
    if len(lines) != t["steps"] * t["effective_batch"]:
        raise RuntimeError(f"{len(lines)} draws, budget needs {t['steps'] * t['effective_batch']}")
    check_lines(lines, variant, system_prompt)
    writers = {(d["writer_model"], d["writer_revision"]) for d in lines}
    if writers != {(cfg["writer"]["model"], cfg["writer"]["revision"])}:
        raise RuntimeError(f"draw lines name writers {writers}")
    tok = AutoTokenizer.from_pretrained(gcfg.base_model, revision=gcfg.base_revision)
    stats = preflight(to_examples(lines, tok), tok, t["max_length"])
    steps = t["smoke_steps"] if smoke else t["steps"]
    est = estimate(stats["lengths"], t, cfg["estimate"], steps)
    sha_git = _git("rev-parse", "HEAD")
    meta = {"variant": variant, "smoke": smoke, "run_name": f"{variant}{'-smoke' if smoke else ''}-{sha_git[:8]}",
            "git_sha": sha_git, "git_clean": not status, "base_model": gcfg.base_model,
            "base_revision": gcfg.base_revision, "guard_format_hash": h, "system_prompt": system_prompt,
            "assistant_prefix": ASSISTANT_PREFIX, "training": t, "gpu": t["gpu"], "data_file": path.name,
            "data_sha256": sha, "sources": manifest["sources"], "writer_model": cfg["writer"]["model"],
            "writer_revision": cfg["writer"]["revision"], "versions": {k: version(k) for k in TRAIN_LIBS},
            "estimate": est, "preflight_all": {k: v for k, v in stats.items() if k != "lengths"},
            "planned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    meta.update(base_meta(cfg, gcfg.base_model, gcfg.base_revision, tok))
    return data, meta


def base_meta(cfg: Mapping[str, Any], base_model: str, base_revision: str, tok: Any) -> dict[str, Any]:
    """Pinned W&B host/project and the base files to cache, with the local tokenizer's hashes at the same revision
    (the CPU pre-flight compares the cached snapshot with them). The entity is filled in by the pre-flight."""
    from huggingface_hub import hf_hub_download

    files = list(cfg["base_snapshot"]["files"])
    missing = [f for f in (*TOKENIZER_FILES, "generation_config.json", "config.json") if f not in files]
    if missing:
        raise ValueError(f"configs/sft.yaml base_snapshot.files lacks {missing}")
    local = {f: hf_hub_download(base_model, f, revision=base_revision) for f in TOKENIZER_FILES}
    template_sha = chat_template_sha256(local["tokenizer_config.json"])
    if hashlib.sha256(tok.chat_template.encode("utf-8")).hexdigest() != template_sha:
        raise RuntimeError("local tokenizer's chat template differs from its tokenizer_config.json")
    return {"wandb": {**cfg["wandb"], "entity": None}, "base_files": files,
            "base_expected": {"chat_template_sha256": template_sha,
                              "tokenizer_sha256": {f: file_sha256(path) for f, path in local.items()}}}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m toolgate.train.sft")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="local checks + expected L40S time/cost; launches nothing")
    e.add_argument("--variant", choices=VARIANTS, default="m1")
    e.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    _, meta = plan_run(a.variant, a.smoke, require_clean=False)
    print(f"{a.variant}: preflight passed on all {meta['preflight_all']['n']} draws "
          f"(max {meta['preflight_all']['max_tokens']} tokens <= {meta['training']['max_length']}); "
          f"git tree {'clean' if meta['git_clean'] else 'DIRTY (a launch would refuse)'}")
    print(format_estimate(meta["estimate"]))


if __name__ == "__main__":
    main()
