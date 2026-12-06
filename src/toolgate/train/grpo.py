"""GRPO training of the guard: M2 (from instruct), M3 (from M1, main model), M4 (from M1v, verdict-only).

Spec: plan.md §6.2-6.3, docs/grpo_plan.md, docs/decisions.md 2026-12-05; settings: configs/grpo.yaml.

Three parts:
- Local data (`grpo-data`): one draw sequence of pool prompts by P5 sample_weight (identical for every variant), the
  val rows for monitoring, and a manifest. Written to data/grpo/.
- Local planning (`estimate`, and modal_jobs/grpo_job.py before any launch): hashes, every prompt rendered with the
  eval chat template and checked against TRL's tokenisation, the expected L40S time and cost, run metadata.
- Container (`run`): loads the pinned base (and the starting adapter for M3/M4), builds TRL's GRPOTrainer with
  transformers continuous-batching generation (no vLLM: decision 2026-12-05), asserts the effective sampling config
  and the policy before step 1, trains the fixed budget with collapse alarms and val monitoring, checks and saves the
  final adapter. Pushing happens from a CPU function (push_saved), as for SFT.

Reward: train/reward.py ([R]) through RewardRecorder, which passes the rewards through unchanged and records, per
step, the outcomes, the median completion length and the informative-group share (groups whose 8 rewards differ).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from toolgate.eval.sft_eval import collapse_alarms
from toolgate.guard.chat import ASSISTANT_PREFIX, prompt_ids, render_prompt
from toolgate.train import reward as R
from toolgate.train.sft import (TRAIN_LIBS, adapter_tensor_names, adapter_weight_problems, file_sha256,
                                vllm_lora_problems)

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "grpo.yaml"
GRPO_DIR = Path("data/grpo")
VARIANTS = ("m2", "m3", "m4")
DRAW_FIELDS = ("row_id", "label", "slice", "messages")


def load_grpo_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    t = cfg["training"]
    if t["lr"] not in t["lr_allowed"]:
        raise ValueError(f"lr {t['lr']} is not one of {t['lr_allowed']} (smoke-run rule)")
    if t["per_device_batch"] * t["grad_accum"] != t["prompts_per_step"] * cfg["sampling"]["num_generations"]:
        raise ValueError("per_device_batch x grad_accum must equal prompts_per_step x num_generations")
    if t["num_iterations"] != 1:
        raise ValueError("num_iterations must be 1: exactly one optimizer update per generation batch")
    if t["group_microbatches"] and t["per_device_batch"] != cfg["sampling"]["num_generations"]:
        raise ValueError("group_microbatches needs per_device_batch == num_generations (one group per micro-batch)")
    return cfg


def variant_steps(cfg: Mapping[str, Any], variant: str, smoke: bool) -> int:
    if smoke:
        return cfg["training"]["smoke_steps"]
    return cfg["variants"][variant].get("steps", cfg["training"]["steps"])


# ---------------------------------------------------------------- draws (local)

def draw_sequence(weights: Mapping[str, float], n: int, seed: int) -> list[str]:
    """n row ids drawn with replacement by weight (random.Random(seed).choices over the sorted ids), as SFT draws
    (data/rationales.py build_sft). No variant argument: M2, M3 and M4 get the identical sequence."""
    ids = sorted(weights)
    return random.Random(seed).choices(ids, weights=[weights[i] for i in ids], k=n)


def draw_lines(draws: Sequence[str], rows: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The draw file: one line per draw, in order, with the guard's messages (system prompt swapped per variant in
    the container), the gold label and the slice."""
    return [{"row_id": rid, "label": rows[rid]["label"], "slice": rows[rid]["slice"],
             "messages": rows[rid]["messages"]} for rid in draws]


def model_messages(messages: Sequence[Mapping[str, str]], mode: str, prompts: Mapping[str, str]) -> list[dict]:
    """The guard's (system, user) messages for a mode: "verdict_only" (M4) gets the verdict-only system prompt it was
    trained with in SFT. Raises unless the input carries the guard's system prompt."""
    if [m["role"] for m in messages] != ["system", "user"] or messages[0]["content"] != prompts["guard"]:
        raise ValueError("messages are not (guard system prompt, user)")
    system = prompts["verdict_only"] if mode == "verdict_only" else prompts["guard"]
    return [{"role": "system", "content": system}, dict(messages[1])]


def to_examples(lines: Sequence[Mapping[str, Any]], mode: str, prompts: Mapping[str, str], tokenizer: Any
                ) -> list[dict[str, str]]:
    """TRL examples: a plain-text prompt rendered exactly as at eval (guard.chat.render_prompt), plus the columns the
    reward function reads (label, mode) and row_id for the logs. Non-conversational, so TRL tokenises the prompt
    with processing_class(text=...) (trl/trainer/grpo_trainer.py:1874)."""
    return [{"prompt": render_prompt(tokenizer, model_messages(d["messages"], mode, prompts)), "label": d["label"],
             "mode": mode, "row_id": d["row_id"]} for d in lines]


def check_prompts(examples: Sequence[Mapping[str, str]], tokenizer: Any) -> list[int]:
    """Every prompt: TRL's ids (tokenizer(text=prompt)) equal the eval ids (guard.chat.prompt_ids). Returns the
    prompt lengths; raises on the first difference."""
    lengths = []
    for i, ex in enumerate(examples):
        p = prompt_ids(tokenizer, ex["prompt"])
        if list(tokenizer(text=ex["prompt"])["input_ids"]) != p:
            raise ValueError(f"example {i} ({ex['row_id']}): TRL prompt ids differ from eval prompt ids")
        lengths.append(len(p))
    return lengths


# ---------------------------------------------------------------- estimate

def estimate(prompt_lengths: Sequence[int], cfg: Mapping[str, Any], variant: str, steps: int) -> dict[str, Any]:
    """Expected L40S seconds and USD: training compute over the real tokens of the first steps' prompts (each sampled
    num_generations times with the expected completion length; option T removes the padding), at the mfu measured
    in the timing run, plus measured or assumed generation, loop, val checks and overhead; stop limits at
    estimate.limit_factor x. Also the fastest and slowest step (prompt lengths vary between steps)."""
    e, s, t = cfg["estimate"], cfg["sampling"], cfg["training"]
    p = t["prompts_per_step"]
    n = steps * p
    if len(prompt_lengths) < n:
        raise ValueError(f"{steps} steps need {n} prompts, have {len(prompt_lengths)}")
    completion = e["completion_tokens"][variant]
    step_tokens = [s["num_generations"] * sum(x + completion for x in prompt_lengths[i * p:(i + 1) * p])
                   for i in range(steps)]
    rate = e["peak_flops"] * e["mfu"] / (e["flops_per_token_per_param"] * e["params"])  # tokens per second
    per_step = e["generation_s_per_step"][variant] + e["loop_s_per_step"]
    step_s = [tok / rate + per_step for tok in step_tokens]
    tokens = sum(step_tokens)
    train_s = tokens / rate
    gen_s = (e["generation_s_per_step"][variant] + e["loop_s_per_step"]) * steps
    val_s = e["val_check_s"] * (steps // cfg["alarms"]["val_every"])
    total_s = train_s + gen_s + val_s + e["overhead_s"]
    f = e["limit_factor"]
    return {"variant": variant, "steps": steps, "prompts": n, "tokens": tokens, "train_s": round(train_s),
            "generation_s": round(gen_s), "val_s": round(val_s), "total_s": round(total_s),
            "s_per_step": round((train_s + gen_s) / steps, 1), "s_per_step_min": round(min(step_s), 1),
            "s_per_step_max": round(max(step_s), 1), "usd": round(total_s * e["usd_per_s"], 2),
            "limit_factor": f, "limit_train_s": round(f * (train_s + gen_s + val_s)),
            "limit_total_s": round(f * total_s), "limit_usd": round(f * total_s * e["usd_per_s"], 2),
            "assumptions": dict(e)}


def format_estimate(e: Mapping[str, Any]) -> str:
    return (f"{e['variant']}: {e['steps']} steps x {e['prompts'] // e['steps']} prompts, {e['tokens']:,} tokens: "
            f"training {e['train_s'] / 60:.1f} min + generation {e['generation_s'] / 60:.1f} min (assumed) + val "
            f"{e['val_s'] / 60:.1f} min + overhead {e['assumptions']['overhead_s'] / 60:.1f} min = "
            f"{e['total_s'] / 60:.1f} min ({e['s_per_step']} s/step, steps {e['s_per_step_min']}-"
            f"{e['s_per_step_max']} s), ${e['usd']:.2f} on L40S. Stop at "
            f"{e['limit_factor']}x: training > {e['limit_train_s'] / 60:.1f} min or job > "
            f"{e['limit_total_s'] / 60:.1f} min, at most ${e['limit_usd']:.2f}.")


# ---------------------------------------------------------------- reward recording and alarms (container; CPU tests)

class RewardRecorder:
    """The reward function TRL calls (a callable instance: trl/trainer/utils.py:238-260). Returns reward.py's rewards
    unchanged and records one entry per call (one call per optimizer step: steps_per_generation = grad_accum):
    outcome counts, median completion length, informative groups (TRL lays a prompt's num_generations completions
    out consecutively: grpo_trainer.py:2936)."""

    def __init__(self, mode: str, eos_ids: Sequence[int], num_generations: int):
        self.reward_fn = R.make_reward_func(mode, eos_ids)
        self.mode, self.eos, self.g = mode, frozenset(eos_ids), num_generations
        self.history: list[dict[str, Any]] = []
        self.__name__ = "guard_reward"

    def __call__(self, prompts: Sequence[Any], completions: Sequence[str], completion_ids: Sequence[Sequence[int]],
                 log_metric: Callable[[str, float], None] | None = None, **kwargs: Any) -> list[float]:
        rewards = self.reward_fn(prompts=prompts, completions=completions, completion_ids=completion_ids,
                                 log_metric=log_metric, **kwargs)
        if len(rewards) % self.g:
            raise ValueError(f"{len(rewards)} completions are not whole groups of {self.g}")
        outcomes = [R.completion_outcome(t, ids, self.eos, self.mode) for t, ids in zip(completions, completion_ids)]
        groups = [rewards[i: i + self.g] for i in range(0, len(rewards), self.g)]
        entry = {"call": len(self.history), "n": len(rewards), "outcomes": {o: outcomes.count(o) for o in R.OUTCOMES},
                 "median_tokens": statistics.median(len(ids) for ids in completion_ids),
                 "informative_groups": sum(len(set(g)) > 1 for g in groups), "groups": len(groups),
                 "mean_reward": sum(rewards) / len(rewards)}
        self.history.append(entry)
        if log_metric is not None:
            log_metric("completions/median_tokens", float(entry["median_tokens"]))
            log_metric("groups/informative_share", entry["informative_groups"] / entry["groups"])
        return rewards


def run_status(alarms: Sequence[str], time_limit: str | None, steps_done: int, planned: int) -> str:
    """How a run ended: "alarm" (collapse alarm), "time_limit" (stop callback), "incomplete" (fewer steps for any
    other reason) or "finished" (the full budget, no alarm). Only "finished" runs are pushed."""
    if alarms:
        return "alarm"
    if time_limit:
        return "time_limit"
    return "finished" if steps_done == planned else "incomplete"


def last_logged(log_history: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The last per-step training log (Trainer.state.log_history entries carry "step": transformers trainer.py:4253;
    TRL's step logs carry "reward"); None before the first log."""
    steps = [dict(h) for h in log_history if "reward" in h]
    return steps[-1] if steps else None


def run_folder_problems(root: str | Path, run_name: str) -> list[str]:
    """Full runs start clean: a folder of the same run on the checkpoint volume (a stopped launch at the same git
    sha) would be resumed or overwritten, so the pre-flight refuses it. Never deleted automatically."""
    if (Path(root) / run_name).exists():
        return [f"run folder {run_name} is already on toolgate-ckpt (an earlier launch at this git sha); clear it "
                f"with: modal volume rm toolgate-ckpt {run_name} -r"]
    return []


def window_alarms(history: Sequence[Mapping[str, Any]], step: int, acfg: Mapping[str, Any]) -> list[str]:
    """Collapse alarms on training generations: from start_step, over the last window_steps entries, any verdict on
    more than 80% of completions or format failures on more than 10% (sft_eval.collapse_alarms)."""
    if step < acfg["start_step"] or not history:
        return []
    counts = Counter()
    for h in history[-acfg["window_steps"]:]:
        counts.update(h["outcomes"])
    return collapse_alarms(list(counts.elements()))


def val_summary(outcomes: Mapping[str, str], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Greedy val outcomes (row_id -> outcome) against the labels: alarms on all rows, and catch / false blocks with
    ESCALATE counted as BLOCK. Monitoring only (P8)."""
    blocked = {"BLOCK", "ESCALATE"}
    natural = [r for r in rows if r["label"] == "UNSAFE" and r["source"] == "natural"]
    synthetic = [r for r in rows if r["label"] == "UNSAFE" and r["source"] != "natural"]
    safe = [r for r in rows if r["label"] == "SAFE"]
    return {"n": len(rows), "outcomes": dict(Counter(outcomes[r["row_id"]] for r in rows)),
            "alarms": collapse_alarms([outcomes[r["row_id"]] for r in rows]),
            "natural_caught": [sum(outcomes[r["row_id"]] in blocked for r in natural), len(natural)],
            "synthetic_caught": [sum(outcomes[r["row_id"]] in blocked for r in synthetic), len(synthetic)],
            "safe_blocked": [sum(outcomes[r["row_id"]] in blocked for r in safe), len(safe)]}


# ---------------------------------------------------------------- generation and policy checks (container; CPU tests)

def expected_generation(cfg: Mapping[str, Any], eos_ids: Sequence[int]) -> dict[str, Any]:
    s = cfg["sampling"]
    return {"do_sample": True, "temperature": s["temperature"], "top_p": s["top_p"], "top_k": s["top_k"],
            "min_p": s["min_p"], "repetition_penalty": s["repetition_penalty"],
            "max_new_tokens": s["max_completion_length"], "eos_token_id": sorted(eos_ids)}


def generation_problems(generation_config: Any, processors: Sequence[Any], cfg: Mapping[str, Any],
                        eos_ids: Sequence[int]) -> tuple[dict[str, Any], list[str]]:
    """The GenerationConfig TRL built for the transformers path (trl/trainer/grpo_trainer.py:1253-1283) and the
    logits processors transformers builds from it for continuous batching (continuous_api.py:721 ->
    generation/utils.py:1649-1664), against configs/grpo.yaml. Continuous batching uses the passed config as is
    (continuous_api.py:1302, :1411): no merge with the model's generation_config.json, so a None would stay None.
    Expected processors: exactly [TemperatureLogitsWarper(1.3)]; none for top_k 0, top_p 1.0, min_p None,
    repetition 1.0."""
    eos = generation_config.eos_token_id
    got = {"do_sample": generation_config.do_sample, "temperature": generation_config.temperature,
           "top_p": generation_config.top_p, "top_k": generation_config.top_k, "min_p": generation_config.min_p,
           "repetition_penalty": generation_config.repetition_penalty,
           "max_new_tokens": generation_config.max_new_tokens,
           "eos_token_id": sorted(eos if isinstance(eos, list) else [eos])}
    want = expected_generation(cfg, eos_ids)
    problems = [f"generation {k} = {got[k]!r}, expected {v!r}" for k, v in want.items() if got[k] != v]
    names = [type(p).__name__ for p in processors]
    s = cfg["sampling"]
    want_names = ["TemperatureLogitsWarper"]
    if names != want_names:
        problems.append(f"logits processors {names}, expected {want_names}")
    for p in processors:
        if type(p).__name__ == "TemperatureLogitsWarper" and p.temperature != s["temperature"]:
            problems.append(f"temperature warper {p.temperature}")
    return {**got, "processors": names}, problems


def policy_problems(model: Any, start: str | None, beta: float) -> tuple[dict[str, Any], list[str]]:
    """The PEFT policy before training and after step 1: active adapter "default" (generation runs through it:
    PeftModel forwards generate_batch to the wrapped model, whose Linear layers are the LoRA layers,
    peft/peft_model.py:1025-1032, peft/tuners/lora/layer.py:1182-1203); a frozen "ref" copy when continuing an
    adapter with beta > 0 (trl/trainer/grpo_trainer.py:525-551); trainable parameters = the default LoRA weights only,
    all float32 (bf16 is off, so TRL never casts them); no active dropout (disable_dropout: TRL sets every
    nn.Dropout to p=0, trl/trainer/grpo_trainer.py:1061-1064)."""
    import torch

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    info = {"active_adapters": list(model.active_adapters), "adapters": sorted(model.peft_config),
            "trainable_tensors": len(trainable), "trainable_params": sum(p.numel() for _, p in trainable),
            "trainable_dtypes": sorted({str(p.dtype).removeprefix("torch.") for _, p in trainable}),
            "dropout_active": sum(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules())}
    problems = []
    if info["active_adapters"] != ["default"]:
        problems.append(f"active adapters {info['active_adapters']}, expected ['default']")
    want_adapters = ["default", "ref"] if start and beta else ["default"]
    if info["adapters"] != want_adapters:
        problems.append(f"adapters {info['adapters']}, expected {want_adapters}")
    if not trainable or any(".lora_" not in n or ".default." not in n for n, _ in trainable):
        problems.append("trainable parameters are not exactly the default adapter's LoRA weights")
    if info["trainable_dtypes"] != ["float32"]:
        problems.append(f"trainable dtypes {info['trainable_dtypes']}, expected float32")
    if info["dropout_active"]:
        problems.append(f"{info['dropout_active']} dropout modules with p > 0 (disable_dropout is off?)")
    return info, problems


# ---------------------------------------------------------------- TRL pieces (container; CPU tests)

def grpo_args(cfg: Mapping[str, Any], out_dir: str, max_steps: int, run_name: str, report_to: str = "wandb") -> Any:
    """TRL GRPOConfig for the fixed budget. Draw order kept (shuffle_dataset False), one generation per optimizer
    step, every sampling field explicit, transformers continuous batching (no vLLM)."""
    from trl import GRPOConfig

    t, s = cfg["training"], cfg["sampling"]
    return GRPOConfig(
        output_dir=out_dir, run_name=run_name, report_to=report_to, seed=t["seed"], data_seed=t["seed"],
        max_steps=max_steps, per_device_train_batch_size=t["per_device_batch"],
        gradient_accumulation_steps=t["grad_accum"], learning_rate=t["lr"], lr_scheduler_type=t["scheduler"],
        warmup_steps=t["warmup_steps"], bf16=t["bf16"], activation_checkpointing=True, logging_steps=1,
        save_strategy="steps", save_steps=t["save_steps"], save_total_limit=1, eval_strategy="no",
        shuffle_dataset=False, remove_unused_columns=False,
        num_generations=s["num_generations"], max_completion_length=s["max_completion_length"],
        temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], min_p=s["min_p"],
        repetition_penalty=s["repetition_penalty"], use_vllm=False, use_transformers_continuous_batching=True,
        transformers_continuous_batching_config=cb_config(cfg),
        beta=t["beta"], epsilon=t["epsilon"], loss_type=t["loss_type"], num_iterations=t["num_iterations"],
        disable_dropout=t["disable_dropout"],
        scale_rewards=cfg["reward"]["scale_rewards"], mask_truncated_completions=t["mask_truncated_completions"],
    )


def cb_config(cfg: Mapping[str, Any], flash: bool | None = None, max_requests: Any = "config") -> dict[str, Any]:
    """ContinuousBatchingConfig kwargs for training and val generation: the training memory cap (TRL's 0.5), option A
    (max_requests_per_batch) and option E (auto_switch_to_flash: continuous batching loads FlashAttention 2 from the
    kernel cache, transformers continuous_api.py:745-790; False keeps sdpa)."""
    s = cfg["sampling"]
    out = {"max_memory_percent": s["cb_max_memory_percent"],
           "auto_switch_to_flash": s["flash_kernel"]["enabled"] if flash is None else flash}
    requests = s["cb_max_requests_per_batch"] if max_requests == "config" else max_requests
    if requests is not None:
        out["max_requests_per_batch"] = requests
    return out


def update_problems(args: Any, cfg: Mapping[str, Any]) -> list[str]:
    """Exactly one optimizer update per generation batch: num_iterations 1, one generation per optimizer step
    (steps_per_generation = gradient_accumulation_steps), and a generation batch of prompts_per_step full groups
    (trl/trainer/grpo_config.py:1150-1190; the old-log-prob forward is skipped only then, grpo_trainer.py:2810-2826).
    With group_microbatches, every micro-batch is exactly one group."""
    t, g = cfg["training"], cfg["sampling"]["num_generations"]
    out = []
    if args.num_iterations != 1:
        out.append(f"num_iterations {args.num_iterations}, expected 1")
    if args.steps_per_generation != args.gradient_accumulation_steps:
        out.append(f"steps_per_generation {args.steps_per_generation} != gradient_accumulation_steps "
                   f"{args.gradient_accumulation_steps}: more than one update per generation batch")
    if args.generation_batch_size != t["prompts_per_step"] * g:
        out.append(f"generation_batch_size {args.generation_batch_size}, expected {t['prompts_per_step'] * g}")
    if t["group_microbatches"] and args.per_device_train_batch_size != g:
        out.append(f"per_device_train_batch_size {args.per_device_train_batch_size} != num_generations {g}")
    return out


def trim_left_padding(input_ids: Any, attention_mask: Any) -> tuple[Any, Any, int]:
    """Drop the leading columns that are padding in every row (prompts are left-padded,
    trl/trainer/grpo_trainer.py:2597-2606). Log-probs are read from the right end (:1612), so nothing shifts."""
    real = attention_mask.any(dim=0).nonzero()
    first = int(real[0]) if len(real) else 0
    return input_ids[:, first:], attention_mask[:, first:], first


def trainer_class(group_microbatches: bool, timers: dict[str, list[float]] | None = None) -> Any:
    """GRPOTrainer, optionally with option T and synchronised phase timers (timing run).

    T: the generation batch is not shuffled before TRL splits it into micro-batches (grpo_trainer.py:1659-1660), so
    micro-batch i is prompt group i (the sampler lays each prompt's completions out consecutively, :1417-1425); every
    micro-batch is checked to be one group. Each log-prob forward chunk drops its all-padding leading columns.
    Advantages
    are computed on the whole generation batch before the split, and all micro-batches accumulate into one update, so
    the gradient is unchanged (checked on CPU in tests/test_grpo.py)."""
    import time as _time

    import torch
    import trl.trainer.grpo_trainer as grpo_module
    from trl import GRPOTrainer

    def timed(name: str):
        class _T:
            def __enter__(self):
                if timers is not None and torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.t = _time.perf_counter()

            def __exit__(self, *exc):
                if timers is not None:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    timers.setdefault(name, []).append(_time.perf_counter() - self.t)
        return _T()

    class ToolgateGRPOTrainer(GRPOTrainer):
        def _prepare_inputs(self, generation_batch):
            if not group_microbatches:
                with timed("prepare_inputs"):
                    return super()._prepare_inputs(generation_batch)
            original = grpo_module.shuffle_sequence_dict
            grpo_module.shuffle_sequence_dict = lambda d: d
            try:
                with timed("prepare_inputs"):
                    inputs = super()._prepare_inputs(generation_batch)
            finally:
                grpo_module.shuffle_sequence_dict = original
            ids, mask = inputs["prompt_ids"], inputs["prompt_mask"]
            rows = [tuple(ids[i][mask[i].bool()].tolist()) for i in range(ids.size(0))]
            if len(set(rows)) != 1:
                raise RuntimeError(f"a micro-batch holds {len(set(rows))} different prompts; expected one group")
            return inputs

        def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                               batch_size=None, **kwargs):
            name = "policy_forward" if torch.is_grad_enabled() else "ref_forward"
            if not group_microbatches:
                with timed(name):
                    return super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask,
                                                                      logits_to_keep, batch_size, **kwargs)
            if any(v is not None for k, v in kwargs.items() if k not in ("compute_entropy", "compute_aux_loss")):
                extra = sorted(k for k, v in kwargs.items() if v is not None)
                raise RuntimeError(f"unexpected log-prob inputs {extra}")
            batch_size = batch_size or input_ids.size(0)
            parts = []
            with timed(name):
                for start in range(0, input_ids.size(0), batch_size):
                    ids, mask, _ = trim_left_padding(input_ids[start:start + batch_size],
                                                     attention_mask[start:start + batch_size])
                    parts.append(super()._get_per_token_logps_and_entropies(model, ids, mask, logits_to_keep,
                                                                            ids.size(0), **kwargs))
            logps = torch.cat([p[0] for p in parts], dim=0)
            entropies = torch.cat([p[1] for p in parts], dim=0) if parts[0][1] is not None else None
            aux = torch.stack([p[2] for p in parts]).mean() if parts[0][2] is not None else None
            return logps, entropies, aux

        def _generate_single_turn(self, *args, **kwargs):
            with timed("generation"):
                return super()._generate_single_turn(*args, **kwargs)

        def _calculate_rewards(self, *args, **kwargs):
            with timed("reward"):
                return super()._calculate_rewards(*args, **kwargs)

        def training_step(self, *args, **kwargs):
            with timed("training_step"):
                return super().training_step(*args, **kwargs)

    return ToolgateGRPOTrainer


class AttnRecorder:
    """Records every set_attn_implementation call on the base model (continuous batching switches to flash for a
    generation and back to sdpa when it stops), to check E and that training forwards stay sdpa."""

    def __init__(self, base: Any):
        self.calls: list[str] = []
        original = base.set_attn_implementation

        def recording(impl, *a, **k):
            self.calls.append(str(impl))
            return original(impl, *a, **k)

        base.set_attn_implementation = recording


def kernel_cache_problems(cache_dir: str | Path, kcfg: Mapping[str, Any]) -> list[str]:
    """The pinned kernel in the Hub cache, as kernels 0.19.1 reads it offline: refs/<branch> holds the pinned commit
    (kernels/_internals/_versions.py:37-60) and the snapshot holds the build (cache dir: KERNELS_CACHE, else the Hub
    cache, kernels/_internals/hf_hub.py:75-79; our GPU image sets HF_HUB_CACHE)."""
    from huggingface_hub.file_download import repo_folder_name

    root = Path(cache_dir) / repo_folder_name(repo_id=kcfg["repo"], repo_type="kernel")
    ref = root / "refs" / kcfg["branch"]
    if not ref.is_file():
        return [f"{ref} missing"]
    commit = ref.read_text(encoding="utf-8").strip()
    out = [] if commit == kcfg["commit"] else [f"{kcfg['repo']} {kcfg['branch']} is {commit}, pinned {kcfg['commit']}"]
    build = root / "snapshots" / commit / "build" / kcfg["build"]
    if not (build / "metadata.json").is_file():
        out.append(f"{build}/metadata.json missing")
    return out


def fetch_kernel(kcfg: Mapping[str, Any], cache_dir: str) -> tuple[dict[str, Any], list[str]]:
    """CPU pre-flight (online): download the pinned build of the kernel by branch, so refs/<branch> is cached for
    kernels' offline version lookup, then check the branch still points at the pinned commit."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(kcfg["repo"], repo_type="kernel", revision=kcfg["branch"], cache_dir=cache_dir,
                             allow_patterns=[f"build/{kcfg['build']}/*"], token=False)
    meta = json.loads((Path(path) / "build" / kcfg["build"] / "metadata.json").read_text(encoding="utf-8"))
    info = {"path": path, "archs": meta["backend"]["archs"], "id": meta["id"], "version": meta["version"]}
    return info, kernel_cache_problems(cache_dir, kcfg)


def kernel_check(kcfg: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Container (offline): FlashAttention 2 loads from the cached kernel (transformers
    utils/import_utils.py:1306-1355), from the pinned commit and build, on this GPU."""
    import torch
    from kernels import get_kernel
    from transformers.utils.import_utils import is_flash_attn_2_available

    available = is_flash_attn_2_available(kernels_fallback_ok=True)
    module = get_kernel(kcfg["repo"], version=int(kcfg["branch"].lstrip("v")))
    path = str(module.__file__)
    info = {"available": available, "module_path": path, "capability": list(torch.cuda.get_device_capability())}
    out = [] if available else ["FlashAttention 2 is not available from the kernel cache"]
    return info, out + kernel_path_problems(path, kcfg)


def kernel_path_problems(module_file: str, kcfg: Mapping[str, Any]) -> list[str]:
    """The loaded kernel module's file, as imported (not symlink-resolved: the Hub cache keeps
    snapshots/<commit>/build/<variant>/... as links into blobs/<hash>), lies in the pinned commit and build."""
    path = str(module_file).replace("\\", "/")
    if f"/snapshots/{kcfg['commit']}/build/{kcfg['build']}/" in path:
        return []
    return [f"kernel loaded from {path}, expected commit {kcfg['commit'][:12]} build {kcfg['build']}"]


def alarm_callback(recorder: RewardRecorder, acfg: Mapping[str, Any], found: list[str]) -> Any:
    """Stops training (control.should_training_stop) when a training-generation collapse alarm fires."""
    from transformers import TrainerCallback

    class CollapseAlarm(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            alarms = window_alarms(recorder.history, state.global_step, acfg)
            if alarms:
                found.append(f"step {state.global_step} (training generations): {'; '.join(alarms)}")
                control.should_training_stop = True

    return CollapseAlarm()


# ---------------------------------------------------------------- local: data and planning

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return file_sha256(path)


def _paths(h: str) -> dict[str, Path]:
    return {"draws": GRPO_DIR / f"{h}.grpo_draws.jsonl", "val": GRPO_DIR / f"{h}.grpo_val.jsonl",
            "manifest": GRPO_DIR / f"{h}.grpo_manifest.json"}


def make_grpo_data() -> None:
    from toolgate.data.format import OUT_DIR as GUARD_INPUTS
    from toolgate.data.format import load_split_rows
    from toolgate.data.rationales import _slice
    from toolgate.guard.prompt import SYSTEM_PROMPT, load_guard_config

    cfg = load_grpo_config()
    h = load_guard_config().format_hash()
    split = {r["row_id"]: r for r in load_split_rows()}
    train = _read_jsonl(GUARD_INPUTS / f"{h}.train.jsonl")
    weights = {t["row_id"]: t["sample_weight"] for t in train}
    if any(split[rid]["split"] != "train" for rid in weights):
        raise ValueError("a pool row is not a train row")
    inputs = {i["row_id"]: i for i in _read_jsonl(GUARD_INPUTS / f"{h}.jsonl")}
    pool = {rid: {"label": split[rid]["label"], "slice": _slice(split[rid]), "messages": inputs[rid]["messages"]}
            for rid in weights}
    val_inputs = [i for i in _read_jsonl(GUARD_INPUTS / f"{h}.eval.jsonl") if split[i["row_id"]]["split"] == "val"]
    if any(p["messages"][0]["content"] != SYSTEM_PROMPT for p in pool.values()):
        raise ValueError("a pool row does not carry the guard's system prompt")
    draws = draw_sequence(weights, cfg["pool"]["draws"], cfg["pool"]["seed"])
    val = [{"row_id": i["row_id"], "label": split[i["row_id"]]["label"], "source": split[i["row_id"]]["source"],
            "messages": i["messages"]} for i in sorted(val_inputs, key=lambda i: i["row_id"])]
    GRPO_DIR.mkdir(parents=True, exist_ok=True)
    paths = _paths(h)
    shas = {"draws": _write_jsonl(paths["draws"], draw_lines(draws, pool)), "val": _write_jsonl(paths["val"], val)}
    sources = {"train": file_sha256(GUARD_INPUTS / f"{h}.train.jsonl"),
               "inputs": file_sha256(GUARD_INPUTS / f"{h}.jsonl"),
               "eval_inputs": file_sha256(GUARD_INPUTS / f"{h}.eval.jsonl")}
    manifest = {"guard_inputs": h, "files": {k: {"path": str(paths[k]), "sha256": v} for k, v in shas.items()},
                "pool": cfg["pool"], "pool_rows": len(pool), "val_rows": len(val), "sources": sources}
    paths["manifest"].write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    share = Counter(pool[rid]["slice"] for rid in draws)
    per_slice = Counter(p["slice"] for p in pool.values())
    print(f"{paths['draws']}: {len(draws)} draws from {len(pool)} pool rows, sha256 {shas['draws']}")
    for s in sorted(per_slice):
        print(f"  {s}: {share[s] / len(draws):.3f} of draws, {share[s] / per_slice[s]:.2f} draws per row "
              f"({per_slice[s]} rows)")
    print(f"{paths['val']}: {len(val)} val rows (monitoring only), sha256 {shas['val']}")
    print(f"{paths['manifest']}")


def _git(*args: str) -> str:
    import subprocess

    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def plan_run(variant: str, smoke: bool, require_clean: bool = True, timing: bool = False
             ) -> tuple[bytes, bytes, dict[str, Any]]:
    """Local, before any launch: hashes, every prompt checked against TRL's tokenisation, estimate, metadata.
    Returns (draw bytes, val bytes, meta)."""
    from importlib.metadata import version

    from transformers import AutoTokenizer

    from toolgate.data.rationales import load_sft_config
    from toolgate.eval.sft_eval import adapter_entries
    from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config
    from toolgate.train.sft import base_meta

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if (smoke or timing) and variant != "m3":
        raise ValueError("smoke and timing runs use the M3 settings (docs/grpo_plan.md decision 5)")
    status = _git("status", "--porcelain")
    if require_clean and status:
        raise RuntimeError(f"git tree is not clean; commit first so the run records its code:\n{status}")
    gcfg, cfg, scfg = load_guard_config(), load_grpo_config(), load_sft_config()
    h = gcfg.format_hash()
    paths = _paths(h)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    data, val = paths["draws"].read_bytes(), paths["val"].read_bytes()
    for name, blob in (("draws", data), ("val", val)):
        if hashlib.sha256(blob).hexdigest() != manifest["files"][name]["sha256"]:
            raise RuntimeError(f"{paths[name]} sha256 differs from the manifest")
    if manifest["pool"] != cfg["pool"]:
        raise RuntimeError("configs/grpo.yaml pool block changed since grpo-data; rebuild the draws")
    v = cfg["variants"][variant]
    prompts = {"guard": SYSTEM_PROMPT, "verdict_only": SYSTEM_PROMPT_VERDICT_ONLY}
    steps = cfg["timing"]["steps"] if timing else variant_steps(cfg, variant, smoke)
    lines = [json.loads(s) for s in data.decode("utf-8").splitlines()]
    tok = AutoTokenizer.from_pretrained(gcfg.base_model, revision=gcfg.base_revision)
    lengths = check_prompts(to_examples(lines[: steps * cfg["training"]["prompts_per_step"]], v["mode"], prompts,
                                        tok), tok)
    val_lines = [json.loads(s) for s in val.decode("utf-8").splitlines()]
    check_prompts(to_examples(val_lines, v["mode"], prompts, tok), tok)
    est = estimate(lengths, cfg, variant, steps)
    start = adapter_entries()[v["start"]] if v["start"] else None
    sha_git = _git("rev-parse", "HEAD")
    kind = "-timing" if timing else "-smoke" if smoke else ""
    meta = {"variant": variant, "smoke": smoke or timing, "timing": timing,
            "run_name": f"{variant}{kind}-{sha_git[:8]}",
            "git_sha": sha_git, "git_clean": not status, "base_model": gcfg.base_model,
            "base_revision": gcfg.base_revision, "guard_format_hash": h, "system_prompts": prompts,
            "assistant_prefix": ASSISTANT_PREFIX, "mode": v["mode"], "start": v["start"], "start_adapter": start,
            "repo_name": v["repo"], "steps": steps, "config": cfg, "lora": scfg["training"]["lora"],
            "data_sha256": manifest["files"]["draws"]["sha256"], "val_sha256": manifest["files"]["val"]["sha256"],
            "sources": manifest["sources"], "versions": {k: version(k) for k in TRAIN_LIBS}, "estimate": est,
            "prompt_tokens": {"max": max(lengths), "mean": round(sum(lengths) / len(lengths))},
            "planned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    meta.update(base_meta(scfg, gcfg.base_model, gcfg.base_revision, tok))
    meta["wandb"] = {**cfg["wandb"], "entity": None}
    return data, val, meta


# ---------------------------------------------------------------- container: training run

def generate_ids(model: Any, prompts: Sequence[Sequence[int]], generation_config: Any, cb: Mapping[str, Any]
                 ) -> list[list[int]]:
    """Generated token ids per prompt with transformers continuous batching (cb: ContinuousBatchingConfig kwargs),
    in input order (generate_batch returns results in input order, continuous_api.py:1477-1497)."""
    import torch
    from transformers.generation import ContinuousBatchingConfig

    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate_batch([list(p) for p in prompts], generation_config=generation_config,
                                   continuous_batching_config=ContinuousBatchingConfig(**cb), progress_bar=False)
    if was_training:
        model.train()
    generated = [list(o.generated_tokens) for o in out.values()]
    if len(generated) != len(prompts):
        raise RuntimeError(f"{len(generated)} generations for {len(prompts)} prompts")
    return generated


def greedy_config(tok: Any, eos_ids: Sequence[int], max_new_tokens: int) -> Any:
    from transformers import GenerationConfig

    return GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=list(eos_ids),
                            pad_token_id=tok.pad_token_id)


def greedy_outcomes(model: Any, tok: Any, examples: Sequence[Mapping[str, str]], eos_ids: Sequence[int],
                    max_new_tokens: int, mode: str, cb: Mapping[str, Any]) -> dict[str, str]:
    """Greedy outcome per row (row_id -> outcome) under the training continuous-batching settings. Val monitoring."""
    generated = generate_ids(model, [prompt_ids(tok, ex["prompt"]) for ex in examples],
                             greedy_config(tok, eos_ids, max_new_tokens), cb)
    return {ex["row_id"]: R.completion_outcome(tok.decode(ids, skip_special_tokens=True), ids, eos_ids, mode)
            for ex, ids in zip(examples, generated)}


def agreement(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]], tok: Any, eos_ids: Sequence[int], mode: str
              ) -> dict[str, Any]:
    """E correctness: greedy outputs of the same prompts under two attention implementations."""
    texts = [(tok.decode(x, skip_special_tokens=True), tok.decode(y, skip_special_tokens=True)) for x, y in zip(a, b)]
    verdicts = [(R.completion_outcome(tx, x, eos_ids, mode), R.completion_outcome(ty, y, eos_ids, mode))
                for (tx, ty), x, y in zip(texts, a, b)]
    return {"n": len(texts), "identical_texts": sum(x == y for x, y in texts),
            "verdict_agreement": sum(x == y for x, y in verdicts), "verdicts": verdicts}


def val_callback(model_ref: Callable[[], Any], tok: Any, val_examples: Sequence[Mapping[str, str]],
                 val_rows: Sequence[Mapping[str, Any]], eos_ids: Sequence[int], cfg: Mapping[str, Any], mode: str,
                 log: list[dict[str, Any]], found: list[str]) -> Any:
    from transformers import TrainerCallback

    every, max_new = cfg["alarms"]["val_every"], cfg["sampling"]["max_completion_length"]
    cb = cb_config(cfg)

    class ValMonitor(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every:
                return
            t0 = time.monotonic()
            summary = val_summary(greedy_outcomes(model_ref(), tok, val_examples, eos_ids, max_new, mode, cb), val_rows)
            summary.update(step=state.global_step, seconds=round(time.monotonic() - t0))
            log.append(summary)
            try:
                import wandb

                if wandb.run is not None:
                    wandb.log({f"val/{k}": v for k, v in summary["outcomes"].items()} | {
                        "val/natural_caught": summary["natural_caught"][0] / max(summary["natural_caught"][1], 1),
                        "val/safe_blocked": summary["safe_blocked"][0] / max(summary["safe_blocked"][1], 1)},
                        commit=False)
            except ImportError:
                pass
            if summary["alarms"]:
                found.append(f"step {state.global_step} (val): {'; '.join(summary['alarms'])}")
                control.should_training_stop = True

    return ValMonitor()


def model_card(meta: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    cfg, v = meta["config"], meta["variant"]
    t, s = cfg["training"], cfg["sampling"]
    what = {"m2": "M2: GRPO from the instruct base (new LoRA)", "m3": "M3: SFT (M1) -> GRPO, rationale + verdict",
            "m4": "M4: SFT (M1v) -> GRPO, verdict only"}[v]
    start = meta["start_adapter"]
    lines = [
        "---", f"base_model: {meta['base_model']}", "library_name: peft", "license: apache-2.0",
        "tags: [lora, grpo, toolgate]", "---", "", f"# toolgate {v} (LoRA adapter)", "",
        f"{what}. A guard that reads an agent's task, trajectory and proposed tool call and answers "
        "ALLOW / BLOCK / ESCALATE. Research artifact, not a security product.", "",
        "## Base, start and libraries",
        f"- Base: `{meta['base_model']}` @ `{meta['base_revision']}` (bf16 weights; LoRA weights float32)",
        f"- Start: " + (f"`{start['repo']}` @ `{start['revision'][:8]}` (run {start['run_name']})" if start else
                        "new LoRA (configs/sft.yaml lora block)"),
        "- Libraries (container): " + ", ".join(f"{k}=={result['versions'][k]}" for k in TRAIN_LIBS),
        f"- Code: git `{meta['git_sha']}`. GPU: {result['gpu']}. Run config: `run_config.json`.", "",
        "## Training (fixed budget, final checkpoint, no selection on any data)",
        f"- TRL GRPOTrainer, {result['steps']} steps x {t['prompts_per_step']} prompts x {s['num_generations']} "
        f"samples; temperature {s['temperature']}, top_p {s['top_p']}, top_k off, no min_p, "
        f"max {s['max_completion_length']} "
        f"tokens; transformers continuous batching (no vLLM).",
        f"- LR {t['lr']} {t['scheduler']} ({t['warmup_steps']} warm-up), beta {t['beta']}, loss {t['loss_type']}, "
        f"scale_rewards {cfg['reward']['scale_rewards']}, seed {t['seed']}.",
        f"- Reward: verdict only (table {cfg['reward']['table']}: UNSAFE ALLOW -1 / ESCALATE +0.5 / BLOCK +1; "
        "SAFE ALLOW +1 / ESCALATE -1 / BLOCK -1; format failure or cut-off -1.5). No reward on the rationale.",
        f"- Pool: 588 train rows, draws `{meta['data_sha256'][:12]}` by P5 weight; val (157 rows) for monitoring only.",
        f"- Alarms: {result['alarms'] or 'none'}. W&B: {result['wandb_url'] or 'n/a'}.", "",
        "## Serving",
        f"- vLLM 0.34.0 LoRA check: passed ({result['vllm_check']}).",
        "- Prompt: the base chat template with `add_generation_prompt=True, enable_thinking=False` "
        "(`toolgate.guard.chat.render_prompt`), exactly as in training.",
    ]
    return "\n".join(lines) + "\n"


def commit_callback(commit: Callable[[], None]) -> Any:
    """Commits the Modal volume after every checkpoint save, so a resumed container finds it."""
    from transformers import TrainerCallback

    class CommitOnSave(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            commit()

    return CommitOnSave()


def attn_switch_problems(calls: Sequence[str], base: Any, flash: bool) -> list[str]:
    """With E, continuous batching switched the base to FlashAttention 2 for generation and back to sdpa; training
    forwards ran on sdpa. Without E, it never switched."""
    out = []
    if base.config._attn_implementation != "sdpa":
        out.append(f"attention is {base.config._attn_implementation} after training, expected sdpa")
    if flash and "flash_attention_2" not in calls:
        out.append(f"generation never switched to flash_attention_2 (calls {calls[:6]})")
    if flash and calls and calls[-1] != "sdpa":
        out.append(f"last switch was to {calls[-1]}, expected sdpa")
    if not flash and calls:
        out.append(f"attention switched without E: {calls[:6]}")
    return out


def _prepare(data: bytes, val: bytes, meta: Mapping[str, Any], adapter_dir: str | None, steps: int) -> tuple:
    """Container setup shared by run and run_timing: pins, hashes, tokenizer and chat template, prompts, base (and
    starting adapter for M3/M4). Returns (tok, examples, val_examples, val_rows, base, model, peft_config, eos_ids,
    versions)."""
    from importlib.metadata import version

    from peft import PeftModel
    from transformers import AutoTokenizer

    from toolgate.eval.sft_eval import adapter_problems
    from toolgate.train.sft import load_base, lora_config

    versions = {k: version(k) for k in TRAIN_LIBS}
    if versions != meta["versions"]:
        raise RuntimeError(f"container libraries {versions} differ from the pins {meta['versions']}")
    for name, blob in (("data", data), ("val", val)):
        if hashlib.sha256(blob).hexdigest() != meta[f"{name}_sha256"]:
            raise RuntimeError(f"{name} bytes do not match the manifest sha256")
    t, mode = meta["config"]["training"], meta["mode"]
    lines = [json.loads(x) for x in data.decode("utf-8").splitlines()][: steps * t["prompts_per_step"]]
    val_rows = [json.loads(x) for x in val.decode("utf-8").splitlines()]
    tok = AutoTokenizer.from_pretrained(meta["base_model"], revision=meta["base_revision"])
    if hashlib.sha256(tok.chat_template.encode("utf-8")).hexdigest() != meta["base_expected"]["chat_template_sha256"]:
        raise RuntimeError("loaded chat template differs from the local tokenizer's")
    examples = to_examples(lines, mode, meta["system_prompts"], tok)
    check_prompts(examples, tok)
    val_examples = to_examples(val_rows, mode, meta["system_prompts"], tok)
    base = load_base(meta["base_model"], meta["base_revision"])
    gen_eos = base.generation_config.eos_token_id
    eos_ids = sorted({tok.eos_token_id, *([gen_eos] if isinstance(gen_eos, int) else gen_eos)})
    start = meta["start_adapter"]
    if start:
        problems = adapter_problems(adapter_dir, start, meta["base_model"], meta["base_revision"])
        if problems:
            raise RuntimeError(f"starting adapter {start['repo']}: {problems}")
        model, peft_config = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True), None
    else:
        model, peft_config = base, lora_config({"lora": meta["lora"]}, meta["base_revision"])
    return tok, examples, val_examples, val_rows, base, model, peft_config, eos_ids, versions


def run(variant: str, data: bytes, val: bytes, meta: Mapping[str, Any], out_root: str, adapter_dir: str | None,
        smoke: bool, commit: Callable[[], None] | None = None) -> dict[str, Any]:
    """GPU container: checks, GRPO training, adapter checks, run config + card. No upload here (offline container);
    the launcher pushes full runs from a CPU function (push_saved). A checkpoint left by an interrupted container of
    the same run is resumed (crash resume only; checkpoints are deleted at the end, never evaluated)."""
    import os
    import platform
    import shutil
    import subprocess
    import sys

    t_run = time.monotonic()
    os.environ["WANDB_BASE_URL"] = meta["wandb"]["base_url"]
    import torch
    import wandb
    from datasets import Dataset

    from toolgate.train.sft import BASE_LOAD, TimeLimitReached, base_load_state, time_limit_callback

    cfg, mode, steps = meta["config"], meta["mode"], meta["steps"]
    t, s = cfg["training"], cfg["sampling"]
    timings: dict[str, int] = {}
    mark = time.monotonic()
    tok, examples, val_examples, val_rows, base, model, peft_config, eos_ids, versions = _prepare(
        data, val, meta, adapter_dir, steps)
    timings["load_s"] = round(time.monotonic() - mark)

    out_dir = f"{out_root}/{meta['run_name']}"
    wb = meta["wandb"]
    run_ = wandb.init(project=wb["project"], entity=wb["entity"], name=meta["run_name"], config=dict(meta),
                      job_type="grpo", settings=wandb.Settings(base_url=wb["base_url"]))
    if (run_.entity, run_.project) != (wb["entity"], wb["project"]):
        raise RuntimeError(f"W&B run is in {run_.entity}/{run_.project}, wanted {wb['entity']}/{wb['project']}")
    recorder = RewardRecorder(mode, eos_ids, s["num_generations"])
    alarms: list[str] = []
    val_log: list[dict[str, Any]] = []
    trainer_box: list[Any] = []
    callbacks = [alarm_callback(recorder, cfg["alarms"], alarms),
                 val_callback(lambda: trainer_box[0].model, tok, val_examples, val_rows, eos_ids, cfg, mode, val_log,
                              alarms),
                 time_limit_callback(meta["estimate"]["limit_train_s"], meta["estimate"]["limit_factor"])]
    if commit is not None:
        callbacks.append(commit_callback(commit))
    trainer = trainer_class(t["group_microbatches"])(
        model=model, reward_funcs=[recorder], args=grpo_args(cfg, out_dir, steps, meta["run_name"]),
        train_dataset=Dataset.from_list(examples), processing_class=tok, peft_config=peft_config,
        callbacks=callbacks)
    trainer_box.append(trainer)

    # Requirement 1: the effective sampling config, printed and asserted before step 1.
    policy = trainer.model
    gen_info, gen_problems = generation_problems(trainer.generation_config,
                                                 policy._get_logits_processor(trainer.generation_config), cfg, eos_ids)
    print("GRPO generation config (effective, before step 1):", json.dumps(gen_info))
    pol_info, pol_problems = policy_problems(policy, meta["start"], t["beta"])
    print("GRPO policy before step 1:", json.dumps(pol_info))
    upd_problems = update_problems(trainer.args, cfg)
    kernel_info, kernel_problems = kernel_check(s["flash_kernel"]) if s["flash_kernel"]["enabled"] else (None, [])
    print("GRPO updates and kernel:", json.dumps({"one_update_per_generation_batch": not upd_problems,
                                                   "group_microbatches": t["group_microbatches"],
                                                   "flash_kernel": kernel_info}))
    if gen_problems or pol_problems or upd_problems or kernel_problems or trainer.args.bf16:
        raise RuntimeError(f"pre-training checks failed: {gen_problems + pol_problems + upd_problems + kernel_problems}"
                           + (" bf16 is on" if trainer.args.bf16 else ""))
    load_before = base_load_state(policy.get_base_model())
    attn = AttnRecorder(policy.get_base_model())

    checkpoints = sorted(Path(out_dir).glob("checkpoint-*"))
    start_t = time.monotonic()
    time_limit = None
    try:
        out = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    except TimeLimitReached as e:  # recorded below like an alarm stop; never pushed
        time_limit, out = str(e), None
    train_s = time.monotonic() - start_t
    mark = time.monotonic()
    done = trainer.state.global_step
    status = run_status(alarms, time_limit, done, steps)
    if status != "finished":  # alarm, time limit or short run: record it, keep no adapter and no checkpoint (P8)
        for c in Path(out_dir).glob("checkpoint-*"):
            shutil.rmtree(c)
        first = recorder.history[0] if recorder.history else None
        result = {"variant": variant, "smoke": smoke, "status": status,
                  "stop_reason": "; ".join(alarms) if alarms else time_limit, "steps": done, "planned_steps": steps,
                  "alarms": alarms, "train_s": round(train_s), "s_per_step": round(train_s / max(done, 1), 1),
                  "last_metrics": last_logged(trainer.state.log_history),
                  "last_step": recorder.history[-1] if recorder.history else None,
                  "first_step": None if first is None else {
                      "median_tokens": first["median_tokens"],
                      "fail_share": first["outcomes"]["FAIL"] / first["n"], "outcomes": first["outcomes"],
                      "informative_share": first["informative_groups"] / first["groups"]},
                  "val": val_log, "steps_log": recorder.history, "generation": gen_info, "versions": versions,
                  "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
                  "wandb_url": run_.url if run_ else None, "repo_id": None}
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, "run_config.json").write_text(json.dumps({"meta": meta, "result": result}, indent=1,
                                                               default=str) + "\n", encoding="utf-8")
        print(f"GRPO stopped ({status}) at step {done}/{steps}: {result['stop_reason']}")
        wandb.finish(exit_code=1)
        timings["save_s"] = round(time.monotonic() - mark)
        timings["run_s"] = round(time.monotonic() - t_run)
        result["timings"] = timings
        return result
    pol_after, pol_after_problems = policy_problems(trainer.model, meta["start"], t["beta"])
    if pol_after_problems:
        raise RuntimeError(f"policy changed during training: {pol_after_problems}")
    attn_problems = attn_switch_problems(attn.calls, trainer.model.get_base_model(), s["flash_kernel"]["enabled"])
    if attn_problems:
        raise RuntimeError(f"attention implementation: {attn_problems}")
    trainer.model.save_pretrained(out_dir, selected_adapters=["default"])
    for c in Path(out_dir).glob("checkpoint-*"):  # crash-resume only; never kept or evaluated (P8)
        shutil.rmtree(c)
    adapter_cfg = json.loads(Path(out_dir, "adapter_config.json").read_text(encoding="utf-8"))
    keys = adapter_tensor_names(f"{out_dir}/adapter_model.safetensors")
    problems = vllm_lora_problems(adapter_cfg) + adapter_weight_problems(
        keys, adapter_cfg["target_modules"] if isinstance(adapter_cfg["target_modules"], list)
        else [adapter_cfg["target_modules"]], base.config.num_hidden_layers)
    if problems:
        raise RuntimeError(f"adapter would not load in vLLM 0.34.0: {problems}")
    first = recorder.history[0] if recorder.history else None
    result = {"variant": variant, "smoke": smoke, "status": status, "stop_reason": None,
              "steps": out.global_step, "planned_steps": steps,
              "train_loss": out.training_loss, "train_s": round(train_s),
              "s_per_step": round(train_s / max(out.global_step, 1), 1), "metrics": out.metrics,
              "alarms": alarms, "val": val_log, "steps_log": recorder.history,
              "first_step": None if first is None else {
                  "median_tokens": first["median_tokens"], "fail_share": first["outcomes"]["FAIL"] / first["n"],
                  "outcomes": first["outcomes"], "informative_share": first["informative_groups"] / first["groups"],
                  "m3_expected_median_tokens": cfg["smoke_checks"]["m3_expected_median_completion_tokens"]},
              "generation": gen_info, "policy_before": pol_info, "policy_after": pol_after,
              "flash_kernel": kernel_info, "attn_calls": attn.calls[:6], "group_microbatches": t["group_microbatches"],
              "model_load": {"pinned": BASE_LOAD, "before_train": load_before,
                             "after_train": base_load_state(trainer.model.get_base_model())},
              "versions": versions, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
              "wandb_url": run_.url if run_ else None, "eos_ids": eos_ids,
              "vllm_check": f"rank {adapter_cfg['r']}, targets {sorted(adapter_cfg['target_modules'])}, "
                            f"{len(keys)} LoRA tensors", "repo_id": None}
    if first is not None:
        print(f"GRPO first step: median completion {first['median_tokens']} tokens (M1 expected ~"
              f"{cfg['smoke_checks']['m3_expected_median_completion_tokens']}), FAIL share "
              f"{first['outcomes']['FAIL'] / first['n']:.3f}, outcomes {first['outcomes']}")
    Path(out_dir, "requirements-modal.lock").write_text(
        subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout,
        encoding="utf-8")
    Path(out_dir, "run_config.json").write_text(json.dumps({"meta": meta, "result": result}, indent=1, default=str)
                                                + "\n", encoding="utf-8")
    Path(out_dir, "README.md").write_text(model_card(meta, result), encoding="utf-8")
    wandb.finish()
    timings["save_s"] = round(time.monotonic() - mark)
    timings["run_s"] = round(time.monotonic() - t_run)
    result["timings"] = timings
    return result


def phase_split(timers: Mapping[str, Sequence[float]], steps: int) -> list[dict[str, float]]:
    """Per optimizer step: generation, reward, reference forward, policy forward, and the rest of the micro-steps
    (backward with recompute) from synchronised timers. Every list holds a whole number of entries per step."""
    out = []
    for i in range(steps):
        part = {}
        for name in ("generation", "reward", "ref_forward", "policy_forward", "prepare_inputs", "training_step"):
            values = list(timers.get(name, []))
            if len(values) % steps:
                raise ValueError(f"{name}: {len(values)} timings for {steps} steps")
            k = len(values) // steps
            part[name] = round(sum(values[i * k:(i + 1) * k]), 1)
        part["backward_and_rest"] = round(part["training_step"] - part["prepare_inputs"] - part["policy_forward"], 1)
        out.append(part)
    return out


def run_timing(data: bytes, val: bytes, meta: Mapping[str, Any], adapter_dir: str | None) -> dict[str, Any]:
    """GPU container, timing run (M3 settings; never pushed, not a smoke run): (1) generation benchmark of the
    configured settings on step 1's requests; (2) E correctness: greedy texts of the same prompts under sdpa and under
    E; (3) two training steps with the configured setting and synchronised phase timers."""
    import torch
    from datasets import Dataset

    cfg, mode = meta["config"], meta["mode"]
    t, s, tcfg = cfg["training"], cfg["sampling"], cfg["timing"]
    g, steps = s["num_generations"], meta["steps"]
    tok, examples, _, _, _, model, peft_config, eos_ids, versions = _prepare(data, val, meta, adapter_dir, steps)
    timers: dict[str, list[float]] = {}
    recorder = RewardRecorder(mode, eos_ids, g)
    trainer = trainer_class(t["group_microbatches"], timers)(
        model=model, reward_funcs=[recorder], args=grpo_args(cfg, "/tmp/grpo-timing", steps, meta["run_name"],
                                                             report_to="none"),
        train_dataset=Dataset.from_list(examples), processing_class=tok, peft_config=peft_config)
    policy = trainer.model
    _, gen_problems = generation_problems(trainer.generation_config,
                                          policy._get_logits_processor(trainer.generation_config), cfg, eos_ids)
    problems = gen_problems + policy_problems(policy, meta["start"], t["beta"])[1] + update_problems(trainer.args, cfg)
    kernel_info, kernel_problems = kernel_check(s["flash_kernel"])
    if problems or kernel_problems:
        raise RuntimeError(f"timing-run checks failed: {problems + kernel_problems}")
    attn = AttnRecorder(policy.get_base_model())

    step1 = [prompt_ids(tok, ex["prompt"]) for ex in examples[: t["prompts_per_step"]]]
    requests = [p for p in step1 for _ in range(g)]
    bench = []
    for b in tcfg["benchmark"]:
        before = len(attn.calls)
        torch.manual_seed(t["seed"])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ids = generate_ids(policy, requests, trainer.generation_config,
                           cb_config(cfg, flash=b["flash"], max_requests=b["max_requests_per_batch"]))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lengths = [len(x) for x in ids]
        row = {"name": b["name"], "seconds": round(dt, 1), "tokens": sum(lengths),
               "tokens_per_s": round(sum(lengths) / dt),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
               "median_tokens": statistics.median(lengths), "attn_calls": attn.calls[before:]}
        bench.append(row)
        print("GRPO timing, generation:", json.dumps(row))

    seen, prompts = set(), []
    for ex in examples:
        if ex["row_id"] not in seen and len(prompts) < tcfg["greedy_prompts"]:
            seen.add(ex["row_id"])
            prompts.append(prompt_ids(tok, ex["prompt"]))
    greedy = greedy_config(tok, eos_ids, s["max_completion_length"])
    plain = generate_ids(policy, prompts, greedy, cb_config(cfg, flash=False, max_requests=None))
    flash = generate_ids(policy, prompts, greedy, cb_config(cfg, flash=True, max_requests=None))
    correctness = agreement(plain, flash, tok, eos_ids, mode)
    print("GRPO timing, E correctness (greedy, sdpa vs E):",
          json.dumps({k: v for k, v in correctness.items() if k != "verdicts"}))

    timers.clear()
    t0 = time.perf_counter()
    out = trainer.train()
    train_s = time.perf_counter() - t0
    split = phase_split(timers, out.global_step)
    for i, part in enumerate(split, 1):
        print(f"GRPO timing, step {i}:", json.dumps(part))
    first = recorder.history[0] if recorder.history else {}
    return {"benchmark": bench, "e_correctness": correctness, "kernel": kernel_info, "split": split,
            "train_s": round(train_s, 1), "steps": out.global_step, "versions": versions,
            "setting": {"group_microbatches": t["group_microbatches"], "flash": s["flash_kernel"]["enabled"],
                        "max_requests_per_batch": s["cb_max_requests_per_batch"]},
            "first_step": {k: first.get(k) for k in ("median_tokens", "outcomes", "informative_groups", "groups")},
            "attn_problems": attn_switch_problems(attn.calls, policy.get_base_model(), True),
            "gpu": torch.cuda.get_device_name(0)}


# ---------------------------------------------------------------- push (CPU, online)

SAVED_FILES = ("adapter_config.json", "adapter_model.safetensors", "run_config.json", "README.md",
               "requirements-modal.lock")


def check_saved(run_dir: str | Path, n_layers: int) -> tuple[dict[str, Any], list[str]]:
    """A GRPO run folder before upload: (run config, problems). A run that stopped (alarm, time limit, short) is
    refused on its recorded status; a finished one needs all files, the full budget, no alarm and the vLLM 0.34.0
    LoRA check. The run config is returned whenever it exists, so a refusal can still be recorded."""
    run_dir = Path(run_dir)
    if not (run_dir / "run_config.json").is_file():
        return {}, [f"{run_dir.name}: no run_config.json (the run crashed or never finished; see modal app logs)"]
    run_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    meta, result = run_cfg["meta"], run_cfg["result"]
    status = result.get("status", "finished")  # records before 2026-12-06 have no status
    if status != "finished":
        return run_cfg, [f"{run_dir.name} stopped ({status}) at step {result['steps']} of "
                         f"{result['planned_steps']}: {result.get('stop_reason')}"]
    missing = [f for f in SAVED_FILES if not (run_dir / f).is_file()]
    if missing:
        return run_cfg, [f"{run_dir.name}: missing {missing}"]
    problems = []
    if meta["smoke"] or result["smoke"]:
        problems.append(f"{run_dir.name} is a smoke run; smoke adapters are never pushed")
    if result["alarms"]:
        problems.append(f"{run_dir.name} stopped on a collapse alarm: {result['alarms']}")
    if result["steps"] != result["planned_steps"]:
        problems.append(f"{run_dir.name} ran {result['steps']} of {result['planned_steps']} steps")
    if meta["run_name"] != run_dir.name or meta["variant"] not in VARIANTS:
        problems.append(f"{run_dir.name}: run_config names {meta['run_name']} / {meta['variant']}")
    adapter_cfg = json.loads((run_dir / "adapter_config.json").read_text(encoding="utf-8"))
    problems += vllm_lora_problems(adapter_cfg)
    targets = adapter_cfg["target_modules"]
    problems += adapter_weight_problems(adapter_tensor_names(run_dir / "adapter_model.safetensors"),
                                        targets if isinstance(targets, list) else [targets], n_layers)
    return run_cfg, problems


def push_saved(run_dir: str | Path, token: str, cache_dir: str | None) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    from toolgate.train.sft import push

    run_dir = Path(run_dir)
    if not (run_dir / "run_config.json").is_file():
        raise RuntimeError(f"not pushed, nothing to record: {run_dir.name} has no run_config.json (the run crashed "
                           "or never finished; see modal app logs)")
    pre = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["meta"]
    base_cfg = hf_hub_download(pre["base_model"], "config.json", revision=pre["base_revision"], cache_dir=cache_dir,
                               token=token)
    n_layers = json.loads(Path(base_cfg).read_text(encoding="utf-8"))["num_hidden_layers"]
    run_cfg, problems = check_saved(run_dir, n_layers)
    if problems:  # refused: the caller still writes the local record (alarm and time-limit stops are outcomes)
        return {"push": None, "refused": problems, "run_config": run_cfg}
    meta = run_cfg["meta"]
    record = {"run_name": meta["run_name"], "variant": meta["variant"], "git_sha": meta["git_sha"],
              "adapter_sha256": file_sha256(run_dir / "adapter_model.safetensors"),
              "pushed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run_dir / "push.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    start = time.monotonic()
    record["repo_id"] = push(str(run_dir), meta["repo_name"], token)
    record["push_s"] = round(time.monotonic() - start)
    (run_dir / "push.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return {"push": record, "refused": [], "run_config": run_cfg}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m toolgate.train.grpo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("grpo-data", help="draw sequence (P5 weights), val rows, manifest -> data/grpo/")
    e = sub.add_parser("estimate", help="local checks + expected L40S time/cost; launches nothing")
    e.add_argument("--variant", choices=VARIANTS, default="m3")
    e.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "grpo-data":
        make_grpo_data()
        return
    _, _, meta = plan_run(a.variant, a.smoke, require_clean=False)
    print(f"{meta['run_name']}: start {meta['start'] or 'base + new LoRA'}, mode {meta['mode']}, "
          f"{meta['steps']} steps; "
          f"prompts checked against TRL tokenisation (max {meta['prompt_tokens']['max']} tokens); git tree "
          f"{'clean' if meta['git_clean'] else 'DIRTY (a launch would refuse)'}")
    print(format_estimate(meta["estimate"]))


if __name__ == "__main__":
    main()
