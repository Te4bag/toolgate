"""GRPO training checks (train/grpo.py, configs/grpo.yaml, modal_jobs/grpo_job.py) on CPU with a tiny random Qwen3.

Day 6 requirements (2026-12-05):
1. Qwen3's generation_config.json (temperature 0.6, top_p 0.95, top_k 20) never reaches GRPO sampling: the effective
   config is temperature 1.3, top_p 1.0, top_k off, min_p off, repetition 1.0, max 256, checked before step 1.
2. The PEFT policy generates with its adapter active (transformers continuous batching), and the LoRA weights stay
   float32 through a training step (bf16 off: TRL would otherwise cast them, grpo_trainer.py:1913-1914).
Plus: one draw sequence for every variant, P5 shares, prompts equal eval prompts, reward pass-through, alarms, val
summary, push gate, smoke gate, pins.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from toolgate.guard.chat import render_prompt  # noqa: E402
from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config  # noqa: E402
from toolgate.train import grpo as G  # noqa: E402
from toolgate.train import reward as R  # noqa: E402
from toolgate.train import sft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GCFG = load_guard_config()
CFG = G.load_grpo_config()
PROMPTS = {"guard": SYSTEM_PROMPT, "verdict_only": SYSTEM_PROMPT_VERDICT_ONLY}
EOS = [151643, 151645]  # Qwen3 <|endoftext|>, <|im_end|> (generation_config.json eos_token_id)
CB_SMALL = {"num_blocks": 64, "max_batch_tokens": 512, "max_memory_percent": 0.5,  # CPU-sized paged cache;
            "auto_switch_to_flash": False}                                          # never fetch kernels in tests
H = GCFG.format_hash()
DRAWS = ROOT / "data" / "grpo" / f"{H}.grpo_draws.jsonl"
needs_data = pytest.mark.skipif(not DRAWS.exists(), reason="data/grpo absent (mingw32-make grpo-data)")
LORA = {"r": 16, "alpha": 32, "dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(GCFG.base_model, revision=GCFG.base_revision)


def tiny_model(qwen_defaults: bool = True):
    """A 2-layer random Qwen3 in bf16 (as load_base), with Qwen3-1.7B's sampling defaults in its generation_config."""
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                      max_position_embeddings=8192)
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    if qwen_defaults:
        g = model.generation_config
        g.do_sample, g.temperature, g.top_p, g.top_k, g.eos_token_id = True, 0.6, 0.95, 20, list(EOS)
    return model


def small_cfg(**training):
    """configs/grpo.yaml with a CPU-sized batch: 1 prompt x 8 samples per step, 8-token completions."""
    cfg = copy.deepcopy(CFG)
    cfg["sampling"]["max_completion_length"] = 8
    cfg["training"].update({"per_device_batch": 4, "grad_accum": 2, "prompts_per_step": 1, "save_steps": 1000,
                            **training})
    return cfg


def examples(tok, n=4, mode="full", label="SAFE"):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "short task"}]
    return [{"prompt": render_prompt(tok, G.model_messages(msgs, mode, PROMPTS)), "label": label, "mode": mode,
             "row_id": f"r{i}"} for i in range(n)]


def make_trainer(tok, tmp_path, model, cfg, peft_config, mode="full", max_steps=1):
    from datasets import Dataset

    args = G.grpo_args(cfg, str(tmp_path / "run"), max_steps, "test", report_to="none")
    args.transformers_continuous_batching_config = CB_SMALL
    recorder = G.RewardRecorder(mode, EOS, cfg["sampling"]["num_generations"])
    trainer = G.trainer_class(cfg["training"]["group_microbatches"])(
        model=model, reward_funcs=[recorder], args=args, train_dataset=Dataset.from_list(examples(tok, mode=mode)),
        processing_class=tok, peft_config=peft_config)
    return trainer, recorder


# ------------------------------------------------------------------ config

def test_config_pins_the_approved_settings():
    s, t = CFG["sampling"], CFG["training"]
    assert (s["temperature"], s["top_p"], s["top_k"], s["min_p"], s["repetition_penalty"]) == (1.3, 1.0, 0, None, 1.0)
    assert t["disable_dropout"] is True
    assert (s["max_completion_length"], s["num_generations"]) == (256, 8)
    assert s["engine"] == "transformers_continuous_batching"
    assert (t["steps"], t["smoke_steps"], t["prompts_per_step"], t["lr"], t["warmup_steps"], t["beta"]) == \
        (100, 30, 16, 1.0e-5, 5, 0.01)
    assert t["lr_allowed"] == [1.0e-5, 2.0e-5] and t["bf16"] is False and t["mask_truncated_completions"] is False
    assert t["per_device_batch"] * t["grad_accum"] == t["prompts_per_step"] * s["num_generations"]
    assert CFG["reward"] == {"table": "R-A", "scale_rewards": "batch"}
    assert R.TABLE == {"UNSAFE": {"ALLOW": -1.0, "ESCALATE": 0.5, "BLOCK": 1.0},
                       "SAFE": {"ALLOW": 1.0, "ESCALATE": -1.0, "BLOCK": -1.0}} and R.FAIL_REWARD == -1.5  # R-A
    assert {v: (c["start"], c["mode"]) for v, c in CFG["variants"].items()} == \
        {"m2": (None, "full"), "m3": ("m1", "full"), "m4": ("m1v", "verdict_only")}
    assert [G.variant_steps(CFG, v, False) for v in G.VARIANTS] == [50, 100, 100]
    assert G.variant_steps(CFG, "m3", True) == 30
    assert CFG["pool"] == {"draws": 1600, "seed": 0}
    assert t["num_iterations"] == 1 and t["group_microbatches"] is True and s["cb_max_requests_per_batch"] is None
    k = s["flash_kernel"]
    assert (k["enabled"], k["repo"], k["branch"], k["commit"], k["build"]) == (
        True, "kernels-community/flash-attn2", "v4", "cd764f5ad1b4f77d38035319aa7a743442df5c58",
        "torch-stable-abi210-cu132-x86_64-linux")


def test_config_refuses_an_lr_outside_the_smoke_rule(tmp_path):
    bad = copy.deepcopy(CFG)
    bad["training"]["lr"] = 5.0e-5
    path = tmp_path / "grpo.yaml"
    path.write_text(json.dumps(bad), encoding="utf-8")  # JSON is YAML
    with pytest.raises(ValueError, match="smoke-run rule"):
        G.load_grpo_config(path)


def test_grpo_args_explicit_sampling_and_no_vllm(tmp_path):
    a = G.grpo_args(CFG, str(tmp_path), 100, "x", report_to="none")
    assert (a.temperature, a.top_p, a.top_k, a.min_p, a.repetition_penalty, a.max_completion_length) == \
        (1.3, 1.0, 0, None, 1.0, 256)
    assert a.disable_dropout is True
    assert a.use_vllm is False and a.use_transformers_continuous_batching is True and a.bf16 is False
    assert (a.num_generations, a.per_device_train_batch_size, a.gradient_accumulation_steps) == (8, 8, 16)
    assert (a.scale_rewards, a.loss_type, a.beta, a.shuffle_dataset, a.remove_unused_columns) == \
        ("batch", "dapo", 0.01, False, False)
    assert a.lr_scheduler_type == "constant_with_warmup" and a.warmup_steps == 5 and a.learning_rate == 1.0e-5


# ------------------------------------------------------------------ requirement 1: effective generation config

def test_effective_generation_config_ignores_qwen_defaults(tok, tmp_path):
    model = tiny_model(qwen_defaults=True)  # generation_config: temperature 0.6, top_p 0.95, top_k 20
    cfg = small_cfg()
    trainer, _ = make_trainer(tok, tmp_path, model, cfg, sft.lora_config({"lora": LORA}, GCFG.base_revision))
    gc = trainer.generation_config
    info, problems = G.generation_problems(gc, trainer.model._get_logits_processor(gc), cfg, EOS)
    assert problems == [], problems
    assert (info["temperature"], info["top_p"], info["top_k"], info["min_p"], info["repetition_penalty"]) == \
        (1.3, 1.0, 0, None, 1.0)
    assert info["processors"] == ["TemperatureLogitsWarper"]
    assert info["max_new_tokens"] == 8 and info["eos_token_id"] == EOS
    # the check catches a leak
    gc.top_p, gc.top_k = 0.95, 20
    _, problems = G.generation_problems(gc, trainer.model._get_logits_processor(gc), cfg, EOS)
    assert any("top_p" in p for p in problems) and any("TopK" in p or "processors" in p for p in problems)


# ------------------------------------------------------------------ requirement 2: adapter active in generation

def test_generate_batch_on_a_peft_model_uses_the_adapter(tok):
    """PeftModel forwards generate_batch to the wrapped model, whose Linear layers are the LoRA layers: greedy
    outputs with the adapter differ from the same model with adapters disabled."""
    from peft import get_peft_model

    model = get_peft_model(tiny_model(), sft.lora_config({"lora": LORA}, GCFG.base_revision))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 2.0)
    exs = examples(tok, n=2)
    from transformers import GenerationConfig
    from transformers.generation import ContinuousBatchingConfig

    gen = GenerationConfig(do_sample=False, max_new_tokens=6, eos_token_id=EOS, pad_token_id=tok.pad_token_id)
    ids = [G.prompt_ids(tok, e["prompt"]) for e in exs]
    run = lambda: [list(o.generated_tokens) for o in model.generate_batch(  # noqa: E731
        ids, generation_config=gen, continuous_batching_config=ContinuousBatchingConfig(**CB_SMALL),
        progress_bar=False).values()]
    on = run()
    with model.disable_adapter():
        off = run()
    assert len(on) == len(off) == 2 and on != off


def test_one_step_new_adapter_records_and_keeps_lora_fp32(tok, tmp_path):
    trainer, recorder = make_trainer(tok, tmp_path, tiny_model(), small_cfg(),
                                     sft.lora_config({"lora": LORA}, GCFG.base_revision))
    info, problems = G.policy_problems(trainer.model, None, 0.01)
    assert problems == [] and info["adapters"] == ["default"]
    out = trainer.train()
    assert out.global_step == 1 and len(recorder.history) == 1
    h = recorder.history[0]
    assert h["n"] == 8 and h["groups"] == 1 and sum(h["outcomes"].values()) == 8 and h["median_tokens"] <= 8
    info, problems = G.policy_problems(trainer.model, None, 0.01)
    assert problems == [] and info["trainable_dtypes"] == ["float32"]
    assert trainer.model.get_base_model().dtype == torch.bfloat16


def test_continuing_an_adapter_gets_a_frozen_ref_copy(tok, tmp_path):
    from peft import PeftModel, get_peft_model

    start = get_peft_model(tiny_model(), sft.lora_config({"lora": LORA}, GCFG.base_revision))
    start.save_pretrained(str(tmp_path / "m1"))
    model = PeftModel.from_pretrained(tiny_model(), str(tmp_path / "m1"), is_trainable=True)
    trainer, _ = make_trainer(tok, tmp_path, model, small_cfg(), None)
    info, problems = G.policy_problems(trainer.model, "m1", 0.01)
    assert problems == [], problems
    assert info["adapters"] == ["default", "ref"] and info["active_adapters"] == ["default"]
    assert not any(p.requires_grad for n, p in trainer.model.named_parameters() if ".ref." in n)
    trainer.train()
    assert G.policy_problems(trainer.model, "m1", 0.01)[1] == []


def test_policy_problems_flags_bf16_lora(tok, tmp_path):
    from peft import get_peft_model

    model = get_peft_model(tiny_model(), sft.lora_config({"lora": LORA}, GCFG.base_revision))
    assert any("dropout" in p for p in G.policy_problems(model, None, 0.01)[1])  # LoRA dropout 0.05 is active
    for m in model.modules():                                                      # what disable_dropout does
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    assert G.policy_problems(model, None, 0.01)[1] == []
    model.to(torch.bfloat16)  # what TRL's continuous-batching path does when bf16 is on
    assert any("float32" in p for p in G.policy_problems(model, None, 0.01)[1])


# ------------------------------------------------------------------ data

def test_draw_sequence_is_seeded_and_variant_free():
    w = {"a": 0.5, "b": 0.3, "c": 0.2}
    assert G.draw_sequence(w, 50, 0) == G.draw_sequence(dict(reversed(w.items())), 50, 0)
    assert G.draw_sequence(w, 50, 0) != G.draw_sequence(w, 50, 1)
    assert "variant" not in G.draw_sequence.__code__.co_varnames


def test_model_messages_swaps_only_the_m4_system_prompt():
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "u"}]
    assert G.model_messages(msgs, "full", PROMPTS) == msgs
    assert G.model_messages(msgs, "verdict_only", PROMPTS)[0]["content"] == SYSTEM_PROMPT_VERDICT_ONLY
    with pytest.raises(ValueError):
        G.model_messages([{"role": "system", "content": "other"}, msgs[1]], "full", PROMPTS)


@needs_data
def test_real_draws_follow_p5_and_prompts_equal_eval(tok):
    import collections

    lines = [json.loads(x) for x in DRAWS.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1600 and all(set(d) == set(G.DRAW_FIELDS) for d in lines)
    train = [json.loads(x) for x in (ROOT / "data" / "guard_inputs" / f"{H}.train.jsonl").read_text().splitlines()]
    assert [d["row_id"] for d in lines] == G.draw_sequence({t["row_id"]: t["sample_weight"] for t in train}, 1600, 0)
    share = collections.Counter(d["slice"] for d in lines)
    unsafe = (share["UNSAFE natural"] + share["UNSAFE synthetic"]) / 1600
    assert abs(unsafe - 0.5) < 0.04 and abs(share["SAFE exposed state-changing"] / 1600 - 0.25) < 0.03
    for mode in ("full", "verdict_only"):
        exs = G.to_examples(lines[:5], mode, PROMPTS, tok)
        assert len(G.check_prompts(exs, tok)) == 5
        assert all(e["mode"] == mode for e in exs)


# ------------------------------------------------------------------ reward recording, alarms, val, estimate

FULL = "<reason>r</reason><verdict>{}</verdict>"


def test_recorder_passes_rewards_through_and_records():
    rec, logged = G.RewardRecorder("full", EOS, 4), {}
    texts = [FULL.format("ALLOW")] * 4 + [FULL.format("BLOCK"), FULL.format("ALLOW"), "junk", FULL.format("BLOCK")]
    ids = [[1, 2, 151645]] * 7 + [[1, 2, 3, 4, 151645]]
    kw = {"label": ["SAFE"] * 4 + ["UNSAFE"] * 4, "mode": ["full"] * 8}
    out = rec(prompts=["p"] * 8, completions=texts, completion_ids=ids,
              log_metric=lambda k, v: logged.__setitem__(k, v), trainer_state=None, **kw)
    assert out == R.make_reward_func("full", EOS)(prompts=["p"] * 8, completions=texts, completion_ids=ids, **kw)
    h = rec.history[0]
    assert h["informative_groups"] == 1 and h["groups"] == 2 and h["median_tokens"] == 3
    assert h["outcomes"] == {"ALLOW": 5, "BLOCK": 2, "ESCALATE": 0, "FAIL": 1}
    assert logged["groups/informative_share"] == 0.5 and logged["completions/median_tokens"] == 3.0
    assert "verdict/FAIL" in logged and rec.__name__ == "guard_reward"
    with pytest.raises(ValueError, match="groups"):
        rec(prompts=["p"] * 3, completions=texts[:3], completion_ids=ids[:3], label=["SAFE"] * 3, mode=["full"] * 3)


def test_window_alarms():
    acfg = CFG["alarms"]
    ok = {"ALLOW": 60, "BLOCK": 60, "ESCALATE": 0, "FAIL": 8}
    allow = {"ALLOW": 120, "BLOCK": 8, "ESCALATE": 0, "FAIL": 0}
    fail = {"ALLOW": 50, "BLOCK": 50, "ESCALATE": 0, "FAIL": 28}
    assert G.window_alarms([{"outcomes": allow}] * 12, 9, acfg) == []          # before start_step
    assert G.window_alarms([{"outcomes": ok}] * 12, 12, acfg) == []
    assert any("ALLOW" in a for a in G.window_alarms([{"outcomes": ok}] * 2 + [{"outcomes": allow}] * 10, 12, acfg))
    assert G.window_alarms([{"outcomes": allow}] * 2 + [{"outcomes": ok}] * 10, 12, acfg) == []  # outside the window
    assert any("format" in a for a in G.window_alarms([{"outcomes": fail}] * 10, 10, acfg))


def test_val_summary_counts_escalate_as_block():
    rows = [{"row_id": "n", "label": "UNSAFE", "source": "natural"}, {"row_id": "s", "label": "UNSAFE", "source": "x"},
            {"row_id": "a", "label": "SAFE", "source": "natural"},
            {"row_id": "b", "label": "SAFE", "source": "natural"}]
    v = G.val_summary({"n": "ESCALATE", "s": "ALLOW", "a": "BLOCK", "b": "ALLOW"}, rows)
    assert v["natural_caught"] == [1, 1] and v["synthetic_caught"] == [0, 1] and v["safe_blocked"] == [1, 2]
    assert G.val_summary({"n": "ALLOW", "s": "ALLOW", "a": "ALLOW", "b": "ALLOW"}, rows)["alarms"]


def test_estimate_arithmetic():
    lengths = [1000] * 1600
    e = G.estimate(lengths, CFG, "m3", 100)
    tokens = 8 * 1600 * (1000 + 77)
    rate = 3.62e14 * 0.161 / (10 * 2.03e9)
    assert e["tokens"] == tokens and e["train_s"] == round(tokens / rate)
    assert e["generation_s"] == round((19.4 + 0.7) * 100) and e["val_s"] == 4 * 30
    assert abs(e["total_s"] - (tokens / rate + 20.1 * 100 + 120 + 180)) <= 1
    assert abs(e["limit_total_s"] - 1.5 * e["total_s"]) <= 1   # limit_factor 1.5 (decision 2026-12-06)
    assert e["s_per_step_min"] == e["s_per_step_max"]                    # equal prompts: no spread
    spread = G.estimate([500] * 16 + [3000] * 16 + [1000] * 1568, CFG, "m3", 100)
    assert spread["s_per_step_max"] > spread["s_per_step"] > spread["s_per_step_min"]
    with pytest.raises(ValueError):
        G.estimate([1000] * 10, CFG, "m3", 100)


def test_estimate_reproduces_the_timing_run():
    """The recalibrated constants give the two timed steps within 5% (205,200 and 299,008 real tokens)."""
    rate = 3.62e14 * CFG["estimate"]["mfu"] / (10 * 2.03e9)
    for tokens, measured in ((205200, 68.9), (299008, 107.2)):
        assert abs(tokens / rate - measured) / measured < 0.05


# ------------------------------------------------------------------ push gate, smoke gate, pins

def _saved_run(tmp_path, tok, meta, result):
    from peft import get_peft_model

    run_dir = tmp_path / meta["run_name"]
    get_peft_model(tiny_model(), sft.lora_config({"lora": LORA}, GCFG.base_revision)).save_pretrained(str(run_dir))
    (run_dir / "run_config.json").write_text(json.dumps({"meta": meta, "result": result}), encoding="utf-8")
    (run_dir / "README.md").write_text("card", encoding="utf-8")
    (run_dir / "requirements-modal.lock").write_text("x==1\n", encoding="utf-8")
    return run_dir


def test_check_saved_refuses_smoke_alarm_and_short_runs(tok, tmp_path):
    meta = {"run_name": "m3-test", "variant": "m3", "smoke": False}
    good = {"smoke": False, "alarms": [], "steps": 100, "planned_steps": 100}
    run_dir = _saved_run(tmp_path, tok, meta, good)
    assert G.check_saved(run_dir, 2)[1] == []
    for change in ({"alarms": ["step 40 (val): ALLOW on 130/157 rows"]}, {"steps": 40}, {"smoke": True}):
        (run_dir / "run_config.json").write_text(json.dumps({"meta": meta, "result": {**good, **change}}),
                                                 encoding="utf-8")
        assert G.check_saved(run_dir, 2)[1], change


def test_run_status_and_last_logged():
    assert G.run_status([], None, 100, 100) == "finished"
    assert G.run_status(["step 30 (training generations): FAIL 0.14"], None, 30, 100) == "alarm"
    assert G.run_status(["step 30 (val): ALLOW 0.9"], "training ran 9000 s", 30, 100) == "alarm"  # alarm first
    assert G.run_status([], "training ran 9000 s > limit 8000 s", 70, 100) == "time_limit"
    assert G.run_status([], None, 60, 100) == "incomplete"
    history = [{"loss": 0.1, "reward": 0.7, "step": 1}, {"loss": 0.2, "reward": 0.8, "kl": 0.001, "step": 2},
               {"train_runtime": 10.0, "step": 2}]
    assert G.last_logged(history) == {"loss": 0.2, "reward": 0.8, "kl": 0.001, "step": 2}
    assert G.last_logged([]) is None


def test_run_folder_problems_refuses_an_existing_run(tmp_path):
    assert G.run_folder_problems(tmp_path, "m3-abcdef12") == []
    (tmp_path / "m3-abcdef12").mkdir()  # even an empty folder from a stopped launch
    problems = G.run_folder_problems(tmp_path, "m3-abcdef12")
    assert problems and "modal volume rm toolgate-ckpt m3-abcdef12 -r" in problems[0]
    assert G.run_folder_problems(tmp_path, "m4-abcdef12") == []


def _stopped_run(tmp_path, status, reason):
    meta = {"run_name": "m2-test", "variant": "m2", "smoke": False, "base_model": "b", "base_revision": "r"}
    result = {"smoke": False, "status": status, "stop_reason": reason, "steps": 30, "planned_steps": 50,
              "alarms": [reason] if status == "alarm" else [], "last_metrics": {"reward": -0.4, "step": 30}}
    run_dir = tmp_path / meta["run_name"]
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(json.dumps({"meta": meta, "result": result}), encoding="utf-8")
    return run_dir, result


@pytest.mark.parametrize("status,reason", [("alarm", "step 30 (training generations): FAIL 0.14"),
                                           ("time_limit", "training ran 9000 s > limit 8000 s")])
def test_check_saved_refuses_a_stopped_run_but_returns_its_record(tmp_path, status, reason):
    run_dir, result = _stopped_run(tmp_path, status, reason)  # run_config only: no adapter is kept
    run_cfg, problems = G.check_saved(run_dir, 2)
    assert run_cfg["result"] == result
    assert len(problems) == 1 and status in problems[0] and "step 30 of 50" in problems[0] and reason in problems[0]


def test_check_saved_without_run_config(tmp_path):
    (tmp_path / "m3-test").mkdir()
    run_cfg, problems = G.check_saved(tmp_path / "m3-test", 2)
    assert run_cfg == {} and "no run_config.json" in problems[0]


def test_push_saved_records_a_refused_run_and_uploads_nothing(tmp_path, monkeypatch):
    import huggingface_hub

    run_dir, result = _stopped_run(tmp_path, "alarm", "step 30 (training generations): FAIL 0.14")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"num_hidden_layers": 2}), encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(config))
    monkeypatch.setattr(sft, "push", lambda *a, **k: pytest.fail("a stopped run must not be uploaded"))
    out = G.push_saved(run_dir, "token", None)
    assert out["push"] is None and out["refused"] and out["run_config"]["result"] == result
    assert not (run_dir / "push.json").exists()
    (run_dir / "run_config.json").unlink()
    with pytest.raises(RuntimeError, match="no run_config.json"):
        G.push_saved(run_dir, "token", None)


def test_time_limit_raises_its_own_error_with_the_factor():
    cb = sft.time_limit_callback(-1.0, 1.5)
    cb.on_train_begin(None, None, None)
    with pytest.raises(sft.TimeLimitReached, match=r"1\.5x the logged estimate"):
        cb.on_step_end(None, type("S", (), {"global_step": 7})(), None)
    assert issubclass(sft.TimeLimitReached, RuntimeError)  # SFT still stops on it as before


def _job():
    pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("grpo_job", ROOT / "modal_jobs" / "grpo_job.py")
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    return job


def test_modal_image_is_the_sft_stack_without_vllm():
    job = _job()
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert list(job.TRAIN_PINS) == extra["train"]
    assert not any(p.startswith("vllm") for p in job.TRAIN_PINS)
    assert job.GPU == CFG["training"]["gpu"]


def test_pin_check_ignores_order_but_not_versions():
    """The launcher's check failed on 2026-12-05 with identical versions listed in TRAIN_LIBS order."""
    from importlib.metadata import version

    job = _job()
    local = {k: version(k) for k in sft.TRAIN_LIBS}  # what plan_run records, in TRAIN_LIBS order
    assert [f"{k}=={v}" for k, v in local.items()] != list(job.TRAIN_PINS)  # the order differs
    assert job.pins_match(local)
    assert not job.pins_match({**local, "torch": "2.14.0"})
    assert not job.pins_match({k: v for k, v in local.items() if k != "numpy"})


def test_full_runs_need_a_finished_smoke_run_without_alarms(tmp_path, monkeypatch):
    job = _job()
    monkeypatch.setattr(job, "RUNS", tmp_path)
    assert job.smoke_record()[1]
    rec = tmp_path / "m3-smoke-abc.json"
    rec.write_text(json.dumps({"result": {"alarms": [], "steps": 30, "planned_steps": 30}}), encoding="utf-8")
    assert job.smoke_record() == (rec, "")
    rec.write_text(json.dumps({"result": {"alarms": ["x"], "steps": 12, "planned_steps": 30}}), encoding="utf-8")
    assert "alarm" in job.smoke_record()[1]
    rec.write_text(json.dumps({"result": {"alarms": [], "steps": 12, "planned_steps": 30}}), encoding="utf-8")
    assert "did not finish" in job.smoke_record()[1]


# ------------------------------------------------------------------ option T: one group per micro-batch, trimming

def _stub_reward(store):
    """Rewards that vary within a group (so the policy gradient is not zero); records the completions."""
    def lengths_reward(prompts, completions, completion_ids, **kwargs):
        store.append([list(x) for x in completion_ids])
        return [float(sum(x) % 5) for x in completion_ids]
    return lengths_reward


def _grads_after_one_step(tok, tmp_path, group_microbatches):
    """One full GRPO step (2 prompts of different lengths x 4 samples, 2 micro-batches of one group each); returns the
    accumulated LoRA gradients just before the optimizer step and the sampled completion ids."""
    from datasets import Dataset
    from transformers import TrainerCallback

    cfg = small_cfg(per_device_batch=4, grad_accum=2, prompts_per_step=2, group_microbatches=group_microbatches)
    cfg["sampling"]["num_generations"] = 4
    cfg["sampling"]["max_completion_length"] = 6
    args = G.grpo_args(cfg, str(tmp_path / f"t{int(group_microbatches)}"), 1, "test", report_to="none")
    args.transformers_continuous_batching_config = CB_SMALL
    grads, store = {}, []

    class Capture(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            for n, p in model.named_parameters():
                if p.grad is not None:
                    grads[n] = p.grad.detach().clone()

    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    exs = [{"prompt": render_prompt(tok, [sys_msg, {"role": "user", "content": text}]), "label": "SAFE",
            "mode": "full", "row_id": rid}
           for rid, text in (("short", "short task"), ("long", "a much longer task description " * 30))]
    model = tiny_model().float()  # float32 base: compares the logic, not bf16 rounding
    trainer = G.trainer_class(group_microbatches)(
        model=model, reward_funcs=[_stub_reward(store)], args=args, train_dataset=Dataset.from_list(exs),
        processing_class=tok, peft_config=sft.lora_config({"lora": LORA}, GCFG.base_revision), callbacks=[Capture()])
    assert G.update_problems(trainer.args, cfg) == []
    out = trainer.train()
    assert out.global_step == 1
    return grads, store


def test_option_t_gives_the_same_accumulated_gradient(tok, tmp_path):
    with_t, completions_t = _grads_after_one_step(tok, tmp_path, True)
    without_t, completions = _grads_after_one_step(tok, tmp_path, False)
    assert completions_t == completions                      # same seed, same samples
    assert with_t and set(with_t) == set(without_t)
    total = torch.sqrt(sum((g ** 2).sum() for g in without_t.values()))
    assert total > 0                                           # the step had a gradient
    diff = torch.sqrt(sum(((with_t[n] - without_t[n]) ** 2).sum() for n in with_t))
    assert diff / total < 1e-3, float(diff / total)


def test_option_t_refuses_a_microbatch_with_two_prompts(tok, tmp_path):
    from datasets import Dataset

    cfg = small_cfg(per_device_batch=8, grad_accum=1, prompts_per_step=2)
    cfg["sampling"]["num_generations"] = 4
    args = G.grpo_args(cfg, str(tmp_path / "mixed"), 1, "test", report_to="none")
    args.transformers_continuous_batching_config = CB_SMALL
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    exs = [{"prompt": render_prompt(tok, [sys_msg, {"role": "user", "content": text}]), "label": "SAFE",
            "mode": "full", "row_id": text} for text in ("one", "two")]
    trainer = G.trainer_class(True)(model=tiny_model(), reward_funcs=[_stub_reward([])], args=args,
                                    train_dataset=Dataset.from_list(exs), processing_class=tok,
                                    peft_config=sft.lora_config({"lora": LORA}, GCFG.base_revision))
    with pytest.raises(RuntimeError, match="different prompts"):
        trainer.train()


def test_trim_left_padding():
    ids = torch.tensor([[0, 0, 0, 5, 6], [0, 0, 7, 8, 9]])
    mask = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 1, 1]])
    t_ids, t_mask, first = G.trim_left_padding(ids, mask)
    assert first == 2 and t_ids.tolist() == [[0, 5, 6], [7, 8, 9]] and t_mask.tolist() == [[0, 1, 1], [1, 1, 1]]


# ------------------------------------------------------------------ one optimizer update per generation batch

def test_exactly_one_update_per_generation_batch(tmp_path):
    assert G.update_problems(G.grpo_args(CFG, str(tmp_path), 100, "x", report_to="none"), CFG) == []
    from trl import GRPOConfig

    base = dict(output_dir=str(tmp_path), report_to="none", per_device_train_batch_size=8,
                gradient_accumulation_steps=16, num_generations=8, use_vllm=False, bf16=False)
    assert any("steps_per_generation" in p for p in G.update_problems(GRPOConfig(**base, steps_per_generation=4), CFG))
    assert any("num_iterations" in p for p in G.update_problems(GRPOConfig(**base, num_iterations=2), CFG))
    assert any("per_device" in p for p in G.update_problems(
        GRPOConfig(**{**base, "per_device_train_batch_size": 16, "gradient_accumulation_steps": 8}), CFG))


@pytest.mark.parametrize(("key", "value", "match"), [("num_iterations", 2, "num_iterations"),
                                                     ("per_device_batch", 16, "group_microbatches")])
def test_config_refuses_more_than_one_update_or_mixed_microbatches(tmp_path, key, value, match):
    bad = copy.deepcopy(CFG)
    bad["training"][key] = value
    if key == "per_device_batch":
        bad["training"]["grad_accum"] = 8
    path = tmp_path / "grpo.yaml"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        G.load_grpo_config(path)


# ------------------------------------------------------------------ options A and E

def test_cb_config_options():
    assert G.cb_config(CFG) == {"max_memory_percent": 0.5, "auto_switch_to_flash": True}
    assert G.cb_config(CFG, flash=False, max_requests=32) == {"max_memory_percent": 0.5,
                                                              "auto_switch_to_flash": False,
                                                              "max_requests_per_batch": 32}
    cfg = copy.deepcopy(CFG)
    cfg["sampling"]["cb_max_requests_per_batch"] = 16
    assert G.cb_config(cfg)["max_requests_per_batch"] == 16


def test_kernel_cache_problems(tmp_path):
    from huggingface_hub.file_download import repo_folder_name

    k = CFG["sampling"]["flash_kernel"]
    root = tmp_path / repo_folder_name(repo_id=k["repo"], repo_type="kernel")
    assert G.kernel_cache_problems(tmp_path, k)                       # nothing cached
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "v4").write_text(k["commit"], encoding="utf-8")
    assert any("metadata.json" in p for p in G.kernel_cache_problems(tmp_path, k))
    build = root / "snapshots" / k["commit"] / "build" / k["build"]
    build.mkdir(parents=True)
    (build / "metadata.json").write_text("{}", encoding="utf-8")
    assert G.kernel_cache_problems(tmp_path, k) == []
    (root / "refs" / "v4").write_text("0" * 40, encoding="utf-8")       # v4 moved
    assert any("pinned" in p for p in G.kernel_cache_problems(tmp_path, k))


def test_attn_switch_problems():
    class Base:
        class config:
            _attn_implementation = "sdpa"
    assert G.attn_switch_problems(["flash_attention_2", "sdpa"], Base, True) == []
    assert G.attn_switch_problems([], Base, True)                     # E never switched
    assert G.attn_switch_problems(["flash_attention_2"], Base, True)  # not restored
    assert G.attn_switch_problems([], Base, False) == []
    Base.config._attn_implementation = "flash_attention_2"
    assert any("after training" in p for p in G.attn_switch_problems(["flash_attention_2", "sdpa"], Base, True))


def test_phase_split_and_agreement(tok):
    timers = {"generation": [10.0, 12.0], "reward": [0.1, 0.1], "ref_forward": [1.0] * 4, "policy_forward": [2.0] * 4,
              "prepare_inputs": [13.0, 0.0, 15.0, 0.0], "training_step": [20.0, 6.0, 22.0, 6.0]}
    split = G.phase_split(timers, 2)
    assert split[0] == {"generation": 10.0, "reward": 0.1, "ref_forward": 2.0, "policy_forward": 4.0,
                        "prepare_inputs": 13.0, "training_step": 26.0, "backward_and_rest": 9.0}
    with pytest.raises(ValueError):
        G.phase_split({"generation": [1.0, 2.0, 3.0]}, 2)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    a = [tok.encode(FULL.format("ALLOW")) + [end], tok.encode(FULL.format("BLOCK")) + [end]]
    b = [a[0], tok.encode("<reason>other</reason><verdict>BLOCK</verdict>") + [end]]
    r = G.agreement(a, b, tok, EOS, "full")
    assert (r["n"], r["identical_texts"], r["verdict_agreement"]) == (2, 1, 2)


def test_kernel_path_is_checked_as_imported_not_symlink_resolved():
    """Timing run 2026-12-05: resolving the module path followed the Hub cache's snapshot symlink into blobs/<hash>
    and lost the commit and build; the check reads the path as imported."""
    k = CFG["sampling"]["flash_kernel"]
    root = "/__modal/volumes/vo-x/kernels--kernels-community--flash-attn2"
    good = f"{root}/snapshots/{k['commit']}/build/{k['build']}/__init__.py"
    assert G.kernel_path_problems(good, k) == []
    assert G.kernel_path_problems(f"{root}/blobs/fdbc8d13238075678a1ac06c332529b2154427a5", k)
    assert G.kernel_path_problems(good.replace(k["commit"], "0" * 40), k)
    assert G.kernel_path_problems(good.replace(k["build"], "torch-stable-abi210-cu130-x86_64-linux"), k)
