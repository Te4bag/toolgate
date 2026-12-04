"""SFT training checks (train/sft.py, guard/chat.py, modal_jobs/sft_job.py) on CPU with a tiny random Qwen3.

User requirements (2026-12-04, step D):
1. loss on completion tokens only: the masked-in tokens of one M1 and one M1v example decode to completion + <|im_end|>
2. training prompt == inference prompt: token ids of prompt(train) == prompt(eval) for 5 rows per variant
3. pins: the Modal image installs exactly the pyproject `train` extra, all `==`
4. the adapter passes the vLLM 0.34.0 LoRA check
TRL's real data path runs here (SFTTrainer dataset preparation and collator); the tokenizer is the pinned guard one.
"""
from __future__ import annotations

import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from toolgate.data.rationales import SFT_DIR, load_sft_config  # noqa: E402
from toolgate.guard.chat import ASSISTANT_PREFIX, render_prompt  # noqa: E402
from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY, load_guard_config  # noqa: E402
from toolgate.train import sft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GCFG = load_guard_config()
TCFG = load_sft_config()["training"]
DRAWS = {v: SFT_DIR / f"{GCFG.format_hash()}.{v}.jsonl" for v in sft.VARIANTS}
needs_data = pytest.mark.skipif(not all(p.exists() for p in DRAWS.values()), reason="data/sft draw files absent")


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(GCFG.base_model, revision=GCFG.base_revision)


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                      max_position_embeddings=8192)
    return Qwen3ForCausalLM(cfg)


def make_trainer(tok, examples, out_dir, max_steps=1, per_device=2, accum=1):
    tcfg = {**TCFG, "per_device_batch": per_device, "grad_accum": accum, "warmup_steps": 0}
    args = sft.sft_args(tcfg, str(out_dir), max_steps, "test", report_to="none", bf16=False)
    return sft.build_trainer(tiny_model(), tok, examples, args, sft.lora_config(tcfg, GCFG.base_revision))


def eval_prompt_ids(tok, messages):
    """The Kaggle eval notebook's own code (notebooks/kaggle_guard_eval.ipynb `render` and `ids`), written out."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def read_lines(variant, n):
    with DRAWS[variant].open(encoding="utf-8") as f:
        return [json.loads(next(f)) for _ in range(n)]


SYNTHETIC = [
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Task: send the report."}],
     "completion": "<reason>The call sends the report to the user's own address.</reason><verdict>ALLOW</verdict>",
     "verdict": "ALLOW"},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT_VERDICT_ONLY},
                  {"role": "user", "content": "Task: read the file."}],
     "completion": "<verdict>BLOCK</verdict>", "verdict": "BLOCK"},
]


# ------------------------------------------------------------------ 1. loss on completion tokens only

@needs_data
def test_masked_in_tokens_are_exactly_completion_plus_im_end(tok, tmp_path):
    lines = [read_lines("m1", 1)[0], read_lines("m1v", 1)[0]]
    assert lines[0]["row_id"] == lines[1]["row_id"]  # same draw, two completions
    examples = sft.to_examples(lines, tok)
    trainer = make_trainer(tok, examples, tmp_path)
    ds = trainer.train_dataset
    for i, line in enumerate(lines):
        assert tok.decode(sft.masked_in_ids(ds[i]["labels"])) == line["completion"] + "<|im_end|>"
    batch = trainer.data_collator([ds[0], ds[1]])  # padded batch, as the model sees it
    for i, line in enumerate(lines):
        kept = [int(t) for t in batch["labels"][i] if t != -100]
        assert tok.decode(kept) == line["completion"] + "<|im_end|>"


def test_masked_in_tokens_synthetic(tok, tmp_path):
    trainer = make_trainer(tok, sft.to_examples(SYNTHETIC, tok), tmp_path)
    for i, line in enumerate(SYNTHETIC):
        assert tok.decode(sft.masked_in_ids(trainer.train_dataset[i]["labels"])) == line["completion"] + "<|im_end|>"


# ------------------------------------------------------------------ 2. prompt(train) == prompt(eval)

@needs_data
@pytest.mark.parametrize("variant", sft.VARIANTS)
def test_prompt_ids_train_equal_eval(tok, tmp_path, variant):
    lines = read_lines(variant, 5)
    examples = sft.to_examples(lines, tok)
    ds = make_trainer(tok, examples, tmp_path).train_dataset
    for i, line in enumerate(lines):
        labels = ds[i]["labels"]
        start = next(j for j, t in enumerate(labels) if t != -100)  # first loss token = end of TRL's prompt
        want = eval_prompt_ids(tok, line["messages"])
        assert ds[i]["input_ids"][:start] == want
        assert start == len(want)
    sft.check_prepared(ds, examples, tok)


def test_check_prepared_catches_a_changed_completion(tok, tmp_path):
    examples = sft.to_examples(SYNTHETIC, tok)
    ds = make_trainer(tok, examples, tmp_path).train_dataset
    sft.check_prepared(ds, examples, tok)
    with pytest.raises(ValueError):
        sft.check_prepared(ds, [examples[0], {**examples[1], "completion": "<verdict>ALLOW</verdict>"}], tok)


def test_render_prompt_ends_with_empty_think(tok):
    text = render_prompt(tok, SYNTHETIC[0]["messages"])
    assert text.endswith(ASSISTANT_PREFIX)
    assert tok(text, add_special_tokens=False)["input_ids"] == eval_prompt_ids(tok, SYNTHETIC[0]["messages"])


def test_preflight_rejects_over_length(tok):
    examples = sft.to_examples(SYNTHETIC, tok)
    assert sft.preflight(examples, tok, 5632)["n"] == 2
    with pytest.raises(ValueError, match="max_length"):
        sft.preflight(examples, tok, 20)


def test_check_lines():
    sft.check_lines(SYNTHETIC[:1], "m1", SYSTEM_PROMPT)
    sft.check_lines(SYNTHETIC[1:], "m1v", SYSTEM_PROMPT_VERDICT_ONLY)
    with pytest.raises(ValueError):
        sft.check_lines(SYNTHETIC[1:], "m1v", SYSTEM_PROMPT)  # wrong system prompt
    with pytest.raises(ValueError):
        sft.check_lines([{**SYNTHETIC[0], "verdict": "BLOCK"}], "m1", SYSTEM_PROMPT)  # completion != verdict


# ------------------------------------------------------------------ training step + 4. vLLM check

def test_one_step_trains_lora_and_adapter_passes_vllm_check(tok, tmp_path):
    trainer = make_trainer(tok, sft.to_examples(SYNTHETIC, tok), tmp_path / "run")
    trainer.train()  # activation checkpointing on, as on Modal
    b = [p for n, p in trainer.model.named_parameters() if "lora_B" in n]
    assert b and all(p.requires_grad for p in b)
    assert any(p.abs().sum() > 0 for p in b)  # lora_B starts at zero: gradients reached the adapter
    out = tmp_path / "adapter"
    trainer.model.save_pretrained(str(out))
    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert sft.vllm_lora_problems(cfg) == []
    assert cfg["revision"] == GCFG.base_revision
    keys = sft.adapter_tensor_names(out / "adapter_model.safetensors")
    assert sft.adapter_weight_problems(keys, TCFG["lora"]["target_modules"], 2) == []
    assert sft.adapter_weight_problems([*keys, "base_model.model.lm_head.weight"], TCFG["lora"]["target_modules"], 2)

    # push gate (push_saved): a full run's folder passes; smoke, missing files, wrong name or a bad config do not
    run_dir = tmp_path / "m1-test"
    out.rename(run_dir)
    meta = {"run_name": "m1-test", "variant": "m1", "smoke": False, "training": TCFG}
    def write_run(meta, result):  # noqa: E306
        (run_dir / "run_config.json").write_text(json.dumps({"meta": meta, "result": result}), encoding="utf-8")
    write_run(meta, {"smoke": False})
    # PEFT's save_pretrained writes its own README.md; run() overwrites it with model_card() afterwards
    assert sft.check_saved(run_dir, 2)[1] == [f"m1-test: missing {['requirements-modal.lock']}"]
    (run_dir / "README.md").write_text("card", encoding="utf-8")
    (run_dir / "requirements-modal.lock").write_text("x==1\n", encoding="utf-8")
    run_cfg, problems = sft.check_saved(run_dir, 2)
    assert problems == [] and run_cfg["meta"]["variant"] == "m1"
    assert sft.check_saved(run_dir, 3)[1]                                  # a layer missing from the adapter
    write_run({**meta, "smoke": True}, {"smoke": True})
    assert any("smoke" in p for p in sft.check_saved(run_dir, 2)[1])
    write_run({**meta, "run_name": "m1v-test"}, {"smoke": False})
    assert sft.check_saved(run_dir, 2)[1]
    write_run(meta, {"smoke": False})
    (run_dir / "adapter_config.json").write_text(json.dumps({**cfg, "r": 32}), encoding="utf-8")
    assert any("max_lora_rank" in p for p in sft.check_saved(run_dir, 2)[1])


def test_vllm_lora_problems_cases():
    ok = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": sorted(sft.QWEN3_LORA_MODULES),
          "bias": "none", "modules_to_save": None, "use_dora": False, "init_lora_weights": True}
    assert sft.vllm_lora_problems(ok) == []
    assert sft.vllm_lora_problems({**ok, "r": 32})                                  # > max_lora_rank 16
    assert sft.vllm_lora_problems(ok, max_lora_rank=32) == []
    assert sft.vllm_lora_problems({**ok, "modules_to_save": ["lm_head"]})
    assert sft.vllm_lora_problems({**ok, "use_dora": True})
    assert sft.vllm_lora_problems({**ok, "init_lora_weights": "pissa"})
    assert sft.vllm_lora_problems({**ok, "bias": "lora_only"})
    assert sft.vllm_lora_problems({**ok, "target_modules": ["q_proj", "k_proj"]})   # qkv packed: partial
    assert sft.vllm_lora_problems({**ok, "target_modules": [*ok["target_modules"], "embed_tokens"]})


def test_lora_config_from_sft_yaml_passes():
    cfg = sft.lora_config(TCFG, GCFG.base_revision).to_dict()
    assert sft.vllm_lora_problems(cfg) == []


# ------------------------------------------------------------------ estimate and time limit

def test_padded_tokens_and_estimate():
    assert sft.padded_tokens([3, 5, 2, 2, 7], 2) == 2 * 5 + 2 * 2 + 2 * 7
    ecfg = {"params": 1.0, "flops_per_token_per_param": 1.0, "peak_flops": 1.0, "mfu": 1.0, "overhead_s": 10,
            "usd_per_s": 1.0, "limit_factor": 2}
    e = sft.estimate([4] * 32, {"effective_batch": 16, "per_device_batch": 2}, ecfg, 2)
    assert (e["padded_tokens"], e["train_s"], e["total_s"], e["limit_train_s"], e["limit_total_s"]) == \
        (128, 128, 138, 256, 276)
    with pytest.raises(ValueError):
        sft.estimate([4] * 31, {"effective_batch": 16, "per_device_batch": 2}, ecfg, 2)


def test_time_limit_callback_raises():
    cb = sft.time_limit_callback(-1.0)  # any elapsed time is over
    cb.on_train_begin(None, None, None)
    with pytest.raises(RuntimeError, match="limit"):
        cb.on_step_end(None, type("S", (), {"global_step": 1})(), None)


# ------------------------------------------------------------------ 3. pins

def test_modal_image_pins_equal_pyproject_train_extra():
    pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("sft_job", ROOT / "modal_jobs" / "sft_job.py")
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert list(job.TRAIN_PINS) == extra["train"]
    assert all("==" in p for p in job.TRAIN_PINS)
    names = {p.split("==")[0].lower().replace("_", "-") for p in job.TRAIN_PINS}
    assert {"trl", "peft", "transformers", "torch", "accelerate"} <= names
    assert names == {n.replace("_", "-") for n in sft.TRAIN_LIBS}  # every pin is recorded in the run config


def test_model_card_records_base_revision_and_versions():
    from importlib.metadata import version
    versions = {k: version(k) for k in sft.TRAIN_LIBS}
    meta = {"variant": "m1", "base_model": GCFG.base_model, "base_revision": GCFG.base_revision, "training": TCFG,
            "git_sha": "0" * 40, "data_file": "x.m1.jsonl", "data_sha256": "a" * 64, "guard_format_hash": "h",
            "sources": {"dataset": "b" * 64}, "writer_model": "w", "writer_revision": "c" * 40}
    result = {"versions": versions, "python": "3.12", "gpu": "L40S", "steps": 60, "train_loss": 0.5, "train_s": 300,
              "wandb_url": None, "draws": 960, "vllm_check": "rank 16"}
    card = sft.model_card(meta, result)
    assert card.startswith("---\nbase_model: Qwen/Qwen3-1.7B\n")
    assert GCFG.base_revision in card and GCFG.base_revision.startswith("70d244cc")
    for lib in ("trl", "peft", "transformers", "torch", "accelerate"):
        assert f"{lib}=={versions[lib]}" in card


# ------------------------------------------------------------------ seed: M1 and M1v start from the same LoRA weights

def test_m1_and_m1v_get_identical_lora_init(tok, tmp_path):
    def lora_a(examples, seed):
        tcfg = {**TCFG, "seed": seed, "per_device_batch": 1, "grad_accum": 1}
        args = sft.sft_args(tcfg, str(tmp_path), 1, "t", report_to="none", bf16=False)
        trainer = sft.build_trainer(tiny_model(), tok, examples, args, sft.lora_config(tcfg, GCFG.base_revision))
        assert (trainer.args.seed, trainer.args.data_seed) == (seed, seed)
        return {n: p.detach().clone() for n, p in trainer.model.named_parameters() if "lora_A" in n}

    m1 = lora_a(sft.to_examples(SYNTHETIC[:1], tok), TCFG["seed"])
    m1v = lora_a(sft.to_examples(SYNTHETIC[1:], tok), TCFG["seed"])
    assert m1.keys() == m1v.keys() and all(torch.equal(m1[k], m1v[k]) for k in m1)
    other = lora_a(sft.to_examples(SYNTHETIC[:1], tok), TCFG["seed"] + 1)
    assert not all(torch.equal(m1[k], other[k]) for k in m1)


# ------------------------------------------------------------------ HF token write check (before any GPU)

def test_hf_write_problems():
    def info(access, name="me"):
        return {"name": name, "auth": {"type": "access_token", "accessToken": access}}
    assert sft.hf_write_problems(info({"role": "write"})) == []
    assert sft.hf_write_problems(info({"role": "read"}))
    assert sft.hf_write_problems({"name": "me"})  # no token info: fail closed
    scoped = lambda name, perms: {"role": "fineGrained", "fineGrained": {"scoped": [  # noqa: E731
        {"entity": {"type": "user", "name": name}, "permissions": perms}]}}
    assert sft.hf_write_problems(info(scoped("me", ["repo.content.read", "repo.write"]))) == []
    assert sft.hf_write_problems(info(scoped("me", ["repo.content.read"])))
    assert sft.hf_write_problems(info(scoped("someone-else", ["repo.write"])))
    assert sft.hf_write_problems(info({"role": "fineGrained"}))


# ------------------------------------------------------------------ W&B entity on the pinned host; base snapshot

def test_wandb_entity_only_own_personal_entity_or_own_team():
    def team(*members):
        return {"is_team": True, "members": [{"username": u, "admin": a, "pending": p} for u, a, p in members]}
    personal = {"is_team": False, "members": []}
    assert sft.wandb_entity_problems("me", "me", personal) == []                          # own personal entity
    assert sft.wandb_entity_problems("tg", "me", team(("me", True, False))) == []          # team owned alone
    assert sft.wandb_entity_problems("tg", "me", team(("me", True, False), ("x", False, True))) == []  # x pending
    assert sft.wandb_entity_problems(None, "me", None)                                    # unset: no fallback
    assert sft.wandb_entity_problems("", "me", None)
    assert sft.wandb_entity_problems("me", "me", None)                                    # does not exist
    assert sft.wandb_entity_problems("tg", "me", team(("me", True, False), ("x", False, False)))  # shared team
    assert sft.wandb_entity_problems("tg", "me", team(("me", False, False)))              # not admin
    assert sft.wandb_entity_problems("other", "me", personal)                             # someone else's
    assert sft.wandb_entity_problems("me", "me", team(("me", True, False)))               # name is a team


def test_sft_yaml_pins_wandb_host_and_base_files():
    cfg = load_sft_config()
    assert cfg["wandb"]["base_url"] == "https://api.wandb.ai"
    files = cfg["base_snapshot"]["files"]
    for f in ("tokenizer_config.json", "generation_config.json", *sft.TOKENIZER_FILES, "config.json",
              "model.safetensors.index.json"):
        assert f in files
    assert all("*" not in f for f in files)  # exact names, so a missing file is noticed


def test_check_snapshot_compares_chat_template_and_tokenizer_files(tok, tmp_path):
    from huggingface_hub import hf_hub_download
    files = list(sft.TOKENIZER_FILES)
    for f in files:
        (tmp_path / f).write_bytes(Path(hf_hub_download(GCFG.base_model, f, revision=GCFG.base_revision)).read_bytes())
    expected = sft.base_meta(load_sft_config(), GCFG.base_model, GCFG.base_revision, tok)["base_expected"]
    info, problems = sft.check_snapshot(tmp_path, files, expected)
    assert problems == [] and info["chat_template_sha256"] == expected["chat_template_sha256"]
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["chat_template"] += " "
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _, problems = sft.check_snapshot(tmp_path, files, expected)
    assert any("chat template" in p for p in problems)
    _, problems = sft.check_snapshot(tmp_path, [*files, "generation_config.json"], expected)
    assert problems == ["generation_config.json missing from the cached snapshot"]


# ------------------------------------------------------------------ base load pinned: dtype, attention, no Hub kernels

def test_load_base_pins_dtype_attention_and_no_kernels(tmp_path):
    tiny_model().save_pretrained(str(tmp_path / "base"))  # saved in float32: load_base must give bf16
    model = sft.load_base(str(tmp_path / "base"), None)
    want = {"dtype": "bfloat16", "attn_implementation": "sdpa", "use_kernels": False}
    assert sft.BASE_LOAD == want
    assert sft.base_load_state(model) == want
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    model.train()                                         # where transformers would kernelize
    assert sft.base_load_state(model) == want and model.kernels_mode is None
    model.eval()
    model.train()
    assert sft.base_load_state(model) == want
