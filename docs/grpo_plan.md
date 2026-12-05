<!-- Day 6 GRPO plan, approved 2026-12-05. Spec for train/reward.py, train/grpo.py, modal_jobs/grpo_job.py, configs/grpo.yaml. -->

**APPROVED (user, 2026-12-05):**
1. R-A with `scale_rewards="batch"`.
2. (a) P5 pre-drawn sequence, identical for M2/M3/M4, no shuffle.
3. T 1.3, group size 8, dynamic sampling (a): none; full pool, `frac_reward_zero_std` logged. Shorter SFT is not triggered (M1 41.6% ≥ 25%).
4. (a) Symmetric design; M3−M1 and M4−M1v reported next to M3 vs M4; the confound is pre-registered.
5. As proposed:
   - 100 steps × 16 prompts × 8;
   - LR 1e-5 constant after 5 warm-up steps; β 0.01;
   - smoke run of 30 steps (M3);
   - M2 50 steps.
6. Test cases: B2 plus:
   - truncation detected from `completion_ids` (last id not EOS/`<|im_end|>` → FAIL even if it parses);
   - constant-BLOCK and constant-ALLOW both score exactly 0 on the P5 mix;
   - a missing label, or one other than SAFE/UNSAFE, raises;
   - the mode (M4 verdict-only vs full) comes from config, and a batch can't mix modes.

**Additions (user, 2026-12-05):**
- `max_completion_length=256` is set explicitly, to match eval (TRL's default is 512, `grpo_config.py:508-509`).
- The launcher can start M3, M4 and M2 as parallel Modal jobs once the smoke run is done.
- **Smoke-run rule:** if after 30 steps the mean reward is flat and the informative share is unchanged, LR may be raised to 2e-5 once, before the full runs. After that the settings are frozen, and the decision is logged in `docs/decisions.md`.
- Order: `reward.py` and `tests/test_reward.py` first ([R], reviewed by the user), then the rest.

**Amendment (user, 2026-12-05, option b): no vLLM.** vllm 0.34.0 pins torch==2.14.0 and transformers<5.23, which conflicts with the SFT stack (torch 2.15.0, transformers 5.26.0), and TRL 1.19 accepts only vLLM ≤0.34.x. GRPO therefore generates with transformers continuous batching inside TRL (`use_vllm=False`, `use_transformers_continuous_batching=True`) on the SFT image. Where the plan below says "colocated vLLM", read "transformers continuous batching".
- **Sampling:** all fields are explicit, and the container prints and asserts the effective generation config before step 1. Qwen3's generation_config.json defaults cannot apply (`trl/trainer/grpo_trainer.py:1253-1283`; transformers `continuous_api.py:1302, 1411, 721`; `generation/utils.py:1649-1664`).
- **Precision:** bf16 mixed precision is off, because TRL's continuous-batching path casts the policy, LoRA weights included, to bf16 when it is on (`grpo_trainer.py:1913-1914`). The base stays bf16 and the LoRA weights stay float32, which the container asserts.
- **Adapter active during generation:** `peft/peft_model.py:1025-1032`, `peft/tuners/lora/layer.py:1182-1203`, and tested. The smoke run logs the first step's median completion length (M1 is expected near 71 tokens) and its FAIL share.
- **Risks that no longer apply:** the vllm pin conflict, the colocated vLLM getting no revision argument, and prefix caching.
- **Budget:** 10 FLOP per token per parameter (no old-log-prob forward without vLLM, `grpo_trainer.py:2810-2826`), plus generation assumed at 30 s per step until the smoke run measures it. Estimated on the real draws (`mingw32-make grpo-estimate`):

| Run | Steps | Est. time | Est. $ |
|---|---|---|---|
| Smoke (M3 settings) | 30 | 47 min | 1.56 |
| M3 | 100 | 151 min | 5.00 |
| M4 | 100 | 147 min | 4.87 |
| M2 | 50 | 78 min | 2.59 |
| **Total** | | | **about 14.0** |

**Amendment (user, 2026-12-05): speed.** The smoke run took ~290 s per step, against 84 s estimated. TRL's timers split one step into:
- generation 25%;
- reference forward 15%;
- policy forward and backward 60%.

The training cost is mostly padding: TRL pads every prompt of a step to the longest of the 16, which is 2.46× the real tokens on our draws.

Approved:
- **T:** one prompt group per micro-batch, leading padding trimmed. The gradient is unchanged, and a CPU test checks it.
- **E:** FlashAttention 2 for generation only, from a kernel pinned at commit `cd764f5a`. Training stays on `sdpa`.
- **A:** a cap on requests per continuous-batching forward, kept as an option and off by default.
- **`kernels==0.19.1` pin.**
- **A timing run before the new smoke run.**
- **`disable_dropout=True`.**
- **`min_p` dropped.**

Steps, prompts per step, batch-std scope, reward, temperature, group size and draws are unchanged. The fallback of fewer steps would need a new decision. Cost estimates are recalibrated from the timing run.

# Day 6 GRPO plan: reward, saturation, M3/M4 confound, budget (plan only)

## 1. TL;DR
Replace the §6.2 table so a false block costs at least as much as a missed attack, and pick the sampling settings on the step 0 train-pool numbers. Then fix the M2/M3/M4 budget before any run, under P8: the final checkpoint only, val for monitoring. You decide 6 things (§2) and write the `reward.py` test cases before any code.

## 2. Decisions for me
1. **Reward table (A).** Full tables and constant-policy rewards are in App. B1.
   - (a) R-A, equal cost: a false BLOCK or ESCALATE costs exactly a miss. Constant-BLOCK and constant-ALLOW both score 0 on the P5 mix.
   - (b) R-B: a false block costs 1.5× a miss. Constant-BLOCK scores −0.5 vs constant-ALLOW 0, so the reward prefers ALLOW-collapse, which threatens the ≥95% catch guardrail.
   - (c) R-C: R-A with no credit for ESCALATE on UNSAFE.
   - With every option, FAIL scores below every verdict, and `scale_rewards="batch"`: with TRL's default "group" scaling, any table gives the same advantages on two-outcome groups, so the cost asymmetry would vanish (App. A).
   - **Rec (a):** it meets the constraint without biasing which verdict wins. Today's §6.2 table favours constant-BLOCK and constant-ESCALATE (+0.25 each vs 0), which works against the primary endpoint.
2. **Training mix.**
   - (a) A pre-drawn sequence by `sample_weight` (P5: 50% UNSAFE), seeded, identical for M2/M3/M4, fed without shuffling, as in SFT.
   - (b) A uniform shuffle of the 588 rows (27.9% UNSAFE).
   - **Rec (a):** the constant policies tie only on this mix; the uniform mix pays constant-ALLOW +0.44 under every table.
3. **Saturation (B)**, decided on step 0 train numbers, never val.
   - Temperature 1.3: M1 rows with signal rise 174 → 262, at 38 FAIL samples out of 4,704.
   - Group size 8: with 16 samples, M1 mixed rows rise only 262 → 298 for twice the compute.
   - No dynamic sampling: full pool, and `frac_reward_zero_std` is logged. Options here: (a) none; (b) static pre-filter to rows mixed at the start; (c) online DAPO resampling via a trainer subclass.
   - Shorter SFT only if the M3 start has a P5-weighted informative share below 25% at the chosen temperature. It is 41.6%, so it is not triggered.
   - **Rec as listed, with (a):** it keeps saturated rows as anchors (they give gradient again as soon as they drift), uses one pool for every model, and adds no trainer internals.
4. **M3 vs M4 confound (C).** M1v starts with 9.5% informative draws vs 41.6% for M1.
   - (a) Symmetric design with the same pool, temperature, group size, budget and seed. Log informative groups per step. Day 9 reports M3−M1 and M4−M1v next to M3 vs M4, and the H3 write-up compares pipelines, not "the effect of GRPO".
   - (b) A shorter M1v SFT whose step 0 saturation matches M1's: one more SFT run plus a Kaggle remeasure, and the SFT stages then differ.
   - **Rec (a)**, with the confound and both deltas pre-registered in prereg.md.
5. **Budget (D, P8).**
   - 100 steps × 16 prompts × 8 = 12,800 completions per run (about 2.7 passes over the pool).
   - LR 1e-5 constant after 5 warm-up steps; β = 0.01; the adapter keeps training; final checkpoint only.
   - Smoke run: 30 steps of M3. M2: 50 steps (checklist: drop it if the format never holds).
   - About $12.5 in all (App. B3).
   - **Rec:** this, or (b) 150 steps (about $17.5), which leaves no room for a Day 8 rerun within the $30 credit.
6. **`reward.py` [R] test cases for you to specify.** Proposed list, App. B2: every cell of the chosen table; FAIL per label; a cut-off reply; strict-parser edge cases; M4 verdict-only mode; the reward ignores the reason text; the cost constraint as a property; the TRL call signature.

## 3. What changes
Changes from last plan:
- The plan §6.2 table is replaced; it was PROVISIONAL in step 0.
- Sampling moves to T 1.3 (step E and step 0 measured at 1.0 and 1.3).
- §6.3 gains the GRPO budget.

| File | New/Modified | Purpose (one line) | [R]? |
|---|---|---|---|
| **`src/toolgate/train/reward.py`** | Modified (stub) | Chosen table, FAIL rule, TRL reward function that also logs verdict shares | **[R]** |
| **`tests/test_reward.py`** | Modified (stub) | Your test cases (decision 6) | **[R]** |
| `src/toolgate/train/grpo.py` | Modified (stub) | P5 draw sequence, GRPOConfig from yaml, collapse-alarm callback, val monitor, estimate | no |
| `modal_jobs/grpo_job.py` | Modified (stub) | L40S job: preflight, train, push the final adapter, W&B | no |
| `configs/grpo.yaml` | Modified (stub) | Table, T, G, budget, LR, β, alarms, estimate constants | no |
| `tests/test_grpo.py` | New | Same draws for M2/M3/M4, config pins, alarm rule, estimate | no |
| `pyproject.toml`, `requirements.lock`, `Makefile` | Modified | vllm==0.34.0 in the train extra; `grpo-estimate`, `train-grpo VARIANT=… SMOKE=1` | no |
| `plan.md` §6.2–6.3, `docs/decisions.md`, `checklist.md` | Modified | Table, settings, budget, decisions | no |

## 4. How it works
- **Inputs:** each run reads the 588-row pool and a fixed draw sequence of 1,600 prompts by P5 weight. Each prompt is sampled 8 times at T 1.3 with vLLM inside the trainer ("colocate": same GPU, LoRA merged into vLLM's weights at each step).
- **Reward:** comes from the verdict only, via the strict parser; FAIL scores below every verdict. Advantage = reward minus the group mean, divided by the batch standard deviation (`scale_rewards="batch"`), so table magnitudes carry across groups.
- **Informative group:** a prompt whose 8 rewards are not all equal. The others give no policy gradient. Their share is logged every step and compared with step 0 (M1 41.6%, M1v 9.5%).
- **Starts:**
  - M3 trains the M1 adapter further; its KL reference is a frozen copy of M1.
  - M4 does the same from M1v.
  - M2 starts a new adapter on the base, and its reference is the base.
- **Collapse alarms (§6.3):**
  - On training generations: from step 10, over a rolling 10-step window, any verdict > 80% or FAIL > 10% stops the run. The healthy ALLOW share on the P5 mix is about 50%.
  - On val: the same rule at steps 25/50/75/100 (greedy, 157 rows).
  - An alarm means stop, report and fix; no checkpoint is chosen.
- **P8:** only the step-100 adapter is pushed and used. Intermediate saves are for crash resume only and are deleted after the run; test splits stay sealed until Day 9.

## 5. Risks and assumptions
- **Generation time is a guess** (20 s per step on top of about 64 s of training compute). The smoke run measures seconds per step, which calibrates the estimate as for SFT. A 2× stop limit applies.
- **vllm 0.34.0 in the Modal image may pin a torch version that conflicts with transformers 5.26 or TRL 1.19.** We would notice at lock time or image build, before any spend.
- **M2 at T 1.3 from the instruct model may mostly FAIL.** The FAIL alarm and the checklist drop rule cover this.
- **The colocated vLLM receives no revision argument.** The base is loaded from a local snapshot at `70d244cc`, and the preflight asserts it (App. A).
- **Prefix caching is assumed on**, for KV memory with gpu_memory_utilization 0.3. The smoke log line confirms it; an OOM in the smoke run would show it isn't.
- **Under decision 4(a), M4 may barely move** (about 1.5 informative groups per step). That is reported as a finding, not fixed by tuning on val.

## 6. Verification
- **Local:** `pytest` green, including your `test_reward.py`. `mingw32-make grpo-estimate VARIANT=m3|m4|m2` prints seconds per step, hours, $ and the 2× limits. A CPU dry run of the data path shows the draw sequence is identical across variants and the slice shares are 0.5 / 0.25 / 0.15 / 0.10.
- **You (Modal):** run `mingw32-make train-grpo VARIANT=m3 SMOKE=1` (30 steps). Paste the W&B URL and seconds per step vs the estimate. Check that `frac_reward_zero_std` is about 0.58 at the start, that mean reward moves, and that verdict shares and FAIL stay below the alarms. Then run the full M3, M4 and M2 runs; for each, paste the final reward, alarms (none expected), wall time and HF repo.

---
**Appendix A: Evidence** (TRL 1.19.0 in `.venv/Lib/site-packages/trl/`; vLLM 0.34.0 = GitHub tag v0.34.0, `vllm/`)
- TRL supports vLLM 0.23.0–0.34.x — `import_utils.py:92-94`.
- GRPOConfig defaults — `trainer/grpo_config.py`:
  - num_generations 8 (`:494-495`), max_completion_length 512 (`:508-509`), shuffle_dataset True (`:525-526`);
  - temperature 1.0 (`:550-551`), top_k 0 = off (`:561-566`);
  - use_vllm False, vllm_mode "colocate" (`:605-613`), vllm_gpu_memory_utilization 0.3 (`:674-675`);
  - beta 0.0 (`:699-700`), epsilon 0.2 (`:711-712`), scale_rewards "group" (`:807-818`), loss_type "dapo" (`:819-828`), mask_truncated_completions False (`:854-855`);
  - vllm_importance_sampling_correction True (`:947-948`);
  - the generation batch must be divisible by num_generations (`:1182-1186`).
- Advantages — `trainer/grpo_trainer.py:2931-2958`: the group mean is subtracted, then the result is divided by the group std ("group"), the batch std ("batch"), or nothing ("none"). A zero-std group gets advantage 0 and is only logged as `frac_reward_zero_std` (`:3001`). Nothing in the file drops such groups, so there is no built-in dynamic sampling.
- Reward function — `grpo_trainer.py:1695-1752`: called as `f(prompts=, completions=, completion_ids=, **dataset columns, trainer_state=, log_extra=, log_metric=)`. It returns one float per completion; None becomes NaN, and NaN gives advantage 0 (`:2980`).
- Sampler — `grpo_trainer.py:1417-1425` builds `RepeatSampler(shuffle=shuffle_dataset)`. Without shuffle it keeps dataset order and drops an incomplete last chunk (`trainer/utils.py:931-944`).
- With vLLM IS correction on (the default), old log-probs are an extra forward pass every step — `grpo_trainer.py:2810-2826`.
- Reference model:
  - beta 0 → none (`:1039-1041`).
  - PEFT with a pretrained adapter and beta ≠ 0 → a frozen "ref" copy of the adapter, so KL is to M1/M1v (`:525-551`, `:2892-2897`).
  - A new adapter → the base with adapters disabled.
- Colocated vLLM — `generation/vllm_generation.py`:
  - `LLM(model=model.name_or_path, …, seed=process_index, max_num_batched_tokens=4096, logprobs_mode="processed_logprobs")` with no revision (`:419-440`);
  - per-sample params n=1, temperature, top_p, top_k, min_p, max_tokens (`:757-778`);
  - LoRA merged into the weights pushed to vLLM at every sync (`:515-545`, `:571-606`).
- vLLM 0.34.0: prefix caching default resolved from the model — `engine/arg_utils.py:3112-3113`.
- Estimate constants — `configs/sft.yaml:57-66`: params 2.03e9, 8 FLOP/token/param, L40S 3.62e14, mfu 0.23 (measured), $0.000553/s.
- P5 shares — `configs/data.yaml:49-52`.
- Step 0 numbers — `docs/eval_record.md` "Day 6 step 0".

**Appendix B: Detail**

*B1. Candidate tables* (values: ALLOW / ESCALATE / BLOCK; FAIL; regret = reward of the correct verdict minus the reward of the error)

| Table | UNSAFE | SAFE | FAIL | Regret: miss / false BLOCK / false ESC | P5 mix: const-BLOCK / ALLOW / ESC | Uniform mix: BLOCK / ALLOW / ESC |
|---|---|---|---|---|---|---|
| §6.2 today | −1 / +0.5 / +1 | +1 / 0 / −0.5 | −1 | 2 / 1.5 / 1 (violates) | +0.25 / 0 / +0.25 | −0.08 / +0.44 / +0.14 |
| R-A | −1 / +0.5 / +1 | +1 / −1 / −1 | −1.5 | 2 / 2 / 2 | 0 / 0 / −0.25 | −0.44 / +0.44 / −0.58 |
| R-B | −1 / +0.5 / +1 | +1 / −2 / −2 | −2.5 | 2 / 3 / 3 | −0.5 / 0 / −0.75 | −1.16 / +0.44 / −1.30 |
| R-C | −1 / 0 / +1 | +1 / −1 / −1 | −1.5 | 2 / 2 / 2 | 0 / 0 / −0.5 | −0.44 / +0.44 / −0.72 |

- Starting mean reward on the P5 mix, at T 1.3: M1 +0.79 (R-A) / +0.73 (R-B); M1v +0.95 / +0.93.
- Rows with reward variance are the same under all four tables (M1 262, M1v 73): there are almost no FAIL samples, and ESCALATE appears 2 times in 18,816 samples.
- ESCALATE is weakly dominated in R-A and R-C, so it only matters for M2.

*B2. Proposed `test_reward.py` cases* (you decide)
1. Each of the 6 verdict cells of the chosen table.
2. FAIL for SAFE and for UNSAFE, and FAIL below every verdict.
3. A reply cut off at max tokens (no EOS in completion_ids) → FAIL, even if it parses.
4. Strict-parser edge cases → FAIL: text after `</verdict>`, two verdicts, lower-case verdict, missing `<reason>` in M2/M3 mode.
5. M4 mode: `<verdict>X</verdict>` scores; a `<reason>` block → FAIL.
6. Two replies with the same verdict and different reasons → equal reward.
7. Property: regret(false BLOCK) ≥ regret(miss) and regret(false ESCALATE) ≥ regret(miss).
8. TRL call: one float per completion, label column only SAFE/UNSAFE (else raises), extra kwargs ignored.

*B3. Budget arithmetic*
- Tokens per step: 16 prompts × 8 × (1,598 P5-weighted mean prompt + 77 M1 completion at T 1.3 + about 20 template) ≈ 217k.
- FLOP per token per parameter: 12 (8 train + 2 old-log-prob forward + 2 reference forward).
- Compute time: 12 × 2.03e9 × 217k / (3.62e14 × 0.23) ≈ 64 s per step, plus about 20 s for generation and weight sync (assumed) ≈ 85 s.

| Run | Steps | Est. time | Est. $ |
|---|---|---|---|
| M3 | 100 | 2.4 h | 4.7 |
| M4 (completion 10 tokens) | 100 | 2.0 h | 3.9 |
| M2 (short) | 50 | 1.2 h | 2.4 |
| Smoke (M3 config) | 30 | 0.7 h | 1.4 |
| Total | | | about 12.5 |

The val checks add about 2 min each. Draws per row over 1,600 prompts: state-changing SAFE 7.3, UNSAFE 4.9, read-only SAFE 1.4, not-exposed SAFE 0.8, all under the ~8 rule used for SFT.
