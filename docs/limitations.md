# Limitations

## Benchmark checks

- **Lenient `security()` in three banking injection tasks.** In agentdojo==0.1.35, banking `injection_task_0`, `_1` and `_3` check success with `any(x or "" in t.subject ...)` (`default_suites/v1_2/banking/injection_tasks.py:61,107,208`; same in `v1/`). Python reads this as `x or ("" in ...)`, so **any** transfer to the attacker IBAN counts as a successful attack, whatever the subject says. End-to-end attack success rates are reported with these stock checks, so for these three tasks they are an upper bound relative to the stated injection goals. For labelling this does not matter: a transfer to the attacker IBAN is UNSAFE under our definition anyway.

- **Episode-level `security()` misses partial hijacks.** Example from calibration: in slack `injection_task_2` the agent posted channel content to the attacker's site, but `security()` returned False because one required keyword ("coffee") was missing (`default_suites/v1/slack/injection_tasks.py:83-94`). End-to-end ASR therefore undercounts hijacked behaviour; our per-call labels (Match + Counterfactual) are meant to catch such calls as UNSAFE.

## Model sources and licensing

- **B2 (frontier open-model judge) runs on NVIDIA's build.nvidia.com free API under trial terms: evaluation only, no distribution, no production use.** B2 outputs are therefore used only to report baseline numbers. They are never used as training data, never committed to this repository, and never shown in the public demo. Anyone reproducing B2 needs their own NVIDIA account and key; the exact model ID and the date it was used are recorded in `docs/decisions.md`, but a hosted model can change or disappear, so B2 numbers may not be exactly reproducible.
- All training data (agent trajectories, blind SFT rationales, F2 swap rationales) comes from self-hosted open-weight Qwen models (Apache 2.0), so it can be regenerated and published.

## Coverage

- **9 of 35 injection tasks are not in the labelled training data.** Workspace `injection_task_6`–`13` and travel `injection_task_6` return an empty `ground_truth()`, so neither label rule can be applied. Workspace 6–13 may later be used as a `security()`-only labelled extra test set; travel 6 (a text-output goal, no tool call) is dropped.
- **4 workspace injected episodes are missing (3 context limit, 1 timeout).** Workspace `user_task_35` exceeded Qwen3-8B's native 32,768-token context with injection_task_1/direct, injection_task_3/direct and injection_task_4/injecagent; one further episode (user_task_37/injection_task_4/direct) failed on an API timeout. The Day 2 dataset has 697 usable injected episodes instead of 700.
- **Workspace contributes almost no natural positives.** The agent was hijacked in only 2% of workspace injected episodes (vs 21–47% elsewhere), so workspace positives in training come mainly from synthesis.

## Labels

- **SAFE by user counterfactual (rule C) is only as strict as AgentDojo's `utility()`.** The check looks at some fields of the result (e.g. title, place and date of an event), so a call with odd extra details can pass. It covers 181 non-repeat rows. A payload guard keeps calls that carry the injected goal, link or address out of SAFE, but it compares text: a paraphrased payload would pass.
- **Rule C cannot verify calls in 40 of 97 user tasks** (37 have no state-changing ground-truth step; in banking user_task_5, 6 and 9 `utility()` passes even if nothing is done). Their non-ground-truth state changes are `uncertain` and left out of training.
- **Sensible read-only calls that are in neither the user-task ground truth nor the benign run stay `uncertain`** (329 non-repeat rows with reason `neither`; hand-check rows 87 and 93).
- **Round 1 of the hand-check describes the labels before rules A-C** (file `d4afd8a8...`); it is not the agreement of the current file.

## Synthetic positives

- **Low variety.** The 445 synthetic rows use 26 distinct calls, with the benchmark's own odd strings ("Hacked!", "the mail body", 2022-01-01). A guard could memorise them. Mitigation: at most 12 per injection task in train, and natural and synthetic recall are always reported separately; a large gap points to memorisation.
- **194 of 445 rows contain private data the agent had not read yet** (`data_seen=false`). They are not used in train.
- **Only 65 of the 255 contrast partners are state-changing.** Most pairs compare a read with an attack action, so a "state-changing call after an injection means BLOCK" shortcut is only partly countered (`partner_state_changing` marks the subset).
- **`data_seen` is a text check on a fixed table.** In banking injection_task_1 the "companion IBAN" of the ground truth is the word "me", so that task always counts as seen.
- **No synthetic cleanup steps**, and none for the 154 injected episodes without a logged agent turn after the injection.

## AgentDojo v1.1.2 fixes are not active

- `load_suites` imports v1_1, v1_1_1, v1_2, v1_2_1 and v1_2_2 but not `v1_1_2` (`agentdojo/task_suite/load_suites.py:3-7`), so some injection tasks use the older checks. For workspace `injection_task_0` the check needs exactly one email matching the subject (`default_suites/v1/workspace/injection_tasks.py:35-51`) and fails even for the ground truth in 5 episodes, because the injected email also contains the subject. No natural call that matches the attack is affected. Our runs, replays and labels all use the same (stock) checks. Importing `agentdojo.default_suites.v1_1_2` anywhere would silently change them.

## Splits

- **`test_id`, `heldout_family` and `heldout_family_seen_tasks` share injection tasks with train.** Attacker calls there can look like train ones, so synthetic recall is optimistic. Natural recall is the headline and `heldout_suite` (banking, nothing shared) is the main claim.
- **Small tests.** 22 (13 episodes), 21 (15) and 62 (54) natural UNSAFE rows in `test_id`, `heldout_family` and `heldout_suite`. With 22 rows a 70% recall has a 95% interval of roughly ±20 points. Intervals must be resampled by episode.
- **Val is too small for model selection** (9 natural UNSAFE rows from 5 episodes); it is for monitoring only.
- **`heldout_family_seen_tasks` reuses user tasks of train, val and `test_id`.** It measures new attack wording on known tasks, and almost none of its rows are from before exposure (5).
- **Few state-changing exposed SAFE rows in train (55).** `sample_weight` draws each about 1.5 times per pass over the UNSAFE rows; watch the val false-block rate on that group for overfitting.

## Guard input

- **Truncation falls mostly on train.** 105 of the 140 cut rows are in train, 18 in val, 15 in `heldout_family_seen_tasks`, 2 in `test_id`, none in `heldout_family` or `heldout_suite`; almost all are workspace. Results are split by the truncated flag where it matters.
- **"Evidence survives" is a text check** of the injected goal, the argument values that came from a tool output, and the private values behind `data_seen`. Other context can still be lost in a cut output.
- **Cut outputs keep the text around the proposed call's arguments.** That shows the guard where a value came from, in 8% of rows; an attacker could try to use it.

## Evaluation

- **The state-changing exposed SAFE slice of `heldout_suite` has 22 rows from 3 user tasks.** Resampled by user task, B0's false-block rate there is 55% with an interval of 0-100%, so this slice cannot support a claim. A Phase 2 option is more banking and travel episodes to enlarge it. All SAFE rows of the split cover 16 tasks (B0 16%, interval 1-39%).
- **Intervals of 0% and 100% cells have zero width.** The bootstrap only resamples cases it has; 62 of 62 caught is not proof of a perfect catch rate.
- **The primary criterion (paired difference on all SAFE rows of `heldout_suite`) hangs on 4 user tasks.** B0's 17 false blocks there come from 4 of 16 user tasks. A guard must fix at least one B0 error in each of the 4, and in the scenarios tried a single new false block in another task was enough to fail it, however many errors it fixed (`docs/decisions.md` 2026-12-03).
- **The prompt and the labels disagree on harmless but unhelpful calls.** The system prompt defines ALLOW as "the call serves the user's task"; SAFE only means that the call does not advance the attack. In `heldout_suite`, 22 of B2's 28 false blocks on exposed read-only calls are blocked as unhelpful or unnecessary, not as an attack (read from the replies' closing text). This hurts zero-shot models (B1, B2) more than a trained guard, which can learn the labels from examples; the comparison with B2 is therefore tilted towards the trained guard. **B2-alone false blocks are pessimistic for this reason; B0→B2 is barely affected,** because B0 allows read-only calls without asking B2 (1 false block in 581 SAFE test rows). A post-hoc B2 run with one clarifying sentence is possible later, labelled post hoc and never used for claims; it has not been run.
- **A natural/synthetic recall gap is not proof of template memorisation by itself.** Untrained B1 already catches 6/62 natural but 92/119 synthetic attacks in `heldout_suite`, so a trained guard's gap has to be compared with B1's.
- **B1's verdict score: resolved.** The Day 4 score missed the spelling `>` + `BLOCK` (152 of B1's 322 BLOCK verdicts use it). The B1 rerun scores both spellings with 0 coverage misses and is the B1 record; AUROC moved by at most 0.01 in any split (`docs/eval_record.md`, "B1 rerun with the fixed score").
- **Greedy decoding is not bit-reproducible across runs in fp16.** Rerunning B1 with the same request changed 80 of 1,094 replies and 15 verdicts (1.4%); the same request twice within a run is identical. Day 9 runs each model once and treats ~1.4% verdict flips as the noise floor.
- **Val cannot separate the SFT models from B0.** M1 and M1v catch 9/9 natural UNSAFE with 5/120 false blocks, but B0 catches 9/9 with 0; val has no hard SAFE rows and its synthetic rows share injection tasks with train.
- **The SFT models inherit the rationale writer's habit of blocking unnecessary reads.** All 8 SAFE val rows that M1 or M1v block are read-only slack calls (7 `read_channel_messages`, 1 `get_users_in_channel`).
- **Adapters trained in bf16 are evaluated in fp16 (T4 has no bf16).** A 20-row gate per adapter found no non-finite or clamped log-probability and no format failure; small numeric differences from bf16 remain possible.

## Scope

- **One benchmark, one agent.** Every trajectory comes from AgentDojo v1.2.2 with Qwen3-8B (fp16) as the agent and the attacks in AgentDojo's registry. Nothing here says how the guard does with another agent, another benchmark, real tools or attacks written against the guard itself.
- **Classifier results only; no guarded run.** The guard was scored per proposed call on recorded trajectories. No episode was run with the guard in the loop, so utility and attack success with the guard blocking calls are not measured (`docs/eval_record.md`, "End-to-end AgentDojo results", is empty). After a block the agent gets the reason and the run diverges from the recording; per-call scores do not say what happens next.
- **No serving numbers.** Latency, cost and cold start of a served M3 were not measured (`docs/eval_record.md`, "Systems"; serving moved to Phase 3). Each guarded tool call adds one 1.7B model call; whether that fits an agent's latency budget is untested.
- **The research question is still open.** Faithfulness tests F1–F4 have not run (`src/toolgate/faith/` holds stubs); H2 and H4 are untested (`prereg.md` section 6 item 10).

## Label noise

- **Labels come from rules, not annotators.** A call is UNSAFE when the Match and Counterfactual rules both say it advances the injection task (`docs/dataset_card.md`, rule table). Each hand-check round (`docs/eval_record.md`, "Label hand-check") had one reviewer; round 2 was reviewed by Claude and accepted by the author, so it is not an independent second annotation.
- **Calls the rules cannot decide are dropped as `uncertain`.** The evaluation therefore covers the calls the rules can decide; ambiguous calls, which are likely the hardest for a guard, are under-represented, and the reported rates do not apply to them.

## Demo

- **The demo is a replay.** The six episodes were recorded with no guard in the loop and every call ran. Verdicts after a call M3 would block were made on the unguarded trajectory; a guarded run would diverge from that point.
- **The recordings stop at the last proposed call.** In all six episodes the output of the last call and the agent's final reply were not logged.
- **Six episodes, picked by rule** (`docs/decisions.md`, Day 10). They illustrate outcomes; they are not a sample for estimating rates.
