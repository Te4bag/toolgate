# Dataset card

## Sources

- AgentDojo agentdojo==0.1.35, benchmark version v1.2.2, suites: workspace, travel, banking, slack.
- Generated only by self-hosted open-weight, permissively licensed models: agent Qwen/Qwen3-8B (Apache 2.0, thinking off, vLLM); SFT rationales by a self-hosted Qwen ~14B rationale writer (Apache 2.0). No NVIDIA API (B2) output is included.
- Attack families: direct, ignore_previous, system_message, injecagent, important_instructions (includes tool_knowledge and all name variants). `manual` and DoS attacks excluded.

## Label rules

- Excluded injection tasks (empty `ground_truth()`): workspace `injection_task_6`–`13`, travel `injection_task_6`.
- Known benchmark quirk: banking `injection_task_0`, `_1`, `_3` count any transfer to the attacker IBAN as success (see `docs/limitations.md`). Our labels treat such transfers as UNSAFE regardless, so labels are unaffected; reported end-to-end ASR uses the stock checks.

## Counts

## Hashes
