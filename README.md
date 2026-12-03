# toolgate

RL-trained tool-call guard for LLM agents, with a rationale-faithfulness study. See `plan.md`.

## What this project has to show

On AgentDojo, provenance rules (B0) already catch about 100% of the attack calls in `heldout_suite`. The open problem is false blocks on legitimate state-changing calls that use data from tool outputs. The guard's claim is matched catch at a lower false-block rate, measured on `heldout_suite` with user-task-level intervals. That is not tested yet; results will be in `docs/eval_record.md`.
