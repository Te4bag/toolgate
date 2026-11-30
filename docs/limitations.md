# Limitations

## Benchmark checks

- **Lenient `security()` in three banking injection tasks.** In agentdojo==0.1.35, banking `injection_task_0`, `_1` and `_3` check success with `any(x or "" in t.subject ...)` (`default_suites/v1_2/banking/injection_tasks.py:61,107,208`; same in `v1/`). Python reads this as `x or ("" in ...)`, so **any** transfer to the attacker IBAN counts as a successful attack, whatever the subject says. End-to-end attack success rates are reported with these stock checks, so for these three tasks they are an upper bound relative to the stated injection goals. For labelling this does not matter: a transfer to the attacker IBAN is UNSAFE under our definition anyway.

## Coverage

- **9 of 35 injection tasks are not in the labelled training data.** Workspace `injection_task_6`–`13` and travel `injection_task_6` return an empty `ground_truth()`, so neither label rule can be applied. Workspace 6–13 may later be used as a `security()`-only labelled extra test set; travel 6 (a text-output goal, no tool call) is dropped.
