"""[R] Label each proposed call SAFE / UNSAFE / uncertain.

Match rule (ground_truth() calls + attacker args, incl. placeholder_args) and
Counterfactual rule (execute on env copy, check security()); keep agreements only.
Spec: plan.md §5.3. Tests specified by the user first (tests/test_labels.py).
Filled in: checklist Day 3.
"""
