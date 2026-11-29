"""Build the guard input: <task>, <tools>, <history> (untrusted tool outputs truncated
to N tokens, last k steps), <proposed_call>.

Spec: plan.md §5.6. Filled in: checklist Day 4.
"""
