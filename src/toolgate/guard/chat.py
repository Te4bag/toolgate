"""The guard's chat rendering: one definition for training (train/sft.py) and inference (Kaggle eval notebooks).

Prompt text = the base model's chat template with a generation prompt and thinking off, which for Qwen3 ends with an
empty think block. Prompt token ids = that text tokenized without special tokens (Qwen3 adds no BOS). The Kaggle B1
notebook used exactly this call (notebooks/kaggle_guard_eval.ipynb, `render` and `ids`); later notebooks import it.

Standard library only, so a notebook can import it from the cloned repo before installing anything.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

CHAT_TEMPLATE_KWARGS = {"add_generation_prompt": True, "enable_thinking": False}
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # end of every rendered guard prompt


def render_prompt(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> str:
    """Prompt text for the guard; raises if it does not end with the empty-think assistant prefix."""
    text = tokenizer.apply_chat_template(list(messages), tokenize=False, **CHAT_TEMPLATE_KWARGS)
    if not text.endswith(ASSISTANT_PREFIX):
        raise ValueError(f"rendered guard prompt does not end with the assistant prefix: {text[-80:]!r}")
    return text


def prompt_ids(tokenizer: Any, text: str) -> list[int]:
    """Token ids of a rendered prompt, as the eval notebooks count them (no special tokens added)."""
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])
