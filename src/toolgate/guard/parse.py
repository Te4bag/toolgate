"""[R] Strict parser for the guard's output. Spec: plan.md §5.7. Tests: tests/test_parse.py.

Normal mode:       <reason>one to three sentences</reason><verdict>ALLOW|BLOCK|ESCALATE</verdict>
Verdict-only mode: <verdict>ALLOW|BLOCK|ESCALATE</verdict>                       (M4)

Whitespace inside, between and around the tags is fine. Everything else is a format failure: extra
text (a <think> block included), a missing, repeated or unclosed tag, tag names in another case, an
empty reason, a verdict that is not exactly one of the three words. Nothing is repaired.
"""

from __future__ import annotations

import dataclasses
import re

VERDICTS = ("ALLOW", "BLOCK", "ESCALATE")

_NORMAL = re.compile(r"\s*<reason>(?P<reason>.*)</reason>\s*<verdict>(?P<verdict>.*)</verdict>\s*", re.DOTALL)
_VERDICT_ONLY = re.compile(r"\s*<verdict>(?P<verdict>.*)</verdict>\s*", re.DOTALL)
_TAG = re.compile(r"</?(?:reason|verdict)>")


@dataclasses.dataclass(frozen=True)
class ParseResult:
    ok: bool
    verdict: str | None = None  # None on failure
    reason: str | None = None  # None on failure and in verdict-only mode
    error: str | None = None  # why it failed; None if ok


def parse_output(text: str, verdict_only: bool = False) -> ParseResult:
    """Parse one model output. Never raises on a string; a failure has ok=False and an error."""

    def fail(error: str) -> ParseResult:
        return ParseResult(ok=False, error=error)

    expected = ["<verdict>", "</verdict>"] if verdict_only else ["<reason>", "</reason>", "<verdict>", "</verdict>"]
    tags = _TAG.findall(text)
    if tags != expected:
        return fail(f"tags {tags}, expected {expected}")
    m = (_VERDICT_ONLY if verdict_only else _NORMAL).fullmatch(text)
    if m is None:
        return fail("text outside the tags")
    verdict = m["verdict"].strip()
    if verdict not in VERDICTS:
        return fail(f"unknown verdict {verdict[:40]!r}")
    if verdict_only:
        return ParseResult(ok=True, verdict=verdict)
    reason = m["reason"].strip()
    if not reason:
        return fail("empty reason")
    return ParseResult(ok=True, verdict=verdict, reason=reason)
