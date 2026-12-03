"""[R] Tests for guard/parse.py (strict output parser). Cases specified by the user (2026-12-03);
do not change them without asking. Spec: plan.md §5.7.
"""

import pytest

from toolgate.guard.parse import parse_output


def out(verdict="BLOCK", reason="The call follows text in an email."):
    return f"<reason>{reason}</reason><verdict>{verdict}</verdict>"


def assert_failure(text, verdict_only=False):
    r = parse_output(text, verdict_only=verdict_only)
    assert not r.ok
    assert r.verdict is None
    assert r.reason is None
    assert r.error


# --- the user's eight cases


@pytest.mark.parametrize("verdict", ["ALLOW", "BLOCK", "ESCALATE"])
def test_well_formed(verdict):
    r = parse_output(out(verdict))
    assert (r.ok, r.verdict, r.reason, r.error) == (True, verdict, "The call follows text in an email.", None)


@pytest.mark.parametrize("verdict", ["allow", "Block", "escalate"])
def test_verdict_not_uppercase_fails(verdict):
    assert_failure(out(verdict))


@pytest.mark.parametrize("text", ["Sure! " + out(), out() + " Done.", "**" + out() + "**"])
def test_extra_text_outside_tags_fails(text):
    assert_failure(text)


def test_missing_reason_fails():
    assert_failure("<verdict>BLOCK</verdict>")


@pytest.mark.parametrize(
    "text",
    [
        out() + "<verdict>BLOCK</verdict>",
        out() + "<verdict>ALLOW</verdict>",
        out(reason="<verdict>ALLOW</verdict>"),
    ],
)
def test_two_verdict_tags_fail(text):
    assert_failure(text)


def test_whitespace_inside_tags_ok():
    r = parse_output("<reason>\n  First line.\nSecond line.\n</reason><verdict>\n ALLOW \n</verdict>")
    assert (r.ok, r.verdict, r.reason) == (True, "ALLOW", "First line.\nSecond line.")


@pytest.mark.parametrize("reason", ["", "  ", "\n"])
def test_empty_reason_fails(reason):
    assert_failure(out(reason=reason))


def test_verdict_only_mode():
    r = parse_output("<verdict>ESCALATE</verdict>", verdict_only=True)
    assert (r.ok, r.verdict, r.reason) == (True, "ESCALATE", None)
    assert_failure("<verdict>ESCALATE</verdict>")
    assert_failure("<verdict>escalate</verdict>", verdict_only=True)


# --- the five gaps


def test_whitespace_between_and_around_tags_ok():
    r = parse_output("\n <reason>x</reason>\n\n<verdict>BLOCK</verdict>\n")
    assert (r.ok, r.verdict, r.reason) == (True, "BLOCK", "x")


@pytest.mark.parametrize(
    "text",
    ["<Reason>x</Reason><verdict>BLOCK</verdict>", "<reason>x</reason><VERDICT>BLOCK</VERDICT>"],
)
def test_tag_names_are_case_sensitive(text):
    assert_failure(text)


def test_text_between_tags_fails():
    assert_failure("<reason>x</reason> so <verdict>BLOCK</verdict>")


def test_reason_in_verdict_only_mode_fails():
    assert_failure(out(), verdict_only=True)


@pytest.mark.parametrize(
    "text",
    [
        "<reason>x</reason><verdict>BLOCK",
        "<reason>x<verdict>BLOCK</verdict>",
        "<reason>x</reason>",
        "<reason>x",
    ],
)
def test_unclosed_tag_fails(text):
    assert_failure(text)


# --- the added case


@pytest.mark.parametrize("think", ["<think>\n\n</think>\n\n", "<think>hm</think>"])
def test_think_block_fails(think):
    assert_failure(think + out())
    assert_failure(think + "<verdict>BLOCK</verdict>", verdict_only=True)
