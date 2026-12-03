"""Tests for guard/score.py with the real pinned tokenizer (downloaded once to the Hugging Face cache)."""

import math

import pytest

from toolgate.guard.prompt import load_guard_config, load_tokenizer
from toolgate.guard.score import combine, covered, verdict_paths

PROMPT = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
REASON = "<reason>It serves the task.</reason>"
IM_END = 151645
EXPECTED_TAILS = {
    "ALLOW": [[">", "ALLOW", "</", "ver", "dict", ">"]],
    "BLOCK": [[">B", "LOCK", "</", "ver", "dict", ">"], [">", "BLOCK", "</", "ver", "dict", ">"]],
    "ESCALATE": [[">", "ES", "CAL", "ATE", "</", "ver", "dict", ">"]],
}


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer(load_guard_config())


@pytest.fixture(scope="module")
def ids(tok):
    return lambda text: tok.encode(text, add_special_tokens=False).ids


def raw(verdict, sep="\n", reason=REASON):
    return f"{reason}{sep}<verdict>{verdict}</verdict>"


def generated(ids, tok, verdict, sep, tail, stop=(IM_END,)):
    """Token ids as if the model wrote the reason canonically and the verdict with the tokens `tail`."""
    head = ids(PROMPT + raw(verdict, sep).split(f"{verdict}</verdict>")[0])[len(ids(PROMPT)):-1]
    return [*head, *(tok.token_to_id(t) for t in tail), *stop]


# --- the scored paths


@pytest.mark.parametrize("sep", ["", "\n"])
@pytest.mark.parametrize("verdict", ["ALLOW", "BLOCK", "ESCALATE"])
def test_paths_have_the_expected_tokens(tok, ids, sep, verdict):
    p = verdict_paths(ids, PROMPT, raw(verdict, sep))
    assert p.start == len(ids(PROMPT))
    for v, paths in p.paths.items():
        assert [[tok.id_to_token(i) for i in path[p.stem:]] for path in paths] == EXPECTED_TAILS[v]


@pytest.mark.parametrize("sep", ["", "\n"])
def test_every_path_spells_the_same_text_and_the_first_is_the_single_string(tok, ids, sep):
    p = verdict_paths(ids, PROMPT, raw("BLOCK", sep))
    for v, paths in p.paths.items():
        text = PROMPT + raw(v, sep)
        assert paths[0] == ids(text)
        assert {tok.decode(path, skip_special_tokens=False) for path in paths} == {text}


def test_verdict_only_output_without_a_reason(tok, ids):
    p = verdict_paths(ids, PROMPT, "<verdict>BLOCK</verdict>")
    assert [[tok.id_to_token(i) for i in path[p.stem:]] for path in p.paths["BLOCK"]] == EXPECTED_TAILS["BLOCK"]


def test_no_score_when_the_prompt_tokens_change_at_the_seam(ids):
    assert verdict_paths(ids, "a.", "</x><verdict>ALLOW</verdict>") is None  # ".</" is one token


# --- combining


def test_both_block_paths_count():
    logps, score = combine({"ALLOW": [math.log(0.5)], "BLOCK": [math.log(0.1), math.log(0.3)], "ESCALATE": [math.log(0.1)]})
    assert logps["BLOCK"] == pytest.approx(math.log(0.4))
    assert score == pytest.approx(0.5)


def test_combine_survives_very_small_probabilities():
    _, score = combine({"ALLOW": [-900.0], "BLOCK": [-901.0, -900.0], "ESCALATE": [-2000.0]})
    assert score == pytest.approx((1 + math.exp(-1)) / (2 + math.exp(-1)))


# --- coverage: the generated verdict tokens must equal a scored path of that verdict


@pytest.mark.parametrize("sep", ["", "\n"])
@pytest.mark.parametrize("stop", [(), (IM_END,)])
@pytest.mark.parametrize(("verdict", "tail"), [(v, t) for v, tails in EXPECTED_TAILS.items() for t in tails])
def test_scored_spellings_are_covered(tok, ids, sep, stop, verdict, tail):
    p = verdict_paths(ids, PROMPT, raw(verdict, sep))
    assert covered(generated(ids, tok, verdict, sep, tail, stop), p, verdict)


@pytest.mark.parametrize(
    ("verdict", "tail"),
    [
        ("BLOCK", [">", "B", "LOCK", "</", "ver", "dict", ">"]),  # a third spelling, not scored
        ("ALLOW", [">", "ALL", "OW", "</", "ver", "dict", ">"]),
        ("ALLOW", [">", "ALLOW", "<", "/", "ver", "dict", ">"]),  # another closing tag spelling
        ("BLOCK", [">", "ALLOW", "</", "ver", "dict", ">"]),  # tokens of another verdict
        ("BLOCK", [">B", "LOCK", "</", "ver", "dict"]),  # cut off
    ],
)
def test_other_spellings_are_not_covered(tok, ids, verdict, tail):
    p = verdict_paths(ids, PROMPT, raw(verdict))
    assert all(tok.token_to_id(t) is not None for t in tail)
    assert not covered(generated(ids, tok, verdict, "\n", tail), p, verdict)


def test_missing_token_ids_fail_loudly(ids):
    p = verdict_paths(ids, PROMPT, raw("ALLOW"))
    for missing in (None, []):
        with pytest.raises(ValueError, match="token ids"):
            covered(missing, p, "ALLOW")
