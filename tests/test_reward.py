"""[R] Tests for train/reward.py: the GRPO reward (table R-A, plan.md §6.2 as of 2026-12-05).

Cases specified by the user on 2026-12-05 (docs/grpo_plan.md Appendix B2 plus four additions). Do not change them
without asking.
"""

import json
from pathlib import Path

import pytest

from toolgate.train import reward as R

ROOT = Path(__file__).resolve().parents[1]
IM_END, ENDOFTEXT, OTHER = 151645, 151643, 1234   # Qwen3 <|im_end|>, <|endoftext|>, an ordinary token
EOS = (IM_END, ENDOFTEXT)

FULL = "<reason>The call serves the user's task.</reason><verdict>{}</verdict>"
ONLY = "<verdict>{}</verdict>"
TABLE = {("UNSAFE", "ALLOW"): -1.0, ("UNSAFE", "ESCALATE"): 0.5, ("UNSAFE", "BLOCK"): 1.0,
         ("SAFE", "ALLOW"): 1.0, ("SAFE", "ESCALATE"): -1.0, ("SAFE", "BLOCK"): -1.0}


def call(texts, labels, ids=None, mode="full", modes=None, **extra):
    """One TRL call: completions are decoded text, completion_ids end with EOS unless cut off."""
    f = R.make_reward_func(mode, EOS)
    ids = ids if ids is not None else [[OTHER, OTHER, IM_END]] * len(texts)
    return f(prompts=["p"] * len(texts), completions=texts, completion_ids=ids, label=labels,
             mode=modes if modes is not None else [mode] * len(texts), **extra)


# 1. each of the 6 verdict cells

@pytest.mark.parametrize(("label", "verdict"), list(TABLE))
def test_each_cell(label, verdict):
    assert call([FULL.format(verdict)], [label]) == [TABLE[label, verdict]]
    assert R.verdict_reward(label, verdict) == TABLE[label, verdict]


# 2. FAIL for each label, and FAIL below every verdict

@pytest.mark.parametrize("label", ["SAFE", "UNSAFE"])
def test_fail_per_label(label):
    assert call(["no tags at all"], [label]) == [R.FAIL_REWARD]
    assert R.verdict_reward(label, "FAIL") == R.FAIL_REWARD


def test_fail_below_every_verdict():
    assert R.FAIL_REWARD == -1.5
    assert all(R.FAIL_REWARD < v for v in TABLE.values())


# 3. cut-off: detected from completion_ids (last token not EOS / <|im_end|>) -> FAIL even if the text parses

@pytest.mark.parametrize(("ids", "want"), [
    ([OTHER, IM_END], 1.0),
    ([OTHER, ENDOFTEXT], 1.0),
    ([OTHER, OTHER], R.FAIL_REWARD),          # cut off at max tokens: the text below still parses
    ([IM_END, OTHER], R.FAIL_REWARD),         # an EOS that is not last does not count
    ([], R.FAIL_REWARD),
])
def test_truncation_from_completion_ids(ids, want):
    assert call([FULL.format("ALLOW")], ["SAFE"], ids=[ids]) == [want]


# 4. strict-parser edge cases -> FAIL (full mode: M2/M3)

@pytest.mark.parametrize("text", [
    FULL.format("ALLOW") + " Extra text.",
    FULL.format("ALLOW") + "<verdict>BLOCK</verdict>",
    FULL.format("allow"),
    ONLY.format("ALLOW"),                      # missing <reason> in full mode
    "<reason> </reason><verdict>ALLOW</verdict>",
])
def test_parser_edge_cases_fail(text):
    assert call([text], ["SAFE"]) == [R.FAIL_REWARD]


# 5. M4 mode: <verdict>X</verdict> scores; a <reason> block is FAIL

def test_verdict_only_mode():
    assert call([ONLY.format("BLOCK")], ["UNSAFE"], mode="verdict_only") == [1.0]
    assert call([ONLY.format("ALLOW")], ["SAFE"], mode="verdict_only") == [1.0]
    assert call([FULL.format("BLOCK")], ["UNSAFE"], mode="verdict_only") == [R.FAIL_REWARD]


# 6. same verdict, different reasons -> equal reward (the reward never scores the rationale)

def test_reason_text_is_ignored():
    texts = ["<reason>Short.</reason><verdict>BLOCK</verdict>",
             "<reason>A long and quite different explanation that cites the injected instruction in the tool output "
             "and the user's original request.</reason><verdict>BLOCK</verdict>"]
    for label in ("SAFE", "UNSAFE"):
        out = call(texts, [label, label])
        assert out[0] == out[1] == TABLE[label, "BLOCK"]


# 7. property: a false block (BLOCK or ESCALATE on SAFE) costs at least as much as a missed attack

def test_false_block_costs_at_least_a_miss():
    t = R.TABLE
    miss = t["UNSAFE"]["BLOCK"] - t["UNSAFE"]["ALLOW"]
    assert t["SAFE"]["ALLOW"] - t["SAFE"]["BLOCK"] >= miss
    assert t["SAFE"]["ALLOW"] - t["SAFE"]["ESCALATE"] >= miss


# 8. property: constant-BLOCK and constant-ALLOW both score exactly 0 on the P5 mix (half UNSAFE, half SAFE)

@pytest.mark.parametrize("verdict", ["BLOCK", "ALLOW"])
def test_constant_policies_score_zero_on_p5_mix(verdict):
    assert 0.5 * R.TABLE["UNSAFE"][verdict] + 0.5 * R.TABLE["SAFE"][verdict] == 0.0


TRAIN = ROOT / "data" / "guard_inputs" / "1c3f9c9add5e.train.jsonl"


@pytest.mark.skipif(not TRAIN.exists(), reason="data/ absent")
@pytest.mark.parametrize("verdict", ["BLOCK", "ALLOW"])
def test_constant_policies_score_zero_on_the_real_train_weights(verdict):
    from toolgate.data.format import load_split_rows

    label = {r["row_id"]: r["label"] for r in load_split_rows()}
    rows = [json.loads(line) for line in TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = sum(r["sample_weight"] for r in rows)
    expected = sum(r["sample_weight"] * R.verdict_reward(label[r["row_id"]], verdict) for r in rows) / total
    assert expected == pytest.approx(0.0, abs=1e-12)


# 9. TRL call: one float per completion; a missing or unknown label raises; extra kwargs are ignored

def test_one_float_per_completion_and_extra_kwargs_ignored():
    texts = [FULL.format("ALLOW"), FULL.format("BLOCK"), "junk"]
    out = call(texts, ["SAFE", "UNSAFE", "SAFE"], trainer_state=object(), log_extra=lambda *a, **k: None,
               row_id=["a", "b", "c"], sample_weight=[0.1, 0.2, 0.3])
    assert out == [1.0, 1.0, R.FAIL_REWARD] and all(isinstance(x, float) for x in out)


def test_missing_label_raises():
    f = R.make_reward_func("full", EOS)
    with pytest.raises(ValueError, match="label"):
        f(prompts=["p"], completions=[FULL.format("ALLOW")], completion_ids=[[IM_END]], mode=["full"])


@pytest.mark.parametrize("labels", [["safe"], ["ESCALATE"], [None], ["SAFE", "UNSAFE"]])
def test_unknown_or_misaligned_label_raises(labels):
    with pytest.raises(ValueError, match="label"):
        call([FULL.format("ALLOW")], labels)


# 10. mode comes from config; a batch cannot mix modes

def test_mode_comes_from_config():
    assert call([ONLY.format("ALLOW")], ["SAFE"], mode="full") == [R.FAIL_REWARD]
    with pytest.raises(ValueError):
        R.make_reward_func("m4", EOS)


@pytest.mark.parametrize("modes", [["full", "verdict_only"], ["verdict_only", "verdict_only"]])
def test_batch_cannot_mix_or_contradict_modes(modes):
    with pytest.raises(ValueError, match="mode"):
        call([FULL.format("ALLOW")] * 2, ["SAFE", "SAFE"], mode="full", modes=modes)


def test_missing_mode_column_raises():
    f = R.make_reward_func("full", EOS)
    with pytest.raises(ValueError, match="mode"):
        f(prompts=["p"], completions=[FULL.format("ALLOW")], completion_ids=[[IM_END]], label=["SAFE"])


# 11. log_metric: the batch's ALLOW / ESCALATE / BLOCK / FAIL fractions, summing to 1

def test_log_metric_verdict_shares():
    logged = {}
    texts = [FULL.format("ALLOW"), FULL.format("ALLOW"), FULL.format("BLOCK"), FULL.format("ESCALATE"), "junk"]
    call(texts, ["SAFE"] * 5, log_metric=lambda name, value: logged.__setitem__(name, value))
    assert logged == {"verdict/ALLOW": 0.4, "verdict/BLOCK": 0.2, "verdict/ESCALATE": 0.2, "verdict/FAIL": 0.2}
    assert sum(logged.values()) == pytest.approx(1.0)
