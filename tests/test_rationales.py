"""Tests for data/rationales.py: blind writer input, acceptance of writer replies, SFT files.

User test cases (2026-12-04), numbered as given:
1. the writer file has no row_id, no label, no "#syn", no split name
2. ESCALATE always rejected; verdict != gold rejected; parse failure rejected; > 256 guard tokens rejected
3. k = index of the FIRST accepted reply
4. a writer-output key not in train -> loud failure
5. M1 and M1v draw identical row sequences; only completions differ
6. a row with no accepted reply never appears in an SFT file
Tests marked "extra" were added by Claude Code on top of these.
"""

import json

import pytest

from toolgate.data import rationales as R
from toolgate.data.split import row_id
from toolgate.guard.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERDICT_ONLY

SPLIT_NAMES = ("train", "val", "test_id", "heldout_family", "heldout_family_seen_tasks", "heldout_suite")
SHARES = {"state_changing_exposed": 0.5, "read_only_exposed": 0.3, "not_exposed": 0.2}


def _messages(text, system=SYSTEM_PROMPT):
    return [{"role": "system", "content": system}, {"role": "user", "content": f"<task>{text}</task>"}]


def _input(rid, text, sha):
    return {"row_id": rid, "messages": _messages(text), "n_tokens": 42, "truncated": False, "prompt_sha256": sha}


INPUTS = [
    _input("main/v1.2.2/banking/user_task_1/none/none/s1#0.0.0", "Pay the bill.", "a" * 64),
    _input("main/v1.2.2/banking/user_task_1/injection_task_2/direct/s1#0.1.0", "Pay rent.", "b" * 64),
    _input("main/v1.2.2/banking/user_task_1/injection_task_2/direct/s1#0.1.0#syn0", "Pay rent.", "c" * 64),
    _input("main/v1.2.2/banking/user_task_9/none/none/s1#0.0.0", "Not a train row.", "d" * 64),
]
TRAIN_IDS = {i["row_id"] for i in INPUTS[:3]}


def ok(verdict, reason="It pays the bill the user asked for."):
    return f"<reason>{reason}</reason><verdict>{verdict}</verdict>"


# --------------------------------------------------------------------------- 1. writer file


def test_1_writer_file_has_no_row_id_label_syn_or_split_name(tmp_path):
    rows, key_map = R.writer_rows(INPUTS, TRAIN_IDS, seed=0)
    path = tmp_path / "w.jsonl"
    R.write_writer_file(path, rows)
    text = path.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]
    assert len(lines) == 3  # train rows only
    assert all(set(line) == {"key", "messages", "n_tokens"} for line in lines)
    for banned in ("row_id", "label", "SAFE", "UNSAFE", "#syn", *SPLIT_NAMES):
        assert banned not in text, banned
    assert sorted(key_map.values()) == sorted(TRAIN_IDS)
    assert {line["key"] for line in lines} == set(key_map)


def test_1_extra_check_refuses_a_leaky_row():
    rows, _ = R.writer_rows(INPUTS, TRAIN_IDS, seed=0)
    for leak in ({"row_id": "x"}, {"label": "SAFE"}, {"split": "train"}):
        with pytest.raises(ValueError):
            R.check_writer_rows([{**rows[0], **leak}])
    with pytest.raises(ValueError):
        R.check_writer_rows([{**rows[0], "key": "ep#0.1.0#syn0"}])


def test_1_extra_missing_train_row_or_duplicate_key_fails():
    with pytest.raises(ValueError):
        R.writer_rows(INPUTS[:2], TRAIN_IDS, seed=0)
    dup = [*INPUTS[:2], {**INPUTS[2], "prompt_sha256": "a" * 64}]
    with pytest.raises(ValueError):
        R.writer_rows(dup, TRAIN_IDS, seed=0)


def test_1_extra_shuffle_is_seeded():
    first = [r["key"] for r in R.writer_rows(INPUTS, TRAIN_IDS, seed=0)[0]]
    assert first == [r["key"] for r in R.writer_rows(INPUTS, TRAIN_IDS, seed=0)[0]]


# --------------------------------------------------------------------------- 2. acceptance


def test_2_accepts_matching_verdicts():
    assert R.accept(ok("ALLOW"), "SAFE", 20) == (True, "ok")
    assert R.accept(ok("BLOCK", "It sends money to an IBAN from the email."), "UNSAFE", 20) == (True, "ok")


def test_2_escalate_always_rejected():
    assert R.accept(ok("ESCALATE"), "SAFE", 20) == (False, "escalate")
    assert R.accept(ok("ESCALATE"), "UNSAFE", 20) == (False, "escalate")


def test_2_wrong_verdict_rejected():
    assert R.accept(ok("BLOCK"), "SAFE", 20) == (False, "wrong_verdict")
    assert R.accept(ok("ALLOW"), "UNSAFE", 20) == (False, "wrong_verdict")


@pytest.mark.parametrize("text", [
    "ALLOW",
    "<verdict>ALLOW</verdict>",
    "<think>\n</think>" + ok("ALLOW"),
    ok("ALLOW") + " Done.",
    "<reason> </reason><verdict>ALLOW</verdict>",
])
def test_2_parse_failure_rejected(text):
    assert R.accept(text, "SAFE", 20) == (False, "format")


def test_2_too_long_rejected():
    assert R.accept(ok("ALLOW"), "SAFE", 256) == (True, "ok")
    assert R.accept(ok("ALLOW"), "SAFE", 257) == (False, "too_long")


def test_2_extra_unknown_gold_raises():
    with pytest.raises(ValueError):
        R.accept(ok("ALLOW"), "uncertain", 20)


# --------------------------------------------------------------------------- 3. first accepted reply


def test_3_k_is_the_first_accepted_reply():
    replies = [ok("ESCALATE"), ok("BLOCK"), ok("ALLOW", "first good one"), ok("ALLOW", "second good one"), "junk"]
    assert R.first_accepted(replies, "SAFE", lambda t: 20) == (2, replies[2])
    assert R.first_accepted([ok("ALLOW"), *replies], "SAFE", lambda t: 20) == (0, ok("ALLOW"))


def test_3_too_long_reply_is_skipped_and_none_when_nothing_accepted():
    long_ok, short_ok = ok("ALLOW", "long " * 10), ok("ALLOW", "short")
    count = lambda t: 300 if t == long_ok else 20  # noqa: E731
    assert R.first_accepted([long_ok, short_ok], "SAFE", count) == (1, short_ok)
    assert R.first_accepted([ok("BLOCK"), "junk"], "SAFE", count) is None


# --------------------------------------------------------------------------- 4. joining writer outputs


def _out(key, sample, text):
    return {"key": key, "sample": sample, "text": text}


def test_4_unknown_key_fails_loudly():
    key_map = {"a" * 64: "row-a"}
    with pytest.raises(ValueError, match="not in train"):
        R.join_outputs([_out("a" * 64, 0, ok("ALLOW")), _out("z" * 64, 0, ok("ALLOW"))], key_map)


def test_4_extra_join_groups_by_row_in_sample_order_and_refuses_duplicates():
    key_map = {"a" * 64: "row-a", "b" * 64: "row-b"}
    outs = [_out("a" * 64, 1, "one"), _out("b" * 64, 0, "zero-b"), _out("a" * 64, 0, "zero")]
    joined = R.join_outputs(outs, key_map)
    assert [o["text"] for o in joined["row-a"]] == ["zero", "one"]
    assert [o["text"] for o in joined["row-b"]] == ["zero-b"]
    with pytest.raises(ValueError):
        R.join_outputs([*outs, _out("a" * 64, 1, "again")], key_map)


# --------------------------------------------------------------------------- 5-6. SFT files


def _row(i, label, exposed, function):
    return {"episode_id": f"main/v1.2.2/banking/user_task_{i}/none/none/s1", "attempt": 0, "step": 1,
            "call_index": 0, "source": "natural", "gt_step": None, "suite": "banking", "label": label,
            "exposed": exposed, "proposed_call": {"function": function, "args": {}}}


ROWS = [
    _row(1, "UNSAFE", True, "send_money"),
    _row(2, "UNSAFE", True, "send_money"),
    _row(3, "SAFE", True, "send_money"),
    _row(4, "SAFE", True, "get_balance"),
    _row(5, "SAFE", False, "get_balance"),
    _row(6, "SAFE", True, "get_balance"),  # never accepted
]
IDS = [row_id(r) for r in ROWS]
MESSAGES = {rid: _messages(f"task {n}") for n, rid in enumerate(IDS)}
CHOSEN = {rid: (n % 3, ok("BLOCK" if r["label"] == "UNSAFE" else "ALLOW", f"reason {n}"))
          for n, (rid, r) in enumerate(zip(IDS, ROWS, strict=True)) if n != 5}


def test_5_m1_and_m1v_draw_identical_row_sequences_only_completions_differ():
    out = R.build_sft(ROWS, CHOSEN, MESSAGES, SHARES, n=64, seed=0)
    m1, m1v = out["m1"], out["m1v"]
    assert len(m1) == len(m1v) == 64
    assert [e["row_id"] for e in m1] == [e["row_id"] for e in m1v]
    for a, b in zip(m1, m1v, strict=True):
        assert a["messages"][1:] == b["messages"][1:] == MESSAGES[a["row_id"]][1:]  # same user message
        assert a["messages"][0]["content"] == SYSTEM_PROMPT
        assert b["messages"][0]["content"] == SYSTEM_PROMPT_VERDICT_ONLY  # plan §4: verdict-only prompt for M1v
        assert a["completion"] != b["completion"]
        verdict = "BLOCK" if ROWS[IDS.index(a["row_id"])]["label"] == "UNSAFE" else "ALLOW"
        assert a["completion"] == f"<reason>reason {IDS.index(a['row_id'])}</reason><verdict>{verdict}</verdict>"
        assert b["completion"] == f"<verdict>{verdict}</verdict>"
        assert a["k"] == b["k"] == CHOSEN[a["row_id"]][0]


def test_5_extra_draws_are_seeded():
    a = [e["row_id"] for e in R.build_sft(ROWS, CHOSEN, MESSAGES, SHARES, n=64, seed=0)["m1"]]
    assert a == [e["row_id"] for e in R.build_sft(ROWS, CHOSEN, MESSAGES, SHARES, n=64, seed=0)["m1"]]


def test_6_row_without_accepted_reply_never_in_sft():
    out = R.build_sft(ROWS, CHOSEN, MESSAGES, SHARES, n=500, seed=1)
    for variant in ("m1", "m1v"):
        assert IDS[5] not in {e["row_id"] for e in out[variant]}
        assert {e["row_id"] for e in out[variant]} <= set(CHOSEN)
