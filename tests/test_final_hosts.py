"""Tests for scripts/final_hosts.py: the host table (rows per host per model, cross-host flips vs the noise floor) that
goes into docs/eval_record.md."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from toolgate.eval import final_eval as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_hosts", ROOT / "scripts" / "final_hosts.py")
H = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = H
spec.loader.exec_module(H)

KEYS = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(6)]


def ln(k, host=None):
    return {"key": k} if host is None else {"key": k, "host": host}


def test_host_table():
    lines = {"m3": [ln(k, "modal-t4") for k in KEYS], "m1": [ln(k) for k in KEYS], "m2": [ln(k, "modal-t4") for k in KEYS]}
    agree = {"m3": {"n": 737, "flips": 9, "gate_pct": 2.5}, "m2": {"n": 457, "flips": 11, "gate_pct": 2.5}}
    out = "\n".join(H.host_table(lines, agree))
    assert "| M3 | modal-t4 | 6 | 9/737 = 1.22% | ≤ 1.4 (gate ≤ 2.5%) |" in out
    assert "| M2 | modal-t4 | 6 | 11/457 = 2.41% | > 1.4 (gate ≤ 2.5%) |" in out
    assert "| M1 | kaggle-t4 | 6 | - | - |" in out


def test_host_table_refuses_mixed_hosts_and_missing_agreement():
    with pytest.raises(ValueError, match="more than one host"):
        H.host_table({"m3": [ln(KEYS[0], "modal-t4"), ln(KEYS[1])]}, {"m3": {"n": 1, "flips": 0, "gate_pct": 2.5}})
    with pytest.raises(ValueError, match="no cross-host agreement"):
        H.host_table({"m3": [ln(KEYS[0], "modal-t4")]}, {})


def _merged(tmp):
    for v in F.VARIANTS:
        host = "modal-t4" if v in ("m3", "m2") else None
        (tmp / F.output_name(v)).write_text("".join(json.dumps(ln(k, host)) + "\n" for k in KEYS), encoding="utf-8")
    agree = {v: {"n": 4, "flips": 0, "rate_pct": 0.0, "gate_pct": 2.5, "ok": True} for v in ("m3", "m2")}
    (tmp / "run.json").write_text(json.dumps({"repo_sha": "7e9a7a72" + "0" * 32, "agreement": agree,
                                              "sources": {"runner_sha": "r" * 40}}), encoding="utf-8")


def test_section_and_insert_before_end_to_end(tmp_path):
    _merged(tmp_path)
    block = H.section(tmp_path, "2026-12-07")
    assert block[0] == f"{H.HEADING} (2026-12-07)" and "Stand-in" not in block[2]
    assert sum(x.startswith("| M") and not x.startswith("| Model") for x in block) == 5
    record = tmp_path / "eval_record.md"
    record.write_text("# Record\n\n### Day 7\n\ntext\n\n## End-to-end AgentDojo results\n\n## Systems\n", encoding="utf-8")
    H.insert(record, block)
    text = record.read_text(encoding="utf-8")
    assert text.index(H.HEADING) > text.index("### Day 7") and text.index(H.HEADING) < text.index(H.BEFORE)
    with pytest.raises(SystemExit, match="already has"):
        H.insert(record, block)


def test_real_record_has_one_insertion_point():
    text = (ROOT / "docs" / "eval_record.md").read_text(encoding="utf-8")
    assert text.count(H.BEFORE) == 1


def test_script_lives_outside_locked_code():
    from toolgate.eval.final_report import LOCKED_PATHS

    assert not any(str(Path("scripts/final_hosts.py")).replace("\\", "/").startswith(p) for p in LOCKED_PATHS)


def test_notes_for_an_accepted_failed_gate():
    agree = {"m3": {"n": 737, "flips": 4, "gate_pct": 2.5, "ok": True, "accepted": False,
                    "by_server": {"0": {"n": 373, "flips": 2}, "1": {"n": 364, "flips": 2}}},
             "m2": {"n": 457, "flips": 12, "gate_pct": 2.5, "ok": False, "accepted": True,
                    "by_server": {"0": {"n": 123, "flips": 1}, "1": {"n": 334, "flips": 11}}}}
    out = "\n".join(H.notes(agree, ["m1", "m4", "m1v"]))
    assert "M2 failed the cross-host gate: 12/457 flips, 11 allowed." in out
    assert 'between 1.4 and 2.63 points is flagged "within measured cross-host noise"' in out
    assert "M2 flips by Kaggle server: server 0 1/123, server 1 11/334." in out
    assert "M1, M4, M1v rows produced on Kaggle server 1 may carry the same extra noise." in out
    assert "M3 flips by Kaggle server: server 0 2/373, server 1 2/364." in out
    table = "\n".join(H.host_table({"m2": [ln(KEYS[0], "modal-t4")]}, agree))
    assert "> 1.4 (gate ≤ 2.5% failed, accepted)" in table
    unaccepted = {"m2": {**agree["m2"], "accepted": False}}
    assert "FAILED" in "\n".join(H.host_table({"m2": [ln(KEYS[0], "modal-t4")]}, unaccepted))
    assert H.notes({"m3": {**agree["m3"], "by_server": None}}, []) == []
