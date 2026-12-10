"""Tests for scripts/readme_numbers.py: README.md and its figure are generated from the evaluation reports, and the
template holds no hand-typed result number."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("readme_numbers", ROOT / "scripts" / "readme_numbers.py")
R = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = R
spec.loader.exec_module(R)

DOC = """# Report

## 1. Claim

| Line | ESCALATE as | Result | |diff| > 1.4 floor |
|---|---|---|---|
| M3 | none given | 34/62 = 54.8% | yes |
| M2 | BLOCK | 12/62 = 19.4% | no |
| M2 | ALLOW | 12/62 = 19.4% | no |

Noise floor: 1.4 points.

### 1a. Inside

| Line | Result |
|---|---|
| M4 | 26/62 = 41.9% |

## 2. Next

| Line | Result |
|---|---|
| M3 | 0/1 = 0.0% |
"""


def test_cell_keeps_pipes_inside_a_cell():
    assert R.cell(DOC, "1. Claim", "|diff| > 1.4 floor", {"Line": "M3"}) == "yes"


def test_cell_needs_exactly_one_match():
    assert R.cell(DOC, "1. Claim", "Result", {"Line": "M2", "ESCALATE as": "ALLOW"}) == "12/62 = 19.4%"
    with pytest.raises(R.LookupFailed, match="2 matches"):
        R.cell(DOC, "1. Claim", "Result", {"Line": "M2"})
    with pytest.raises(R.LookupFailed, match="0 matches"):
        R.cell(DOC, "1. Claim", "Result", {"Line": "M9"})


def test_section_includes_subsections_and_stops_at_the_next_peer():
    assert R.cell(DOC, "1. Claim", "Result", {"Line": "M4"}) == "26/62 = 41.9%"  # from the ### subsection
    assert R.cell(DOC, "1. Claim", "Result", {"Line": "M3"}) == "34/62 = 54.8%"  # section 2's M3 is not counted


def test_heading_must_match_once():
    with pytest.raises(R.LookupFailed, match="heading"):
        R.section(DOC, "Missing")
    with pytest.raises(R.LookupFailed, match="heading"):
        R.section("## a x\n## b x\n", "x")
    assert R.section("## a\n## ab\ntext\n", "ab", exact=True) == ["text"]


def test_line_needs_exactly_one_match():
    assert R.line(DOC, "1. Claim", r"Noise floor: (\d+\.\d+) points").group(1) == "1.4"
    with pytest.raises(R.LookupFailed):
        R.line(DOC, "2. Next", r"Noise floor")


def test_rate_checks_the_printed_percentage():
    assert R.rate("34/62 = 54.8%") == (34, 62)
    assert R.rate("62/62 = 100% [ep 100–100]") == (62, 62)
    assert R.rate("8/9") == (8, 9)
    with pytest.raises(R.LookupFailed, match="does not round"):
        R.rate("34/62 = 55.0%")
    with pytest.raises(R.LookupFailed, match="not a rate"):
        R.rate("n/a")
    assert R.show("7/109 = 6.4%") == "7/109 (6.4%)"


def test_stray_numbers_flags_typed_results_only():
    template = "\n".join([
        "<!-- note: 95% -->",
        "catch is 54.8% here",                  # percentage
        "and 34/62 there",                      # fraction
        "a 0.85 AUROC",                         # decimal
        "difference -9.2",                      # signed number
        "{{hs.M3.catch}} and `v1.2.2` and `3.12`",
        "Qwen3-1.7B, Qwen3-8B, agentdojo, B0/B1, 2026-12-03, 16 user tasks, 2×T4",
        "[link](docs/a-1.5/b.md)",
        "```",
        "year={2024}, 2406.13352",
        "```",
    ])
    found = R.stray_numbers(template)
    assert sorted({f.split(":")[0] for f in found}) == [f"template line {i}" for i in (2, 3, 4, 5)]


def test_render_fills_values_and_tables_and_refuses_unknown_names():
    template = "<!-- note -->\nA {{x}} B\n{{table:t}}\n"
    out = R.render(template, {"x": "1/2 (50.0%)"}, {"t": "| a |\n|---|\n| b |"})
    assert out == R.README_NOTE + "A 1/2 (50.0%) B\n| a |\n|---|\n| b |\n"
    with pytest.raises(R.LookupFailed, match="no value"):
        R.render("<!-- note -->\n{{missing}}\n", {}, {})
    with pytest.raises(R.LookupFailed, match="note to editors"):
        R.render("{{x}}\n", {"x": "1"}, {})


def test_template_has_no_hand_typed_result_number():
    assert R.stray_numbers(R.TEMPLATE.read_text(encoding="utf-8")) == []


@pytest.mark.skipif(not R.REPORT.exists(), reason="data/eval/report_final.md absent (gitignored)")
def test_readme_and_figure_match_the_reports():
    readme, svg, stray = R.build()
    assert stray == []
    assert R.README.read_text(encoding="utf-8") == readme, "README.md is stale: run make readme"
    assert R.FIGURE.read_text(encoding="utf-8") == svg, "the figure is stale: run make readme"


def test_check_skips_without_data_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "DATA", tmp_path / "data")
    monkeypatch.setattr(R, "REPORT", tmp_path / "data" / "eval" / "report_final.md")
    assert R.main(["--check"]) == 0
    assert "data/ absent, numbers not verified here (report sha256 is in the README)" in capsys.readouterr().out


def test_check_stays_strict_when_data_exists_but_report_is_missing(tmp_path, monkeypatch, capsys):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "DATA", tmp_path / "data")
    monkeypatch.setattr(R, "REPORT", tmp_path / "data" / "eval" / "report_final.md")
    assert R.main(["--check"]) == 1
    assert "not found" in capsys.readouterr().err


def test_render_without_data_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "DATA", tmp_path / "data")
    monkeypatch.setattr(R, "REPORT", tmp_path / "data" / "eval" / "report_final.md")
    assert R.main([]) == 1
