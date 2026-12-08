"""Tests for scripts/render_readme.py: substitution, missing values, TBD drafts, the forecast
table builder, and that every template placeholder sits under a figure marker. Fast, no pipeline."""
from __future__ import annotations

import json

import pandas as pd

from scripts import check_figures
from scripts import render_readme as rr

HEADLINE = {
    "stockout_days_model": 27154,
    "stockout_days_naive": 58558,
    "stockout_reduction_pct": 53.62888076778578,
    "fill_rate_model": 0.8565951915192174,
    "fill_rate_naive": 0.7089542744640623,
}


def _results(tmp_path, payload=HEADLINE):
    res = tmp_path / "results"
    res.mkdir()
    (res / "backtest_headline.json").write_text(json.dumps(payload), encoding="utf-8")
    return res


def test_substitutes_values_from_results(tmp_path):
    res = _results(tmp_path)
    text, problems = rr.render(
        "Model {{stockout_days_model}} against {{stockout_days_naive}}: "
        "{{stockout_reduction_pct}} {{stockout_change_word}}; fill {{fill_rate_model}}.",
        res,
        allow_missing=False,
    )
    assert problems == []
    assert text == "Model 27,154 against 58,558: 53.6% fewer; fill 85.7%."


def test_missing_value_is_a_problem_without_allow_missing(tmp_path):
    empty = tmp_path / "results"
    empty.mkdir()
    _text, problems = rr.render("x {{stockout_days_model}}", empty, allow_missing=False)
    assert [p.name for p in problems] == ["stockout_days_model"]
    assert problems[0].file == "backtest_headline.json"
    assert not problems[0].fatal


def test_main_fails_loudly_and_writes_nothing(tmp_path, capsys):
    empty = tmp_path / "results"
    empty.mkdir()
    template = tmp_path / "t.md"
    template.write_text("{{stockout_days_model}}\n", encoding="utf-8")
    out = tmp_path / "README.md"
    code = rr.main(["--template", str(template), "--out", str(out), "--results", str(empty)])
    assert code != 0
    assert not out.exists()
    assert "stockout_days_model" in capsys.readouterr().err


def test_allow_missing_renders_tbd(tmp_path):
    empty = tmp_path / "results"
    empty.mkdir()
    template = tmp_path / "t.md"
    template.write_text("Value: {{stockout_days_model}}\n", encoding="utf-8")
    out = tmp_path / "README.md"
    code = rr.main(["--allow-missing", "--template", str(template), "--out", str(out),
                    "--results", str(empty)])
    assert code == 0
    assert out.read_text(encoding="utf-8") == "Value: TBD\n"


def test_unknown_placeholder_is_always_fatal(tmp_path):
    res = _results(tmp_path)
    _, problems = rr.render("{{no_such_value}}", res, allow_missing=True)
    assert len(problems) == 1 and problems[0].fatal
    template = tmp_path / "t.md"
    template.write_text("{{no_such_value}}\n", encoding="utf-8")
    code = rr.main(["--allow-missing", "--template", str(template),
                    "--out", str(tmp_path / "out.md"), "--results", str(res)])
    assert code != 0


def test_optional_block_is_dropped_when_its_file_is_absent(tmp_path):
    empty = tmp_path / "results"
    empty.mkdir()
    template = "before\n<!-- optional:pipeline_runtime_seconds -->\nran in {{pipeline_runtime_seconds}}\n<!-- /optional -->\nafter\n"
    text, problems = rr.render(template, empty, allow_missing=False)
    assert problems == []
    assert text == "before\nafter\n"


def test_forecast_table_is_valid_markdown():
    df = pd.DataFrame({
        "model": ["lgbm", "tsb", "lgbm", "tsb"],
        "sb_class": ["smooth", "smooth", "lumpy", "lumpy"],
        "MASE": [0.8123, 0.9, 1.2345, 1.1],
        "pinball": [0.5, 0.4, 0.25, 0.3],
        "coverage_80": [0.8012, 0.79, 0.85, 0.8],
        "bias": [0.0321, -0.01, None, 0.05],
    })
    table = rr.forecast_table(df)
    lines = table.splitlines()
    assert lines[0] == "| Model | Class | MASE | Pinball loss | 80% coverage | Bias |"
    assert set(lines[1].replace("|", "")) == {"-"}
    assert len({line.count("|") for line in lines}) == 1
    assert len(lines) == 2 + 4
    assert "| LightGBM | smooth | 0.81 | 0.500 | 80.1% | +3.2% |" in lines
    assert "| LightGBM | lumpy | 1.23 | 0.250 | 85.0% | n/a |" in lines


def test_rendered_numbers_pass_the_figure_check(tmp_path):
    res = _results(tmp_path)
    text, problems = rr.render("| a | {{stockout_days_model}} |\n", res, allow_missing=False)
    assert problems == []
    readme = tmp_path / "README.md"
    readme.write_text("<!-- fig: results/backtest_headline.json -->\n" + text, encoding="utf-8")
    checked, mismatches = check_figures.check_readme(readme, res.parent)
    assert checked == 1 and mismatches == []


def test_template_placeholders_sit_under_a_figure_marker():
    lines = rr.TEMPLATE.read_text(encoding="utf-8").splitlines()
    bad = []
    table_fig = False
    prev_marker = False
    for i, raw in enumerate(lines, 1):
        stripped = raw.strip()
        has_marker = check_figures.MARKER_RE.search(raw) is not None
        if stripped.startswith("|"):
            if prev_marker:
                table_fig = True
            in_table = table_fig
            governed = has_marker or in_table
        else:
            table_fig = False
            in_table = False
            governed = has_marker or (prev_marker and stripped.startswith("{{table:"))
        # {{text:...}} producers add their own markers to every line they generate.
        if "{{" in raw and "{{text:" not in raw and not governed:
            bad.append(i)
        prev_marker = has_marker and not stripped.startswith("|")
    assert bad == [], f"placeholder lines without a fig marker: {bad}"


def test_reason_examples_accept_only_numbers_from_their_own_row(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    # Row A quotes "7", which is only a cell of row C, so it must be rejected even though a
    # file-wide check would accept it. Row B's numbers are all cells of row B.
    pd.DataFrame([
        {"sku": "A1", "site": "GB-NORTH", "reason": "Expected demand over the next 7 weeks is 31.",
         "cover_weeks": 5, "mu_lt": 31.0},
        {"sku": "B2", "site": "GB-SOUTH", "reason": "Expected demand over the next 5 weeks is 31.",
         "cover_weeks": 5, "mu_lt": 31.0},
        {"sku": "C3", "site": "IE-EAST", "reason": "", "cover_weeks": 7, "mu_lt": 2.0},
    ]).to_csv(res / rr.REC_TOP, index=False)
    text = rr._reason_examples(rr.Source(res))
    assert "B2" in text and "A1" not in text and "C3" not in text
    assert text.endswith(rr._mark(rr.REC_TOP))


def test_reason_examples_strict_when_no_row_verifies(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame([{"sku": "A1", "site": "GB-NORTH", "reason": "Lead time 9 weeks.", "mu_lt": 31.0}]).to_csv(
        res / rr.REC_TOP, index=False)
    try:
        rr._reason_examples(rr.Source(res))
    except rr.Missing:
        pass
    else:
        raise AssertionError("expected Missing when no reason is verifiable")
