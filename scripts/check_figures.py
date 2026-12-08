#!/usr/bin/env python3
"""Check that every number cited in README.md appears in the results file it is tagged with.

Tagging convention in README.md:

* A line containing ``<!-- fig: results/<file> -->`` is checked against ``results/<file>``
  (every number on that line, marker excluded).
* A markdown table whose first row directly follows a marker line is checked against that
  file, row by row (every number in every row of the table).

A cited number ``v`` written with ``d`` decimal places matches when some numeric value ``x``
in the results file satisfies ``round_half_up(x, d) == v``. A percentage such as ``93.1%``
also matches ``x * 100``, so a fraction in the results file can be cited as a percentage.

Usage:
    .venv/bin/python scripts/check_figures.py               # check README.md
    .venv/bin/python scripts/check_figures.py --readme PATH
    .venv/bin/python scripts/check_figures.py --self-test   # run against a temp README

Exit status is 0 when every cited number matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_README = ROOT / "README.md"

MARKER_RE = re.compile(r"<!--\s*fig:\s*(results/[^\s>]+?)\s*-->")
# A number not glued to a word or to a preceding hyphen/dot, so "2025-12-28" or "v1.2" are skipped
# after the first part and "Q4" is ignored. Thousands separators and a trailing % are allowed.
NUMBER_RE = re.compile(r"(?<![\w.\-])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?")


@dataclass(frozen=True)
class Mismatch:
    line_no: int
    fig: str
    token: str
    reason: str


def parse_token(token: str) -> tuple[Decimal, int, bool]:
    """Return (value, decimal places as written, is_percent)."""
    is_pct = token.endswith("%")
    value = Decimal(token.rstrip("%").replace(",", ""))
    decimals = max(0, -value.as_tuple().exponent)
    return value, decimals, is_pct


def _walk_json(obj, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_json(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_json(v, out)


def numeric_values(path: Path) -> list[float]:
    """All finite numbers in a results CSV (cell by cell) or JSON (recursively)."""
    text = path.read_text(encoding="utf-8")
    values: list[float] = []
    if path.suffix.lower() == ".json":
        _walk_json(json.loads(text), values)
    elif path.suffix.lower() == ".csv":
        for row in csv.reader(io.StringIO(text)):
            for cell in row:
                try:
                    x = float(cell.strip())
                except ValueError:
                    continue
                values.append(x)
    else:
        raise ValueError(f"unsupported results file type: {path.name}")
    return [x for x in values if math.isfinite(x)]


def rounds_to(x: float, value: Decimal, decimals: int, is_pct: bool) -> bool:
    """True if x, rounded half-up to `decimals` places, equals `value` (optionally as a percent)."""
    base = Decimal(repr(x))
    candidates = [base * 100] if is_pct else [base]
    if is_pct:
        candidates.append(base)
    quantum = Decimal(1).scaleb(-decimals)
    for c in candidates:
        try:
            if c.quantize(quantum, rounding=ROUND_HALF_UP) == value:
                return True
        except InvalidOperation:
            continue
    return False


def check_readme(readme: Path, results_root: Path) -> tuple[int, list[Mismatch]]:
    """Return (number of cited numbers checked, mismatches)."""
    lines = readme.read_text(encoding="utf-8").splitlines()
    cache: dict[str, list[float] | None] = {}
    checked = 0
    mismatches: list[Mismatch] = []

    def values_for(fig: str) -> list[float] | None:
        if fig not in cache:
            path = results_root / fig
            cache[fig] = numeric_values(path) if path.is_file() else None
        return cache[fig]

    def check_text(text: str, fig: str, line_no: int) -> None:
        nonlocal checked
        values = values_for(fig)
        for m in NUMBER_RE.finditer(text):
            token = m.group(0)
            checked += 1
            if values is None:
                mismatches.append(Mismatch(line_no, fig, token, "results file not found"))
                continue
            value, decimals, is_pct = parse_token(token)
            if not any(rounds_to(x, value, decimals, is_pct) for x in values):
                mismatches.append(
                    Mismatch(line_no, fig, token, f"no value in the file rounds to {token}")
                )

    pending: str | None = None   # marker on the previous line; applies if a table starts next
    table_fig: str | None = None  # file for the table currently being read
    for line_no, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        marker = MARKER_RE.search(raw)
        if marker:
            fig = marker.group(1)
            check_text(MARKER_RE.sub("", raw), fig, line_no)
            pending, table_fig = fig, None
            continue
        if stripped.startswith("|") and (table_fig or pending):
            if table_fig is None:
                table_fig, pending = pending, None
            check_text(raw, table_fig, line_no)
            continue
        pending = table_fig = None
    return checked, mismatches


def report(readme: Path, checked: int, mismatches: list[Mismatch]) -> None:
    print(f"{readme}: checked {checked} cited numbers")
    for m in mismatches:
        print(f"  MISMATCH line {m.line_no} [{m.fig}] '{m.token}': {m.reason}")
    if mismatches:
        print(f"FAILED: {len(mismatches)} README number(s) not supported by results/")
    else:
        print("OK: every cited number matches its results file")


def self_test() -> int:
    """Run the checker on a tiny README and results file: one passing and one failing case."""
    results_csv = (
        "metric,value\n"
        "mae,0.4567\n"
        "fill_rate,0.9312\n"
        "count,1234\n"
    )
    pass_readme = (
        "# Demo\n"
        "\n"
        "Mean absolute error is 0.46 <!-- fig: results/demo.csv -->\n"
        "\n"
        "<!-- fig: results/demo.csv -->\n"
        "| metric | value |\n"
        "|---|---|\n"
        "| fill rate | 93.1% |\n"
        "| count | 1,234 |\n"
    )
    fail_readme = (
        "# Demo\n"
        "\n"
        "Mean absolute error is 0.50 <!-- fig: results/demo.csv -->\n"
        "\n"
        "<!-- fig: results/demo.csv -->\n"
        "| metric | value |\n"
        "|---|---|\n"
        "| fill rate | 93.1% |\n"
        "| count | 1,235 |\n"
    )
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "results").mkdir()
        (root / "results" / "demo.csv").write_text(results_csv, encoding="utf-8")
        for name, text, expect_fail in (
            ("PASS case", pass_readme, False),
            ("FAIL case", fail_readme, True),
        ):
            readme = root / f"{name.split()[0].lower()}_README.md"
            readme.write_text(text, encoding="utf-8")
            print(f"--- self-test {name} ---")
            checked, mismatches = check_readme(readme, root)
            report(readme, checked, mismatches)
            failed = bool(mismatches)
            if failed != expect_fail:
                ok = False
                print(f"self-test {name}: unexpected result")
            print()
    print("self-test OK" if ok else "self-test FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--results-root", type=Path, default=ROOT,
                        help="directory that the results/ paths in the README are relative to")
    parser.add_argument("--self-test", action="store_true",
                        help="check a tiny temp README: one pass case and one fail case")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.readme.is_file():
        print(f"error: README not found at {args.readme}", file=sys.stderr)
        return 1
    checked, mismatches = check_readme(args.readme, args.results_root)
    report(args.readme, checked, mismatches)
    if checked == 0:
        print("warning: no '<!-- fig: results/... -->' markers found, nothing was verified")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
