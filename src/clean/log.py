"""Cleaning log: one row per rule application, written to data/clean/cleaning_log.csv."""
from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = [
    "step", "rule", "table", "rows_affected", "rows_before", "rows_after", "example_keys", "note",
]


class CleaningLog:
    """Collects one entry per rule. Rules with 0 affected rows still record an entry."""

    def __init__(self) -> None:
        self._rows: list[dict] = []

    def add(
        self,
        step: str,
        rule: str,
        table: str,
        rows_affected: int,
        rows_before: int,
        rows_after: int,
        example_keys: Iterable = (),
        note: str = "",
    ) -> None:
        keys = [str(k) for k in example_keys][:5]
        entry = {
            "step": step,
            "rule": rule,
            "table": table,
            "rows_affected": int(rows_affected),
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
            "example_keys": ";".join(keys),
            "note": note,
        }
        self._rows.append(entry)
        log.info("%s %s/%s: %d affected (%d -> %d)", step, rule, table,
                 entry["rows_affected"], entry["rows_before"], entry["rows_after"])

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=COLUMNS)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame().to_csv(path, index=False)
