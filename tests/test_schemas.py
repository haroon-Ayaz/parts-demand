"""Schema checks: the clean schema rejects bad rows; the raw schema accepts what the ERP really emits."""
from __future__ import annotations

import pandas as pd
import pandera as pa
import pytest

from src.clean.schemas import RAW_SALES, make_clean_schemas


def _sales(**overrides) -> pd.DataFrame:
    row = {
        "line_id": "LN1", "order_id": "SO1", "line_no": 1,
        "date": pd.Timestamp("2024-03-04"), "customer_id": "CUST-1",
        "sku": "SKU-00001", "qty": 3, "uom": "EA", "unit_price": 9.5, "site": "GB-NORTH",
    }
    row.update(overrides)
    return pd.DataFrame([row]).astype({"date": "datetime64[ns]"})


def test_clean_sales_schema_accepts_valid_line():
    schemas = make_clean_schemas(["SKU-00001"])
    schemas["sales_lines"].validate(_sales())


@pytest.mark.parametrize("override", [{"qty": -1}, {"uom": "ea"}, {"sku": "SKU-99999"}])
def test_clean_sales_schema_rejects_negative_qty_bad_uom_and_unknown_sku(override):
    schemas = make_clean_schemas(["SKU-00001"])
    with pytest.raises(pa.errors.SchemaError):
        schemas["sales_lines"].validate(_sales(**override))


def test_clean_stock_schema_rejects_negative_on_hand():
    schemas = make_clean_schemas(["SKU-00001"])
    stock = pd.DataFrame({
        "date": pd.to_datetime(["2024-03-04"]), "sku": ["SKU-00001"], "site": ["GB-NORTH"],
        "on_hand": [-1], "was_negative": [True], "was_imputed": [False],
    })
    with pytest.raises(pa.errors.SchemaError):
        schemas["stock_snapshots"].validate(stock)


def test_raw_sales_schema_accepts_returns_and_dirty_uom_labels():
    raw = _sales(qty=-2, uom="Each")
    out = RAW_SALES.validate(raw)
    assert out["qty"].iloc[0] == -2
    assert out["uom"].iloc[0] == "Each"
