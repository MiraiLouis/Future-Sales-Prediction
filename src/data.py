"""Data loading and preparation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"Order Date", "Sales"}


@dataclass(frozen=True)
class DataQualityReport:
    input_rows: int
    cleaned_rows: int
    dropped_rows: int
    min_date: pd.Timestamp
    max_date: pd.Timestamp


def load_raw_data(path: Path | str) -> pd.DataFrame:
    """Load raw CSV and validate required columns."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def prepare_daily_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Create a continuous daily sales dataset with zero-filled missing days."""
    cleaned = df.copy()
    cleaned["Order Date"] = pd.to_datetime(
        cleaned["Order Date"], errors="coerce", dayfirst=True
    )
    cleaned["Sales"] = pd.to_numeric(cleaned["Sales"], errors="coerce")
    input_rows = len(cleaned)

    cleaned = cleaned.dropna(subset=["Order Date", "Sales"]).copy()
    cleaned["Order Date"] = cleaned["Order Date"].dt.normalize()
    dropped_rows = input_rows - len(cleaned)

    daily = (
        cleaned.groupby("Order Date", as_index=False)["Sales"]
        .sum()
        .rename(columns={"Order Date": "date", "Sales": "sales"})
    )

    start_date = daily["date"].min()
    end_date = daily["date"].max()
    full_index = pd.date_range(start=start_date, end=end_date, freq="D")
    daily = (
        daily.set_index("date")
        .reindex(full_index)
        .rename_axis("date")
        .fillna({"sales": 0.0})
        .reset_index()
    )
    daily["sales"] = daily["sales"].astype(float)

    report = DataQualityReport(
        input_rows=input_rows,
        cleaned_rows=len(cleaned),
        dropped_rows=dropped_rows,
        min_date=start_date,
        max_date=end_date,
    )
    return daily, report

