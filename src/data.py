"""Data loading and preparation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"Order Date", "Sales"}
REQUIRED_CATEGORY_COLUMNS = {"Order Date", "Sales", "Category"}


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


def prepare_daily_sales_by_category(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Create continuous daily sales per category with zero-filled missing days."""
    missing = REQUIRED_CATEGORY_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for category modeling: {sorted(missing)}")

    cleaned = df.copy()
    cleaned["Order Date"] = pd.to_datetime(
        cleaned["Order Date"], errors="coerce", dayfirst=True
    )
    cleaned["Sales"] = pd.to_numeric(cleaned["Sales"], errors="coerce")
    cleaned["Category"] = cleaned["Category"].astype(str).str.strip()
    input_rows = len(cleaned)

    cleaned = cleaned.dropna(subset=["Order Date", "Sales", "Category"]).copy()
    cleaned = cleaned[cleaned["Category"].ne("")]
    cleaned["Order Date"] = cleaned["Order Date"].dt.normalize()
    dropped_rows = input_rows - len(cleaned)

    grouped = (
        cleaned.groupby(["Order Date", "Category"], as_index=False)["Sales"]
        .sum()
        .rename(columns={"Order Date": "date", "Category": "category", "Sales": "sales"})
    )
    start_date = grouped["date"].min()
    end_date = grouped["date"].max()
    full_index = pd.date_range(start=start_date, end=end_date, freq="D")

    frames: list[pd.DataFrame] = []
    for category in sorted(grouped["category"].unique()):
        category_df = grouped[grouped["category"] == category][["date", "sales"]]
        category_df = (
            category_df.set_index("date")
            .reindex(full_index)
            .rename_axis("date")
            .fillna({"sales": 0.0})
            .reset_index()
        )
        category_df["sales"] = category_df["sales"].astype(float)
        category_df["category"] = category
        frames.append(category_df[["date", "category", "sales"]])

    daily_by_category = pd.concat(frames, ignore_index=True).sort_values(
        ["category", "date"]
    )
    report = DataQualityReport(
        input_rows=input_rows,
        cleaned_rows=len(cleaned),
        dropped_rows=dropped_rows,
        min_date=start_date,
        max_date=end_date,
    )
    return daily_by_category, report
