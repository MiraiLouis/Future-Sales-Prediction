"""Feature helpers for diagnostics and optional future modeling."""

from __future__ import annotations

import pandas as pd


def add_calendar_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-derived columns to a daily sales frame."""
    out = daily.copy()
    out["day_of_week"] = out["date"].dt.day_name()
    out["day_of_week_num"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["year"] = out["date"].dt.year
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    return out


def rolling_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add rolling statistics for EDA plots."""
    out = daily.copy()
    out["roll_7_mean"] = out["sales"].rolling(window=7, min_periods=1).mean()
    out["roll_30_mean"] = out["sales"].rolling(window=30, min_periods=1).mean()
    return out

