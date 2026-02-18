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


DEFAULT_LAGS = [1, 2, 3, 7, 14, 28]
DEFAULT_ROLLING_WINDOWS = [7, 14, 28]


def build_direct_supervised_features(
    series: pd.Series,
    max_horizon: int,
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build leakage-safe supervised features for direct multi-horizon forecasting."""
    lags = lags or DEFAULT_LAGS
    rolling_windows = rolling_windows or DEFAULT_ROLLING_WINDOWS
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Series must have a DatetimeIndex.")

    df = pd.DataFrame({"date": series.index, "sales": series.values})

    feature_cols: list[str] = []
    for lag in lags:
        col = f"lag_{lag}"
        df[col] = df["sales"].shift(lag)
        feature_cols.append(col)

    shifted = df["sales"].shift(1)
    for window in rolling_windows:
        mean_col = f"roll_mean_{window}"
        std_col = f"roll_std_{window}"
        df[mean_col] = shifted.rolling(window=window, min_periods=window).mean()
        df[std_col] = shifted.rolling(window=window, min_periods=window).std()
        feature_cols.extend([mean_col, std_col])

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    df["trend_idx"] = (df["date"] - df["date"].min()).dt.days
    feature_cols.extend(
        ["day_of_week", "month", "week_of_year", "quarter", "is_month_end", "trend_idx"]
    )

    target_cols: list[str] = []
    for horizon in range(1, max_horizon + 1):
        target_col = f"y_tplus_{horizon}"
        df[target_col] = df["sales"].shift(-horizon)
        target_cols.append(target_col)

    df = df.dropna(subset=feature_cols).copy()
    for std_col in [c for c in feature_cols if c.startswith("roll_std_")]:
        df[std_col] = df[std_col].fillna(0.0)
    return df, feature_cols, target_cols
