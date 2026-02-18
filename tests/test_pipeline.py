from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FORECAST_COLUMNS
from src.data import load_raw_data, prepare_daily_sales
from src.evaluate import make_walk_forward_splits
from src.models import ModelSpec, fit_and_forecast
from src.train_and_forecast import _validate_forecast_output


def test_date_parsing_and_range_integrity():
    df = load_raw_data(Path("train.csv") / "train.csv")
    daily, report = prepare_daily_sales(df)
    assert str(report.min_date.date()) == "2015-01-03"
    assert str(report.max_date.date()) == "2018-12-30"
    assert daily["date"].min() == report.min_date
    assert daily["date"].max() == report.max_date


def test_daily_aggregation_known_date():
    df = load_raw_data(Path("train.csv") / "train.csv")
    daily, _ = prepare_daily_sales(df)
    target_date = pd.Timestamp("2018-12-30")
    daily_value = float(daily.loc[daily["date"] == target_date, "sales"].iloc[0])

    parsed = df.copy()
    parsed["Order Date"] = pd.to_datetime(parsed["Order Date"], dayfirst=True, errors="coerce")
    parsed["Sales"] = pd.to_numeric(parsed["Sales"], errors="coerce")
    raw_value = float(parsed.loc[parsed["Order Date"] == target_date, "Sales"].sum())
    assert np.isclose(daily_value, raw_value)


def test_reindex_has_no_gaps():
    df = load_raw_data(Path("train.csv") / "train.csv")
    daily, _ = prepare_daily_sales(df)
    diffs = daily["date"].diff().dropna().dt.days
    assert (diffs == 1).all()


def test_missing_days_filled_with_zero():
    sample = pd.DataFrame(
        {
            "Order Date": ["01/01/2020", "03/01/2020"],
            "Sales": [10.0, 5.0],
        }
    )
    daily, _ = prepare_daily_sales(sample)
    mid_date = pd.Timestamp("2020-01-02")
    assert float(daily.loc[daily["date"] == mid_date, "sales"].iloc[0]) == 0.0


def test_backtest_split_shape():
    splits = make_walk_forward_splits(n_obs=300, horizon=7, step=7, folds=8)
    assert len(splits) == 8
    assert all(s.test_end_idx - s.test_start_idx == 7 for s in splits)
    assert all(s.train_end_idx > 0 for s in splits)


def test_forecast_shape_is_7_rows():
    idx = pd.date_range("2020-01-01", periods=28, freq="D")
    series = pd.Series(np.arange(28, dtype=float), index=idx)
    spec = ModelSpec(name="naive", model_type="naive", complexity=1, params={})
    out = fit_and_forecast(series, horizon=7, spec=spec)
    assert len(out.predicted) == 7


def test_forecast_schema_and_non_negative_constraints():
    forecast = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7).strftime("%Y-%m-%d"),
            "predicted_sales": np.ones(7),
            "lower_95": np.zeros(7),
            "upper_95": np.ones(7) * 2,
            "model_name": ["naive"] * 7,
            "train_end_date": ["2023-12-31"] * 7,
        }
    )
    assert list(forecast.columns) == FORECAST_COLUMNS
    _validate_forecast_output(forecast, expected_horizon=7)

