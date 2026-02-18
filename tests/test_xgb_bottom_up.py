from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FORECAST_COLUMNS
from src.data import load_raw_data, prepare_daily_sales, prepare_daily_sales_by_category
from src.evaluate import make_walk_forward_splits
from src.features import build_direct_supervised_features
from src.train_xgb_by_category import (
    MODEL_NAME,
    train_and_predict_category_direct,
    validate_bottom_up_forecast_output,
)


def test_category_aggregation_integrity():
    raw = load_raw_data(Path("train.csv") / "train.csv")
    total_daily, _ = prepare_daily_sales(raw)
    by_category, _ = prepare_daily_sales_by_category(raw)
    regrouped = (
        by_category.groupby("date", as_index=False)["sales"]
        .sum()
        .rename(columns={"sales": "regrouped_sales"})
    )
    merged = total_daily.merge(regrouped, on="date", how="inner")
    assert np.allclose(merged["sales"].to_numpy(), merged["regrouped_sales"].to_numpy())


def test_feature_leakage_guard_for_rolling_features():
    idx = pd.date_range("2021-01-01", periods=80, freq="D")
    series = pd.Series(np.arange(80, dtype=float), index=idx)
    supervised, _, _ = build_direct_supervised_features(series, max_horizon=7)
    row = supervised.iloc[0]
    row_date = row["date"]
    expected = series.loc[row_date - pd.Timedelta(days=7) : row_date - pd.Timedelta(days=1)].mean()
    assert np.isclose(float(row["roll_mean_7"]), float(expected))


def test_direct_horizon_prediction_shape():
    idx = pd.date_range("2020-01-01", periods=180, freq="D")
    values = 100 + 10 * np.sin(np.arange(180) * 2 * np.pi / 7) + np.arange(180) * 0.1
    series = pd.Series(values, index=idx)
    anchor_date = idx[-1]
    preds, fitted = train_and_predict_category_direct(
        series=series,
        anchor_date=anchor_date,
        horizon=7,
        params={
            "objective": "reg:squarederror",
            "n_estimators": 30,
            "learning_rate": 0.1,
            "max_depth": 3,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": 42,
            "n_jobs": 1,
        },
    )
    assert len(preds) == 7
    assert len(fitted) == 7
    assert np.isfinite(preds).all()


def test_regrouped_forecast_schema_and_shape():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7).strftime("%Y-%m-%d"),
            "predicted_sales": np.ones(7),
            "lower_95": np.zeros(7),
            "upper_95": np.ones(7) * 2,
            "model_name": [MODEL_NAME] * 7,
            "train_end_date": ["2023-12-31"] * 7,
        }
    )
    assert list(df.columns) == FORECAST_COLUMNS
    validate_bottom_up_forecast_output(df, expected_horizon=7)


def test_interval_sanity():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7).strftime("%Y-%m-%d"),
            "predicted_sales": np.arange(7, dtype=float),
            "lower_95": np.arange(7, dtype=float),
            "upper_95": np.arange(7, dtype=float) + 1.0,
            "model_name": [MODEL_NAME] * 7,
            "train_end_date": ["2023-12-31"] * 7,
        }
    )
    validate_bottom_up_forecast_output(df, expected_horizon=7)


def test_cv_splitter_consistency():
    splits = make_walk_forward_splits(n_obs=320, horizon=7, step=7, folds=8)
    assert len(splits) == 8
    assert all(s.test_end_idx - s.test_start_idx == 7 for s in splits)


def test_comparison_artifact_structure():
    df = pd.DataFrame(
        [
            {"model_name": "sarimax_model", "cv_mae": 100.0, "cv_rmse": 130.0, "cv_smape": 20.0},
            {"model_name": MODEL_NAME, "cv_mae": 90.0, "cv_rmse": 120.0, "cv_smape": 18.0},
        ]
    ).sort_values("cv_mae")
    df["selected"] = df["cv_mae"].eq(df["cv_mae"].min())
    assert set(["model_name", "cv_mae", "cv_rmse", "cv_smape", "selected"]).issubset(df.columns)
    assert df["selected"].sum() == 1

