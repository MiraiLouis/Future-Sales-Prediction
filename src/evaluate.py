"""Backtesting and metric utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PARSIMONY_TOLERANCE
from .models import ModelSpec, fit_and_forecast


@dataclass(frozen=True)
class Split:
    fold: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int


def make_walk_forward_splits(
    n_obs: int, horizon: int, step: int, folds: int
) -> list[Split]:
    required = horizon * folds
    if n_obs <= required:
        raise ValueError("Not enough observations for requested folds/horizon.")

    test_end = n_obs
    splits: list[Split] = []
    for fold in range(folds, 0, -1):
        fold_end = test_end - (fold - 1) * step
        fold_start = fold_end - horizon
        if fold_start <= 0:
            raise ValueError("Split configuration leaves no training data.")
        splits.append(
            Split(
                fold=len(splits) + 1,
                train_end_idx=fold_start,
                test_start_idx=fold_start,
                test_end_idx=fold_end,
            )
        )
    return splits


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    numerator = 2.0 * np.abs(y_pred - y_true)
    values = np.where(denom == 0, 0.0, numerator / denom)
    return float(np.mean(values) * 100.0)


def evaluate_models(
    series: pd.Series, specs: list[ModelSpec], horizon: int, step: int, folds: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = make_walk_forward_splits(len(series), horizon, step, folds)
    fold_rows: list[dict] = []
    pred_rows: list[dict] = []

    for split in splits:
        train = series.iloc[: split.train_end_idx]
        actual = series.iloc[split.test_start_idx : split.test_end_idx]
        actual_dates = actual.index
        y_true = actual.to_numpy()

        for spec in specs:
            try:
                out = fit_and_forecast(train, horizon, spec)
                y_pred = out.predicted
                m_mae = mae(y_true, y_pred)
                m_rmse = rmse(y_true, y_pred)
                m_smape = smape(y_true, y_pred)
            except Exception:
                y_pred = np.repeat(np.nan, len(y_true))
                m_mae = np.inf
                m_rmse = np.inf
                m_smape = np.inf

            fold_rows.append(
                {
                    "fold": split.fold,
                    "model_name": spec.name,
                    "mae": m_mae,
                    "rmse": m_rmse,
                    "smape": m_smape,
                }
            )

            for dt, yt, yp in zip(actual_dates, y_true, y_pred):
                pred_rows.append(
                    {
                        "fold": split.fold,
                        "date": dt,
                        "model_name": spec.name,
                        "actual": float(yt),
                        "predicted": float(yp) if np.isfinite(yp) else np.nan,
                    }
                )

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(pred_rows)
    summary = (
        fold_df.groupby("model_name", as_index=False)[["mae", "rmse", "smape"]]
        .mean()
        .rename(columns={"mae": "cv_mae", "rmse": "cv_rmse", "smape": "cv_smape"})
        .sort_values("cv_mae")
    )
    return summary, fold_df, pred_df


def select_model(summary_df: pd.DataFrame, specs: list[ModelSpec]) -> pd.DataFrame:
    spec_map = {s.name: s for s in specs}
    scored = summary_df.copy()
    scored["complexity"] = scored["model_name"].map(lambda n: spec_map[n].complexity)
    best_mae = scored["cv_mae"].min()
    threshold = best_mae * (1.0 + PARSIMONY_TOLERANCE)
    contenders = scored[scored["cv_mae"] <= threshold].copy()
    selected_name = (
        contenders.sort_values(["complexity", "cv_mae", "model_name"]).iloc[0]["model_name"]
    )
    scored["selected"] = scored["model_name"].eq(selected_name)
    return scored.sort_values(["selected", "cv_mae"], ascending=[False, True]).drop(
        columns=["complexity"]
    )


def summarize_fold_metrics(
    fold_df: pd.DataFrame, model_col: str = "model_name"
) -> pd.DataFrame:
    """Aggregate fold metrics into CV summary metrics."""
    required_cols = {model_col, "mae", "rmse", "smape"}
    missing = required_cols - set(fold_df.columns)
    if missing:
        raise ValueError(f"Missing required metric columns: {sorted(missing)}")
    return (
        fold_df.groupby(model_col, as_index=False)[["mae", "rmse", "smape"]]
        .mean()
        .rename(columns={model_col: "model_name", "mae": "cv_mae", "rmse": "cv_rmse", "smape": "cv_smape"})
        .sort_values("cv_mae")
    )
