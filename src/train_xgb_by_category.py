"""Category-level direct XGBoost forecasting with bottom-up regrouping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .config import (
    CV_FOLDS,
    CV_STEP,
    DATA_PATH,
    FORECAST_COLUMNS,
    FORECAST_HORIZON,
    FORECASTS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)
from .data import load_raw_data, prepare_daily_sales, prepare_daily_sales_by_category
from .evaluate import mae, make_walk_forward_splits, rmse, smape, summarize_fold_metrics
from .features import build_direct_supervised_features

MODEL_NAME = "xgb_bottom_up_category_direct"


def _xgb_params() -> dict:
    return {
        "objective": "reg:squarederror",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
    }


def _ensure_dirs() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FORECASTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_dir = MODELS_DIR / "xgb_bottom_up"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def validate_bottom_up_forecast_output(df: pd.DataFrame, expected_horizon: int) -> None:
    if len(df) != expected_horizon:
        raise AssertionError(f"Expected {expected_horizon} forecast rows, got {len(df)}")
    missing_cols = set(FORECAST_COLUMNS) - set(df.columns)
    if missing_cols:
        raise AssertionError(f"Missing output columns: {sorted(missing_cols)}")
    if (df["predicted_sales"] < 0).any():
        raise AssertionError("Negative values in predicted_sales.")
    if (df["lower_95"] < 0).any():
        raise AssertionError("Negative values in lower_95.")
    if (df["upper_95"] < df["lower_95"]).any():
        raise AssertionError("upper_95 must be >= lower_95.")


def _build_category_series_map(daily_by_category: pd.DataFrame) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for category in sorted(daily_by_category["category"].unique()):
        s = (
            daily_by_category[daily_by_category["category"] == category]
            .set_index("date")["sales"]
            .asfreq("D")
        )
        out[category] = s
    return out


def train_and_predict_category_direct(
    series: pd.Series, anchor_date: pd.Timestamp, horizon: int, params: dict
) -> tuple[np.ndarray, dict[int, XGBRegressor]]:
    supervised, feature_cols, _ = build_direct_supervised_features(
        series=series, max_horizon=horizon
    )
    pred_row = supervised.loc[supervised["date"] == anchor_date, feature_cols]
    if pred_row.empty:
        raise ValueError(f"No feature row found for anchor date {anchor_date}")

    preds = np.zeros(horizon, dtype=float)
    fitted: dict[int, XGBRegressor] = {}
    for h in range(1, horizon + 1):
        target_col = f"y_tplus_{h}"
        train_cutoff = anchor_date - pd.Timedelta(days=h)
        train_df = supervised[
            (supervised["date"] <= train_cutoff) & (supervised[target_col].notna())
        ]
        if train_df.empty:
            raise ValueError(f"No training rows available for horizon {h}.")
        model = XGBRegressor(**params)
        model.fit(train_df[feature_cols], train_df[target_col])
        preds[h - 1] = max(float(model.predict(pred_row)[0]), 0.0)
        fitted[h] = model
    return preds, fitted


def _build_residual_quantiles(residual_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, grp in residual_df.groupby("horizon_day"):
        rows.append(
            {
                "horizon_day": int(h),
                "residual_q025": float(grp["residual"].quantile(0.025)),
                "residual_q975": float(grp["residual"].quantile(0.975)),
            }
        )
    return pd.DataFrame(rows).sort_values("horizon_day")


def _load_sarimax_selected_metrics() -> pd.Series:
    path = MODELS_DIR / "model_comparison.csv"
    if not path.exists():
        from .train_and_forecast import run_pipeline

        run_pipeline()
    df = pd.read_csv(path)
    selected = df[df["selected"] == True]
    if selected.empty:
        selected = df.nsmallest(1, "cv_mae")
    return selected.iloc[0][["model_name", "cv_mae", "cv_rmse", "cv_smape"]]


def run_xgb_bottom_up_pipeline() -> dict[str, str]:
    artifact_dir = _ensure_dirs()
    raw_df = load_raw_data(DATA_PATH)
    total_daily, _ = prepare_daily_sales(raw_df)
    daily_by_category, _ = prepare_daily_sales_by_category(raw_df)

    total_series = total_daily.set_index("date")["sales"].asfreq("D")
    category_series_map = _build_category_series_map(daily_by_category)

    if len(total_series) != next(iter(category_series_map.values())).shape[0]:
        raise AssertionError("Category series index length does not match total series.")

    splits = make_walk_forward_splits(
        n_obs=len(total_series),
        horizon=FORECAST_HORIZON,
        step=CV_STEP,
        folds=CV_FOLDS,
    )
    params = _xgb_params()
    fold_rows: list[dict] = []
    residual_rows: list[dict] = []

    for split in splits:
        anchor_date = total_series.index[split.train_end_idx - 1]
        actual = total_series.iloc[split.test_start_idx : split.test_end_idx].to_numpy()
        pred_total = np.zeros(FORECAST_HORIZON, dtype=float)

        for category, series in category_series_map.items():
            preds, _ = train_and_predict_category_direct(
                series=series,
                anchor_date=anchor_date,
                horizon=FORECAST_HORIZON,
                params=params,
            )
            pred_total += preds

        m_mae = mae(actual, pred_total)
        m_rmse = rmse(actual, pred_total)
        m_smape = smape(actual, pred_total)
        fold_rows.append(
            {
                "fold": split.fold,
                "model_name": MODEL_NAME,
                "mae": m_mae,
                "rmse": m_rmse,
                "smape": m_smape,
            }
        )
        for h, (yt, yp) in enumerate(zip(actual, pred_total), start=1):
            residual_rows.append(
                {
                    "fold": split.fold,
                    "horizon_day": h,
                    "actual": float(yt),
                    "predicted": float(yp),
                    "residual": float(yt - yp),
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    residual_df = pd.DataFrame(residual_rows)
    xgb_summary = summarize_fold_metrics(fold_df)

    fold_metrics_path = MODELS_DIR / "fold_metrics_xgb_bottom_up.csv"
    fold_df.to_csv(fold_metrics_path, index=False)
    residual_df.to_csv(MODELS_DIR / "residuals_xgb_bottom_up.csv", index=False)

    quantiles_df = _build_residual_quantiles(residual_df)
    quantiles_path = artifact_dir / "residual_quantiles.csv"
    quantiles_df.to_csv(quantiles_path, index=False)

    anchor_date = total_series.index[-1]
    final_pred_total = np.zeros(FORECAST_HORIZON, dtype=float)
    model_registry: dict[str, dict[int, XGBRegressor]] = {}

    for category, series in category_series_map.items():
        preds, models = train_and_predict_category_direct(
            series=series,
            anchor_date=anchor_date,
            horizon=FORECAST_HORIZON,
            params=params,
        )
        final_pred_total += preds
        model_registry[category] = models

    next_dates = pd.date_range(
        anchor_date + pd.Timedelta(days=1), periods=FORECAST_HORIZON, freq="D"
    )
    q_by_h = quantiles_df.set_index("horizon_day")
    lower = []
    upper = []
    for h in range(1, FORECAST_HORIZON + 1):
        q025 = float(q_by_h.loc[h, "residual_q025"])
        q975 = float(q_by_h.loc[h, "residual_q975"])
        low = max(final_pred_total[h - 1] + q025, 0.0)
        up = max(final_pred_total[h - 1] + q975, low)
        lower.append(low)
        upper.append(up)

    forecast_df = pd.DataFrame(
        {
            "date": next_dates.strftime("%Y-%m-%d"),
            "predicted_sales": np.round(final_pred_total, 2),
            "lower_95": np.round(lower, 2),
            "upper_95": np.round(upper, 2),
            "model_name": MODEL_NAME,
            "train_end_date": anchor_date.strftime("%Y-%m-%d"),
        }
    )
    validate_bottom_up_forecast_output(forecast_df, FORECAST_HORIZON)

    forecast_path = FORECASTS_DIR / "forecast_next_7_days_xgb_bottom_up.csv"
    forecast_df.to_csv(forecast_path, index=False)

    sarimax_row = _load_sarimax_selected_metrics()
    xgb_row = xgb_summary.iloc[0]
    comparison_df = pd.DataFrame(
        [
            {
                "model_name": sarimax_row["model_name"],
                "cv_mae": float(sarimax_row["cv_mae"]),
                "cv_rmse": float(sarimax_row["cv_rmse"]),
                "cv_smape": float(sarimax_row["cv_smape"]),
            },
            {
                "model_name": MODEL_NAME,
                "cv_mae": float(xgb_row["cv_mae"]),
                "cv_rmse": float(xgb_row["cv_rmse"]),
                "cv_smape": float(xgb_row["cv_smape"]),
            },
        ]
    ).sort_values("cv_mae")
    comparison_df["selected"] = comparison_df["cv_mae"].eq(comparison_df["cv_mae"].min())
    comparison_path = MODELS_DIR / "model_comparison_bottom_up.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # Lightweight, reproducible metadata artifact.
    meta = {
        "model_name": MODEL_NAME,
        "params": params,
        "categories": sorted(category_series_map.keys()),
        "forecast_horizon": FORECAST_HORIZON,
        "residual_quantiles_file": str(quantiles_path),
    }
    (artifact_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary_txt = "\n".join(
        [
            f"Model: {MODEL_NAME}",
            "CV metrics:",
            xgb_summary.to_string(index=False),
            f"Forecast period: {forecast_df['date'].iloc[0]} to {forecast_df['date'].iloc[-1]}",
            f"Forecast total sales: {forecast_df['predicted_sales'].sum():.2f}",
            "Daily breakdown:",
            forecast_df[["date", "predicted_sales", "lower_95", "upper_95"]].to_string(index=False),
            "",
            "Head-to-head comparison:",
            comparison_df.to_string(index=False),
        ]
    )
    summary_path = MODELS_DIR / "run_summary_xgb_bottom_up.txt"
    summary_path.write_text(summary_txt, encoding="utf-8")

    return {
        "xgb_fold_metrics_csv": str(fold_metrics_path),
        "xgb_forecast_csv": str(forecast_path),
        "comparison_csv": str(comparison_path),
        "summary_txt": str(summary_path),
    }


if __name__ == "__main__":
    outputs = run_xgb_bottom_up_pipeline()
    print("XGBoost bottom-up pipeline completed.")
    for key, value in outputs.items():
        print(f"{key}: {value}")
