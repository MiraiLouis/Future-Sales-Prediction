"""Train models, evaluate with walk-forward CV, and forecast next 7 days."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    CV_FOLDS,
    CV_STEP,
    DATA_PATH,
    EDA_DIR,
    FORECAST_COLUMNS,
    FORECAST_HORIZON,
    FORECASTS_DIR,
    MODELS_DIR,
)
from .data import load_raw_data, prepare_daily_sales
from .evaluate import evaluate_models, make_walk_forward_splits, select_model
from .models import build_model_specs, fit_and_forecast


def _ensure_dirs() -> None:
    for path in [EDA_DIR, MODELS_DIR, FORECASTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def _save_cv_plot(pred_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    model_df = pred_df[pred_df["model_name"] == model_name].copy()
    if model_df.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    for fold, fold_df in model_df.groupby("fold"):
        fold_df = fold_df.sort_values("date")
        ax.plot(
            fold_df["date"],
            fold_df["actual"],
            color="black",
            linewidth=1.3,
            alpha=0.5 if fold != model_df["fold"].max() else 0.95,
        )
        ax.plot(
            fold_df["date"],
            fold_df["predicted"],
            linewidth=1.0,
            alpha=0.7,
            label=f"{model_name} fold {fold}",
        )
    ax.set_title(f"Walk-Forward Actual vs Predicted: {model_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(residuals, linewidth=1.0)
    axes[0].axhline(0.0, color="red", linestyle="--", linewidth=1.0)
    axes[0].set_title("Residuals Over Time")
    axes[0].set_xlabel("Observation")
    axes[0].set_ylabel("Residual")
    axes[0].grid(alpha=0.2)

    axes[1].hist(residuals, bins=20, alpha=0.8, edgecolor="black")
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _validate_forecast_output(df: pd.DataFrame, expected_horizon: int) -> None:
    if len(df) != expected_horizon:
        raise AssertionError(f"Expected {expected_horizon} forecast rows, got {len(df)}")
    missing_cols = set(FORECAST_COLUMNS) - set(df.columns)
    if missing_cols:
        raise AssertionError(f"Missing output columns: {sorted(missing_cols)}")
    if (df["predicted_sales"] < 0).any():
        raise AssertionError("Negative forecast values found in predicted_sales.")
    if (df["lower_95"] < 0).any():
        raise AssertionError("Negative forecast values found in lower_95.")
    if (df["upper_95"] < df["lower_95"]).any():
        raise AssertionError("upper_95 is lower than lower_95 for some rows.")


def run_pipeline() -> dict[str, str]:
    _ensure_dirs()

    raw_df = load_raw_data(DATA_PATH)
    daily_df, quality = prepare_daily_sales(raw_df)
    series = daily_df.set_index("date")["sales"].asfreq("D")

    specs = build_model_specs()
    summary_df, fold_df, pred_df = evaluate_models(
        series=series,
        specs=specs,
        horizon=FORECAST_HORIZON,
        step=CV_STEP,
        folds=CV_FOLDS,
    )
    comparison_df = select_model(summary_df, specs)
    comparison_path = MODELS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    fold_df.to_csv(MODELS_DIR / "fold_metrics.csv", index=False)

    for model_name in comparison_df["model_name"].tolist():
        _save_cv_plot(
            pred_df,
            model_name=model_name,
            out_path=MODELS_DIR / f"cv_actual_vs_pred_{model_name}.png",
        )

    selected_name = comparison_df.loc[comparison_df["selected"], "model_name"].iloc[0]
    selected_spec = next(s for s in specs if s.name == selected_name)

    cv_pred_selected = pred_df[pred_df["model_name"] == selected_name].dropna()
    _save_residual_diagnostics(
        y_true=cv_pred_selected["actual"].to_numpy(),
        y_pred=cv_pred_selected["predicted"].to_numpy(),
        out_path=MODELS_DIR / f"residual_diagnostics_{selected_name}.png",
    )

    final_out = fit_and_forecast(series, FORECAST_HORIZON, selected_spec)
    next_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=FORECAST_HORIZON, freq="D")
    forecast_df = pd.DataFrame(
        {
            "date": next_dates.strftime("%Y-%m-%d"),
            "predicted_sales": np.round(final_out.predicted, 2),
            "lower_95": np.round(final_out.lower_95, 2),
            "upper_95": np.round(final_out.upper_95, 2),
            "model_name": selected_name,
            "train_end_date": series.index[-1].strftime("%Y-%m-%d"),
        }
    )
    _validate_forecast_output(forecast_df, FORECAST_HORIZON)

    forecast_path = FORECASTS_DIR / "forecast_next_7_days.csv"
    forecast_df.to_csv(forecast_path, index=False)

    model_payload = {
        "model_name": selected_name,
        "spec": selected_spec,
        "fitted": final_out.fitted,
        "quality_report": quality,
    }
    with open(MODELS_DIR / "selected_model.pkl", "wb") as f:
        pickle.dump(model_payload, f)

    summary_text = "\n".join(
        [
            f"Selected model: {selected_name}",
            "Cross-validation metrics (mean):",
            comparison_df.to_string(index=False),
            f"Forecast period: {forecast_df['date'].iloc[0]} to {forecast_df['date'].iloc[-1]}",
            f"Forecast total sales: {forecast_df['predicted_sales'].sum():.2f}",
            "Daily breakdown:",
            forecast_df[["date", "predicted_sales"]].to_string(index=False),
        ]
    )
    summary_path = MODELS_DIR / "run_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    # Lightweight assertions requested in project plan.
    assert daily_df["date"].is_monotonic_increasing
    assert daily_df["date"].nunique() == len(daily_df)
    assert make_walk_forward_splits(len(series), FORECAST_HORIZON, CV_STEP, CV_FOLDS)

    return {
        "comparison_csv": str(comparison_path),
        "forecast_csv": str(forecast_path),
        "summary_txt": str(summary_path),
    }


if __name__ == "__main__":
    outputs = run_pipeline()
    print("Pipeline completed.")
    for key, value in outputs.items():
        print(f"{key}: {value}")

