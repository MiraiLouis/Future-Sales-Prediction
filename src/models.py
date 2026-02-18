"""Forecast model definitions and fit/forecast wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import SARIMAX_ORDERS, SARIMAX_SEASONAL_ORDERS, SEASONAL_PERIOD


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    complexity: int
    params: dict[str, Any]


@dataclass
class ForecastOutput:
    predicted: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    fitted: Any


def build_model_specs() -> list[ModelSpec]:
    specs = [
        ModelSpec(name="naive", model_type="naive", complexity=1, params={}),
        ModelSpec(
            name="seasonal_naive",
            model_type="seasonal_naive",
            complexity=2,
            params={"seasonal_lag": SEASONAL_PERIOD},
        ),
        ModelSpec(
            name="holt_winters_add",
            model_type="holt_winters",
            complexity=3,
            params={"trend": "add", "seasonal": "add", "seasonal_periods": SEASONAL_PERIOD},
        ),
    ]

    for order in SARIMAX_ORDERS:
        for seasonal_order in SARIMAX_SEASONAL_ORDERS:
            p, d, q = order
            P, D, Q, s = seasonal_order
            specs.append(
                ModelSpec(
                    name=f"sarimax_{p}{d}{q}_{P}{D}{Q}{s}",
                    model_type="sarimax",
                    complexity=10 + p + d + q + P + D + Q,
                    params={
                        "order": order,
                        "seasonal_order": seasonal_order,
                    },
                )
            )
    return specs


def _normal_interval(pred: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    sigma = float(max(sigma, 1.0))
    lower = pred - 1.96 * sigma
    upper = pred + 1.96 * sigma
    return lower, upper


def _fit_forecast_naive(train: pd.Series, horizon: int) -> ForecastOutput:
    last = float(train.iloc[-1])
    pred = np.repeat(last, horizon)
    residuals = train.diff().dropna().to_numpy()
    sigma = np.std(residuals) if residuals.size else np.std(train.to_numpy())
    lower, upper = _normal_interval(pred, sigma)
    return ForecastOutput(predicted=pred, lower_95=lower, upper_95=upper, fitted={"last": last})


def _fit_forecast_seasonal_naive(train: pd.Series, horizon: int, seasonal_lag: int) -> ForecastOutput:
    if len(train) < seasonal_lag:
        raise ValueError("Not enough history for seasonal naive.")
    base = train.iloc[-seasonal_lag:].to_numpy()
    pred = np.resize(base, horizon)
    residuals = (train[seasonal_lag:] - train.shift(seasonal_lag)[seasonal_lag:]).to_numpy()
    sigma = np.std(residuals) if residuals.size else np.std(train.to_numpy())
    lower, upper = _normal_interval(pred, sigma)
    return ForecastOutput(predicted=pred, lower_95=lower, upper_95=upper, fitted={"base": base})


def _fit_forecast_holt_winters(
    train: pd.Series, horizon: int, trend: str, seasonal: str, seasonal_periods: int
) -> ForecastOutput:
    model = ExponentialSmoothing(
        train,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True, use_brute=True)
    pred = fitted.forecast(horizon).to_numpy()
    sigma = float(np.std(fitted.resid))
    lower, upper = _normal_interval(pred, sigma)
    return ForecastOutput(predicted=pred, lower_95=lower, upper_95=upper, fitted=fitted)


def _fit_forecast_sarimax(
    train: pd.Series, horizon: int, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]
) -> ForecastOutput:
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    pred_res = fitted.get_forecast(steps=horizon)
    pred = pred_res.predicted_mean.to_numpy()
    conf = pred_res.conf_int(alpha=0.05)
    lower = conf.iloc[:, 0].to_numpy()
    upper = conf.iloc[:, 1].to_numpy()
    return ForecastOutput(predicted=pred, lower_95=lower, upper_95=upper, fitted=fitted)


def fit_and_forecast(train: pd.Series, horizon: int, spec: ModelSpec) -> ForecastOutput:
    if spec.model_type == "naive":
        out = _fit_forecast_naive(train, horizon)
    elif spec.model_type == "seasonal_naive":
        out = _fit_forecast_seasonal_naive(train, horizon, **spec.params)
    elif spec.model_type == "holt_winters":
        out = _fit_forecast_holt_winters(train, horizon, **spec.params)
    elif spec.model_type == "sarimax":
        out = _fit_forecast_sarimax(train, horizon, **spec.params)
    else:
        raise ValueError(f"Unsupported model type: {spec.model_type}")

    out.predicted = np.clip(out.predicted, 0.0, None)
    out.lower_95 = np.clip(out.lower_95, 0.0, None)
    out.upper_95 = np.maximum(np.clip(out.upper_95, 0.0, None), out.lower_95)
    return out

