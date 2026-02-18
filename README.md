# Sales Prediction (7-Day Forecast)

This project performs exploratory data analysis (EDA) on transaction-level sales data and forecasts total sales for the next 7 days after the last training date.

## Data Contract
- Input file: `train.csv/train.csv`
- Required columns:
  - `Order Date` (`dd/MM/yyyy`)
  - `Sales` (numeric)

The pipeline converts transactions into a continuous daily time series:
- `date` (daily frequency, no gaps)
- `sales` (float)

## Models Compared
- Naive
- Seasonal Naive (`lag=7`)
- Holt-Winters additive (trend + weekly seasonality)
- SARIMAX grid:
  - `(p,d,q)` in `{(1,1,1), (2,1,1), (1,1,2)}`
  - Seasonal `(P,D,Q,7)` in `{(0,1,1,7), (1,1,0,7), (1,1,1,7)}`

Selection rule:
- Primary metric: CV MAE
- Parsimony: if models are within 2% of best MAE, pick the least complex model.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Training + Forecast
```powershell
py -m src.train_and_forecast
```

## Run XGBoost Bottom-Up (Category) Forecast
```powershell
py -m src.train_xgb_by_category
```

## Run Tests
```powershell
py -m pytest -q
```

## Outputs
- Forecast CSV: `outputs/forecasts/forecast_next_7_days.csv`
- Forecast CSV (XGB bottom-up): `outputs/forecasts/forecast_next_7_days_xgb_bottom_up.csv`
- Model comparison: `outputs/models/model_comparison.csv`
- Model comparison (SARIMAX vs XGB bottom-up): `outputs/models/model_comparison_bottom_up.csv`
- Fold metrics: `outputs/models/fold_metrics.csv`
- Fold metrics (XGB bottom-up): `outputs/models/fold_metrics_xgb_bottom_up.csv`
- Selected model artifact: `outputs/models/selected_model.pkl`
- Run summary: `outputs/models/run_summary.txt`
- Run summary (XGB bottom-up): `outputs/models/run_summary_xgb_bottom_up.txt`
- CV plots and residual diagnostics: `outputs/models/*.png`

## EDA Notebook
- `notebooks/01_eda_sales.ipynb`

Notebook covers:
- Data quality checks and null profile
- Daily trend + rolling means (7/30)
- Weekly seasonality profile
- Monthly / year-over-year views
- Outlier diagnostics (IQR, z-score)
- ADF and KPSS stationarity checks

## Notes
- Missing dates are treated as zero-sales days.
- Forecasts and confidence bounds are clipped to non-negative values.
- No external regressors are used in v1.
