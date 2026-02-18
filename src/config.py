"""Project configuration constants."""

from pathlib import Path

RANDOM_SEED = 42

DATA_PATH = Path("train.csv") / "train.csv"
OUTPUTS_DIR = Path("outputs")
EDA_DIR = OUTPUTS_DIR / "eda"
MODELS_DIR = OUTPUTS_DIR / "models"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"

FORECAST_HORIZON = 7
CV_FOLDS = 8
CV_STEP = 7
SEASONAL_PERIOD = 7
PARSIMONY_TOLERANCE = 0.02

SARIMAX_ORDERS = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
SARIMAX_SEASONAL_ORDERS = [(0, 1, 1, 7), (1, 1, 0, 7), (1, 1, 1, 7)]

FORECAST_COLUMNS = [
    "date",
    "predicted_sales",
    "lower_95",
    "upper_95",
    "model_name",
    "train_end_date",
]

