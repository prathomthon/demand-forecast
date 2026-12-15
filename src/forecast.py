"""Forecasting models and accuracy metrics."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")


def seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Baseline: next year's month = same month last year."""
    last_year = train.values[-12:]
    return np.array([last_year[i % 12] for i in range(horizon)], dtype=float)


def moving_average(train: pd.Series, horizon: int, window: int = 3) -> np.ndarray:
    """Baseline that ignores seasonality: flat average of the last `window` months."""
    return np.repeat(train.values[-window:].mean(), horizon).astype(float)


def holt_winters(train: pd.Series, horizon: int):
    """Holt-Winters: level + damped trend + multiplicative yearly seasonality.

    Returns (forecast, in-sample residuals). Residuals are used later to
    size safety stock, so the model's own error drives the buffer size.
    """
    model = ExponentialSmoothing(
        train.astype(float),
        trend="add",
        damped_trend=True,
        seasonal="mul",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)
    fc = model.forecast(horizon).clip(lower=0).values
    resid = (train - model.fittedvalues).values
    return fc, resid


def wape(actual, forecast) -> float:
    """Weighted Absolute % Error = sum|A-F| / sum A. Robust when some months are small."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return np.abs(actual - forecast).sum() / actual.sum()


def bias(actual, forecast) -> float:
    """Positive = over-forecast (risk of overstock), negative = under-forecast (stockout)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return (forecast.sum() - actual.sum()) / actual.sum()
