"""Study design shared by every model family (tabular ML, SARIMAX, ST-GNN).

Everything that must be identical across models for their results to be comparable
lives here: periods, the high-demand threshold, evaluation folds and metrics.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "respiratory"
WEATHER = ["temp_mean", "temp_max", "temp_min", "humidity", "rain_mm", "wind_ms",
           "pressure_hpa", "gust_ms", "radiation_mj", "cloud_pct"]
AIR = ["pm25", "pm10", "o3", "no2", "co"]

PANDEMIC = ("2020-01-01", "2021-12-31")
POSTPANDEMIC_START = "2022-01-01"

# Fixed per-hospital threshold from a normal pre-pandemic year that is never a test year,
# so the definition of a high-demand day is the same in every fold and leaks nothing.
THRESHOLD_YEAR = 2019
THRESHOLD_QUANTILE = 0.75


@dataclass(frozen=True)
class Fold:
    name: str
    train: tuple[tuple[str, str], ...]  # one or more (start, end) periods; gaps allowed
    test: tuple[str, str]
    # When set, each seed trains on this many days drawn at random from `train` (all
    # hospitals of a drawn day are kept, so rows = n_days x hospitals).
    n_days: int | None = None


def year(y: int) -> tuple[str, str]:
    return (f"{y}-01-01", f"{y}-12-31")


def years(a: int, b: int) -> tuple[str, str]:
    return (f"{a}-01-01", f"{b}-12-31")


# Development split: hyperparameters are chosen here (tune.py) and then frozen, so 2023 is
# never a test year and every test year comes after all the data that shaped the models.
TUNE_FOLD = Fold("tune2023", (year(2022),), year(2023))

# Expanding post-pandemic window: no regime mixing, training grows 2 -> 3 years.
PCA_FOLDS = [
    Fold("test2024", (years(2022, 2023),), year(2024)),
    Fold("test2025", (years(2022, 2024),), year(2025)),
]

# Does pre-pandemic history help? Same test year; 2017-2019 matches post-pandemic levels.
HISTORY_FOLDS = [
    Fold("A_post", (years(2022, 2024),), year(2025)),
    Fold("B_pre_post", (years(2017, 2019), years(2022, 2024)), year(2025)),
    Fold("C_with_pandemic", (years(2017, 2024),), year(2025)),
]


# How small can training get? Same test year as the other experiments; random days of 2024
# keep every season in training, which the last-N-days window would not for small N.
SMALL_DAYS = (10, 20, 40, 80, 160, 365)
SMALL_FOLDS = [Fold(f"days{d:03d}", (year(2024),), year(2025), n_days=d) for d in SMALL_DAYS]


def in_periods(dates: pd.Series, periods) -> pd.Series:
    mask = pd.Series(False, index=dates.index)
    for start, end in periods:
        mask |= dates.between(pd.Timestamp(start), pd.Timestamp(end))
    return mask


def thresholds(panel: pd.DataFrame, quantile: float = THRESHOLD_QUANTILE) -> pd.Series:
    ref = panel[panel["date"].dt.year == THRESHOLD_YEAR]
    return ref.groupby("hospital_code")[TARGET].quantile(quantile)


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


def class_metrics(y: np.ndarray, pred: np.ndarray, thr: np.ndarray) -> dict:
    """Accuracy, precision, recall and F1 of the high-demand class derived from counts."""
    true, hat = y > thr, pred > thr
    tp = np.sum(hat & true)
    fp = np.sum(hat & ~true)
    fn = np.sum(~hat & true)
    tn = np.sum(~hat & ~true)
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        "recall": float(rec),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else np.nan,
        "balanced_accuracy": float((rec + spec) / 2),
    }
