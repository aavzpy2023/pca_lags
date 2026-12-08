"""Model-specific views of the hospital-day panel. Only the tabular view exists so far.

Run as a script to export the tabular view (one row per hospital-day, lags as columns):
  python features.py --start-year 2025 --end-year 2025 [--hospital 109101]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from design import AIR, TARGET, WEATHER

WEATHER_LAGS = 28
AIR_LAGS = 14
COVID_WINDOW = 7

CALENDAR = ["month", "day_of_month", "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri",
            "dow_sat", "dow_sun", "is_holiday"]
# Annual harmonics give linear models a smooth seasonal curve that "month" cannot.
HARMONICS = 2
SEASONAL = [f"doy_{f}{k}" for k in range(1, HARMONICS + 1) for f in ("sin", "cos")]
REGIME = ["pandemic", "postpandemic"]
COVID_FEATURE = f"covid_mean{COVID_WINDOW}_l1"

# Autoregressive inputs: the count known at the close of day t-1. Every lag stays within the
# 28-day purge of the stacking's inner folds, so the purge still covers them.
TARGET_LAGS = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)
TARGET_WINDOWS = (7, 28)
TARGET_FEATURES = ([f"{TARGET}_l{k}" for k in TARGET_LAGS]
                   + [f"{TARGET}_mean{w}_l1" for w in TARGET_WINDOWS])


def env_lag_columns(min_lag: int = 1) -> list[str]:
    return ([f"{v}_l{k}" for v in WEATHER for k in range(min_lag, WEATHER_LAGS + 1)]
            + [f"{v}_l{k}" for v in AIR for k in range(min_lag, AIR_LAGS + 1)])


def tabular(panel: pd.DataFrame, min_lag: int = 1) -> pd.DataFrame:
    """One row per hospital-day with lagged environment, lagged target and lagged COVID load.

    Lags count rows, so the panel must be a gap-free daily grid per hospital; it is,
    because extract_data.py builds the full grid (including 2020-2021) before any filtering.
    """
    panel = panel.sort_values(["hospital_code", "date"]).reset_index(drop=True)
    steps = panel.groupby("hospital_code")["date"].diff().dropna()
    if not (steps == pd.Timedelta(days=1)).all():
        raise ValueError("Panel is not a gap-free daily grid per hospital")

    g = panel.groupby("hospital_code", sort=False)
    lagged = {
        f"{v}_l{k}": g[v].shift(k).astype(np.float32)
        for variables, max_lag in ((WEATHER, WEATHER_LAGS), (AIR, AIR_LAGS))
        for v in variables
        for k in range(min_lag, max_lag + 1)
    }
    # Same-day COVID attentions come from the same report as the target: lag it.
    lagged[COVID_FEATURE] = g["covid"].transform(
        lambda s: s.shift(1).rolling(COVID_WINDOW, min_periods=1).mean())
    # Unreported days are NaN in the target; the means skip them, the lags stay NaN.
    for k in TARGET_LAGS:
        lagged[f"{TARGET}_l{k}"] = g[TARGET].shift(k).astype(np.float32)
    for w in TARGET_WINDOWS:
        lagged[f"{TARGET}_mean{w}_l1"] = g[TARGET].transform(
            lambda s, w=w: s.shift(1).rolling(w, min_periods=w // 2).mean()).astype(np.float32)
    angle = 2 * np.pi * panel["date"].dt.dayofyear.to_numpy() / 365.25
    for k in range(1, HARMONICS + 1):
        lagged[f"doy_sin{k}"] = np.sin(k * angle)
        lagged[f"doy_cos{k}"] = np.cos(k * angle)
    return pd.concat([panel, pd.DataFrame(lagged)], axis=1)


def main():
    code_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Export the hospital-day tabular view with lags")
    p.add_argument("--panel", type=Path, default=code_dir / "panel_hospital_daily.csv")
    p.add_argument("--start-year", type=int, default=2025)
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument("--hospital", action="append",
                   help="hospital_code to keep; repeat the flag for several")
    p.add_argument("--include-l0", action="store_true")
    args = p.parse_args()

    panel = pd.read_csv(args.panel, dtype={"hospital_code": str, "commune_code": str},
                        parse_dates=["date"])
    # Lags are built on the whole panel so the first days of the range keep their history.
    data = tabular(panel, min_lag=0 if args.include_l0 else 1)
    data = data[data["date"].dt.year.between(args.start_year, args.end_year)]
    if args.hospital:
        data = data[data["hospital_code"].isin(args.hospital)]
    if data.empty:
        raise SystemExit("No rows for that selection")

    span = (str(args.start_year) if args.start_year == args.end_year
            else f"{args.start_year}_{args.end_year}")
    suffix = f"_{'_'.join(args.hospital)}" if args.hospital else ""
    out = code_dir / f"dataset_hospital_lags_{span}{suffix}.csv"
    data.to_csv(out, index=False, float_format="%.4g")
    print(f"{out.name}: {len(data)} rows, {data['hospital_code'].nunique()} hospitals, "
          f"{len(env_lag_columns(0 if args.include_l0 else 1))} environmental lags")


if __name__ == "__main__":
    main()
