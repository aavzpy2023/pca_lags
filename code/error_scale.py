"""Scale of the forecast error: WAPE, a Poisson noise floor and the winter season.

Nothing is refitted; predictions come from results_paper and results_noenv_cost (condition
"none"), with the absolute error averaged over the three seeds row by row as in
block_contrast.py.

  wape     sum |error| / sum observed, per test year, condition and model.
  floor    expected MAE of a forecaster that knew each hospital-day's mean count exactly,
           if counts were Poisson around it: mean of E|Y - lam|, Y ~ Poisson(lam). lam is
           the centred 15-day mean of the observed counts of the hospital (a proxy for
           the true rate). Overdispersion only raises the irreducible error, so the
           floor is a lower reference, not an attainable target.
  winter   MAE in June-August (austral winter, the respiratory peak) and in the rest of
           the year, and the env contrast MAE(lags) - MAE(none) restricted to winter with
           a circular 7-day block bootstrap over the winter days.

  python error_scale.py --with-lags results_paper --without-lags results_noenv_cost
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from block_contrast import (ENV, FOLDS, MODELS, NAIVE_REF, SEED, block_weights,
                            read_predictions, seed_mean_abs_err)

CODE_DIR = Path(__file__).resolve().parent
WINTER = (6, 7, 8)
WINDOW = 15


def poisson_mad(lam: np.ndarray) -> np.ndarray:
    """E|Y - lam| for Y ~ Poisson(lam), by summing the pmf over a support that covers lam."""
    y = np.arange(int(lam.max() + 12 * np.sqrt(lam.max()) + 20))
    pmf = poisson.pmf(y[None, :], lam[:, None])
    return (pmf * np.abs(y[None, :] - lam[:, None])).sum(axis=1)


def poisson_floor(obs: pd.DataFrame) -> float:
    obs = obs.sort_values(["hospital_code", "date"])
    lam = (obs.groupby("hospital_code")["observed"]
           .transform(lambda s: s.rolling(WINDOW, center=True, min_periods=1).mean()))
    return float(poisson_mad(lam.to_numpy()).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--with-lags", type=Path, default=CODE_DIR / "results_paper")
    p.add_argument("--without-lags", type=Path, default=CODE_DIR / "results_noenv_cost")
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_error_scale")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    rng = np.random.default_rng(SEED)
    for fold in FOLDS:
        wide = seed_mean_abs_err(args.with_lags, args.without_lags, fold)
        obs = (read_predictions(args.with_lags, fold, usecols=["hospital_code", "date", "observed"])
               .drop_duplicates(["hospital_code", "date"]))
        obs = obs.set_index(["hospital_code", "date"]).loc[wide.index].reset_index()
        y_sum = obs["observed"].sum()
        dates = pd.to_datetime(wide.index.get_level_values("date"))
        winter = dates.month.isin(WINTER)
        rows.append({"fold": fold, "stat": "floor", "condition": "", "model": "",
                     "value": poisson_floor(obs)})
        rows.append({"fold": fold, "stat": "meany", "condition": "", "model": "",
                     "value": obs["observed"].mean()})
        rows.append({"fold": fold, "stat": "meany_winter", "condition": "", "model": "",
                     "value": obs.loc[winter, "observed"].mean()})
        for cond, model in wide.columns:
            err = wide[(cond, model)].to_numpy()
            for stat, v in [("wape", err.sum() / y_sum), ("mae_winter", err[winter].mean()),
                            ("mae_rest", err[~winter].mean())]:
                rows.append({"fold": fold, "stat": stat, "condition": cond, "model": model,
                             "value": v})

        sub = wide[winter]
        uniq, inv = np.unique(dates[winter], return_inverse=True)
        assert (np.diff(uniq) == np.timedelta64(1, "D")).all(), "winter days are not consecutive"
        n_rows = np.bincount(inv)
        w = block_weights(len(uniq), rng)
        denom = w @ n_rows

        def mae(col):
            day_sum = np.bincount(inv, weights=sub[col].to_numpy())
            return day_sum.sum() / n_rows.sum(), (w @ day_sum) / denom

        for model in MODELS:
            none_pt, none_bt = mae(("none", model))
            for cond in ENV:
                pt, bt = mae((cond, model))
                rows.append({"fold": fold, "stat": "env_winter", "condition": cond,
                             "model": model, "value": pt - none_pt,
                             "lo": np.percentile(bt - none_bt, 2.5),
                             "hi": np.percentile(bt - none_bt, 97.5)})
        assert ("raw", NAIVE_REF) in wide.columns

    out = args.out / "error_scale.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
