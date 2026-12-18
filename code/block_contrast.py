"""Single inference per contrast: seed-averaged loss and a 7-day moving-block bootstrap.

Replaces the "interval excludes zero in all three seeds" rule. For each test year the absolute
error of every (condition, model) is averaged over the three seeds row by row, so each contrast
gets one interval. Days are resampled in circular blocks of 7 consecutive days (Politis and
Romano 1992), which keeps the hospitals of a day together and the serial correlation within a
week. Predictions come from results_paper (with lags) and results_noenv_cost (run with
--env none, condition renamed "none"); nothing is refitted. Without --without-lags only the
PCA and naive contrasts are computed (used for the earlier default-hyperparameter run).

Contrasts, all as MAE(a) - MAE(b) in visits per hospital-day:
  pca_vs_raw  a = PCA condition, b = 350 lags
  vs_naive    a = model or naive forecast, b = 7-day mean
  env         a = lags (raw or pca_0.80), b = none
  retention   theta = [MAE(none) - MAE(lags)] - (1 - F) * [MAE(ma7) - MAE(lags)]
              (Pigeot et al. 2003). Upper bound < 0: dropping the lags keeps at least F of the
              gain of the model with lags over the 7-day mean. F was fixed before these
              intervals were computed; margin = (1 - F) * [MAE(ma7) - MAE(lags)].

  python block_contrast.py --with-lags results_paper --without-lags results_noenv_cost
  python block_contrast.py --with-lags results_ar --without-lags "" --name block_contrasts_ar
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
MODELS = ["glm", "rf", "xgb", "stack_ridge"]
NAIVES = ["naive_l1", "naive_l7"]
NAIVE_REF = "naive_ma7"
PCA = ["pca_0.80", "pca_0.90", "pca_0.95", "pca_0.99"]
ENV = ["raw", "pca_0.80"]
FOLDS = ["test2024", "test2025"]
KEY = ["hospital_code", "date"]
F = 0.8
BLOCK = 7
N_BOOT = 2000
SEED = 42


def read_predictions(results: Path, fold: str, **kwargs) -> pd.DataFrame:
    """Predictions of a run: the CSV pca_pipeline.py writes, else the compressed copy of the repository."""
    path = results / "predictions" / f"pca_{fold}.csv"
    return pd.read_csv(path if path.exists() else path.with_suffix(".csv.gz"), **kwargs)


def seed_mean_abs_err(with_lags: Path, without_lags: Path | None, fold: str) -> pd.DataFrame:
    """Absolute error per row (hospital-day) and (condition, model), averaged over seeds."""
    p = read_predictions(with_lags, fold)
    if without_lags:
        none = read_predictions(without_lags, fold)
        p = pd.concat([p, none[none.model.isin(MODELS)].assign(condition="none")])
    p["err"] = (p["predicted"] - p["observed"]).abs()
    n_seed = p.groupby(["condition", "model"])["seed"].nunique()
    assert n_seed.loc[n_seed.index.get_level_values("model").isin(MODELS)].eq(3).all(), n_seed
    wide = p.pivot_table(index=KEY, columns=["condition", "model"], values="err", aggfunc="mean")
    assert not wide.isna().any().any(), "conditions do not cover the same hospital-days"
    return wide


def block_weights(n_day: int, rng: np.random.Generator) -> np.ndarray:
    """(N_BOOT, n_day) counts of each day in circular 7-day block resamples of length n_day."""
    n_block = -(-n_day // BLOCK)
    starts = rng.integers(0, n_day, (N_BOOT, n_block))
    days = ((starts[:, :, None] + np.arange(BLOCK)) % n_day).reshape(N_BOOT, -1)[:, :n_day]
    return np.stack([np.bincount(d, minlength=n_day) for d in days])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--with-lags", type=Path, default=CODE_DIR / "results_paper")
    p.add_argument("--without-lags", type=Path, default=CODE_DIR / "results_noenv_cost")
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_block_contrast")
    p.add_argument("--name", default="block_contrasts")
    args = p.parse_args()
    if str(args.without_lags) in ("", "."):
        args.without_lags = None
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    rng = np.random.default_rng(SEED)
    for fold in FOLDS:
        wide = seed_mean_abs_err(args.with_lags, args.without_lags, fold)
        dates = pd.to_datetime(wide.index.get_level_values("date"))
        uniq, inv = np.unique(dates, return_inverse=True)
        assert (np.diff(uniq) == np.timedelta64(1, "D")).all(), "blocks need consecutive days"
        n_rows = np.bincount(inv)
        w = block_weights(len(uniq), rng)
        denom = w @ n_rows
        models = [m for m in MODELS if ("raw", m) in wide.columns]

        def mae(col) -> tuple[float, np.ndarray]:
            day_sum = np.bincount(inv, weights=wide[col].to_numpy())
            return day_sum.sum() / n_rows.sum(), (w @ day_sum) / denom

        def emit(kind, cond, model, point, boot, **extra):
            rows.append({"fold": fold, "contrast": kind, "condition": cond, "model": model,
                         "delta": point, "lo": np.percentile(boot, 2.5),
                         "hi": np.percentile(boot, 97.5), **extra})

        naive_pt, naive_bt = mae(("raw", NAIVE_REF))
        for model in models:
            raw_pt, raw_bt = mae(("raw", model))
            for cond in PCA:
                pt, bt = mae((cond, model))
                emit("pca_vs_raw", cond, model, pt - raw_pt, bt - raw_bt)
            for cond in ["raw", *PCA] + (["none"] if args.without_lags else []):
                pt, bt = mae((cond, model))
                emit("vs_naive", cond, model, pt - naive_pt, bt - naive_bt)
            if not args.without_lags:
                continue
            none_pt, none_bt = mae(("none", model))
            for cond in ENV:
                pt, bt = mae((cond, model))
                emit("env", cond, model, pt - none_pt, bt - none_bt)
                margin = (1 - F) * (naive_pt - pt)
                theta = (none_bt - bt) - (1 - F) * (naive_bt - bt)
                emit("retention", cond, model, (none_pt - pt) - margin, theta, margin=margin,
                     ref_gain_lo=np.percentile(naive_bt - bt, 2.5))
        for model in NAIVES:
            pt, bt = mae(("raw", model))
            emit("vs_naive", "raw", model, pt - naive_pt, bt - naive_bt)

    out = args.out / f"{args.name}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} contrasts -> {out}")


if __name__ == "__main__":
    main()
