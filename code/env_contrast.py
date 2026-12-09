"""Paired day-bootstrap contrasts of the 350 environmental lags against no environmental lags.

Contrast = MAE(with lags) - MAE(without), per test year, seed and model, for the lags without
PCA and with tau = 0.80. Predictions come from results_paper (with lags) and results_noenv_cost
(run with --env none). The bootstrap draws the same day indices as pca_pipeline.bootstrap
(default_rng(seed).integers per replicate), so its intervals match that function's.

  python env_contrast.py   -> results_env_contrast/env_contrasts_by_seed.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
MODELS = ["glm", "rf", "xgb", "stack_ridge"]
SEEDS = [42, 123, 2025]
FOLDS = ["test2024", "test2025"]
N_BOOT = 1000
KEY = ["hospital_code", "date"]
# Labels kept from the original ablation script, which paper_assets.py reads.
CONTRASTS = {"raw": "all vs none | seas 1 | raw", "pca_0.80": "all vs none | seas 1 | pca80"}


def load(with_lags: Path, without_lags: Path, fold: str) -> tuple[pd.DataFrame, pd.Series]:
    lags = pd.read_csv(with_lags / f"predictions/pca_{fold}.csv")
    none = pd.read_csv(without_lags / f"predictions/pca_{fold}.csv")
    obs = lags[(lags.seed == SEEDS[0]) & (lags.model == "naive_ma7")].set_index(KEY)["observed"]
    lags = lags[lags.condition.isin(CONTRASTS) & lags.model.isin(MODELS)]
    # A --env none run names its only condition "raw"; an older --no-env run, "noenv".
    none = none[none.model.isin(MODELS)].assign(condition="none")
    return pd.concat([lags, none]), obs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--with-lags", type=Path, default=CODE_DIR / "results_paper")
    p.add_argument("--without-lags", type=Path, default=CODE_DIR / "results_noenv_cost")
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_env_contrast")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in FOLDS:
        preds, obs = load(args.with_lags, args.without_lags, fold)
        for seed in SEEDS:
            wide = (preds[preds.seed == seed]
                    .pivot_table(index=KEY, columns=["condition", "model"], values="predicted"))
            y = obs.loc[wide.index].to_numpy(float)
            dates = wide.index.get_level_values("date").to_numpy()
            uniq, inv = np.unique(dates, return_inverse=True)
            n_day = np.bincount(inv)
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, len(uniq), (N_BOOT, len(uniq)))
            w = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])  # day weights
            denom = w @ n_day

            def abs_err(col):
                return np.abs(wide[col].to_numpy() - y)

            for cond, label in CONTRASTS.items():
                for model in MODELS:
                    a, b = abs_err((cond, model)), abs_err(("none", model))
                    boot = w @ np.bincount(inv, weights=a - b) / denom
                    rows.append({"fold": fold, "seed": seed, "contrast": label, "model": model,
                                 "delta": a.mean() - b.mean(),
                                 "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    out = args.out / "env_contrasts_by_seed.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} contrasts -> {out}")


if __name__ == "__main__":
    main()
