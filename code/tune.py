"""Choose hyperparameters per model and PCA condition on the development split, then freeze them.

Training 2022, validation 2023 (design.TUNE_FOLD): both precede every test year of
pca_pipeline.py, so the frozen choice carries no information from the years it is
evaluated on. Each condition gets its own search because the best tree settings depend on
how many columns the model receives (350 lags or 26 components).

The same random configurations are tried in every condition (paired search). XGBoost's
number of trees is set by early stopping on the validation year. The criterion is MAE.

  python tune.py --out results_tune      -> tune_trials.csv, tuned_params.json
  python pca_pipeline.py --params results_tune/tuned_params.json ...
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from xgboost import XGBRegressor

import design
import features
import pca_pipeline as pp

CODE_DIR = Path(__file__).resolve().parent

RF_SPACE = {"max_features": [0.1, 0.2, 1 / 3, 0.5, 0.7, 1.0],
            "min_samples_leaf": [1, 2, 5, 10, 20, 40],
            "max_depth": [None, 12, 20]}
XGB_SPACE = {"max_depth": [3, 4, 5, 6, 8],
             "learning_rate": [0.02, 0.05, 0.1],
             "min_child_weight": [1, 3, 10, 30],
             "subsample": [0.6, 0.8, 1.0],
             "colsample_bytree": [0.5, 0.8, 1.0],
             "reg_lambda": [0.5, 1.0, 5.0, 20.0]}
GLM_ALPHAS = np.logspace(-5, 1, 13)


def sample(space: dict, n: int, rng: np.random.Generator) -> list[dict]:
    out = []
    for _ in range(n):
        cfg = {}
        for k, values in space.items():
            v = values[rng.integers(len(values))]
            cfg[k] = v.item() if isinstance(v, np.generic) else v
        out.append(cfg)
    return out


def mae(y, pred) -> float:
    return float(np.mean(np.abs(pred - y)))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--panel", type=Path, default=CODE_DIR / "panel_hospital_daily.csv")
    p.add_argument("--pca-variance", default="0.80,0.90,0.95,0.99")
    p.add_argument("--n-configs", type=int, default=25,
                   help="random configurations per tree model (shared by all conditions)")
    p.add_argument("--n-estimators", type=int, default=500, help="RF trees (fixed)")
    p.add_argument("--xgb-max-trees", type=int, default=3000)
    p.add_argument("--early-stopping", type=int, default=100)
    p.add_argument("--xgb-objective", default="count:poisson")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--env", choices=["all", "none"], default="all",
                   help="give the models the 350 environmental lags, or none of them")
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_tune")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = pp.load(args.panel)
    env = features.env_lag_columns() if args.env == "all" else []
    other = pp.PASSTHROUGH + features.TARGET_FEATURES
    cols = env + other + ["hospital_code"]
    fold = design.TUNE_FOLD
    train = data[design.in_periods(data["date"], fold.train)]
    val = data[design.in_periods(data["date"], (fold.test,))]
    y_tr, y_va = (d[design.TARGET].to_numpy(float) for d in (train, val))
    pp.log(f"tuning: train {len(train)} rows, validation {len(val)} rows")

    rng = np.random.default_rng(args.seed)
    rf_cfgs, xgb_cfgs = sample(RF_SPACE, args.n_configs, rng), sample(XGB_SPACE, args.n_configs, rng)
    conditions = [("raw", None)] + ([(f"pca_{v}", float(v))
                                     for v in args.pca_variance.split(",")] if env else [])
    base = pp.base_models(argparse.Namespace(n_estimators=args.n_estimators, n_jobs=args.n_jobs,
                                             xgb_objective=args.xgb_objective), args.seed)

    trials, best = [], {}
    for cond, var in conditions:
        prep = pp.preprocessor(env, other, var, args.seed)
        X_tr = prep.fit_transform(train[cols])
        X_va = prep.transform(val[cols])
        pp.log(f"{cond}: {X_tr.shape[1]} columns")

        def record(model: str, cfg: dict, score: float, secs: float):
            trials.append({"condition": cond, "model": model, "params": json.dumps(cfg),
                           "val_mae": score, "fit_s": secs, "n_columns": X_tr.shape[1]})

        for alpha in GLM_ALPHAS:
            t0 = time.perf_counter()
            glm = clone(base["glm"]).set_params(alpha=float(alpha)).fit(X_tr, y_tr)
            record("glm", {"alpha": float(alpha)}, mae(y_va, glm.predict(X_va)),
                   time.perf_counter() - t0)

        for i, cfg in enumerate(rf_cfgs):
            t0 = time.perf_counter()
            rf = clone(base["rf"]).set_params(**cfg).fit(X_tr, y_tr)
            record("rf", cfg, mae(y_va, rf.predict(X_va)), time.perf_counter() - t0)

        for i, cfg in enumerate(xgb_cfgs):
            t0 = time.perf_counter()
            xgb = XGBRegressor(**cfg, n_estimators=args.xgb_max_trees,
                               early_stopping_rounds=args.early_stopping,
                               tree_method="hist", objective=args.xgb_objective,
                               eval_metric="mae", n_jobs=args.n_jobs, random_state=args.seed)
            xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            # Refit trees = best iteration + 1; frozen as n_estimators in the evaluation.
            record("xgb", {**cfg, "n_estimators": int(xgb.best_iteration) + 1},
                   mae(y_va, xgb.predict(X_va, iteration_range=(0, xgb.best_iteration + 1))),
                   time.perf_counter() - t0)

        t = pd.DataFrame([r for r in trials if r["condition"] == cond])
        best[cond] = {m: json.loads(g.loc[g["val_mae"].idxmin(), "params"])
                      for m, g in t.groupby("model")}
        pp.log(f"{cond}: best val MAE " + ", ".join(
            f"{m} {g['val_mae'].min():.3f}" for m, g in t.groupby("model")))
        # Written per condition so an interrupted search keeps what it finished.
        pd.DataFrame(trials).to_csv(args.out / "tune_trials.csv", index=False)
        (args.out / "tuned_params.json").write_text(json.dumps(best, indent=2))
    pp.log(f"done -> {args.out}")


if __name__ == "__main__":
    main()
