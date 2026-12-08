"""Compare a Poisson GLM, RF, XGBoost and their Ridge stack on raw lagged features versus PCA.

Task: regression of the daily respiratory emergency count per hospital. Accuracy, recall
and F1 are also computed on the high-demand class derived from the counts with the fixed
per-hospital threshold in design.py. Lags of the target itself enter as inputs outside PCA
(--no-target-lags drops them), and every fold also scores three naive forecasts that use
the same information (count at t-1, at t-7 and mean of the last 7 days). Hyperparameters
come from --params (written by tune.py on the development split, one set per condition);
without it every condition uses the defaults below. With --glm-inner-alpha the GLM
penalty is instead chosen inside each training set (see select_glm_alpha).

Experiments (folds in design.py):
  pca      expanding post-pandemic folds x {raw, PCA at each --pca-variance}
  history  test 2025 with three training histories x {raw, PCA at --history-pca}
  small    test 2025, training = N random days of 2024 drawn per seed x {raw, PCA ...}
"all" runs pca and history; run small separately with its own --out.
PCA is fitted on the environmental lags only, inside each fold's training data;
calendar, regime, lagged target, lagged COVID and hospital features pass through unchanged.

Outputs in --out:
  metrics.csv                one row per (experiment, fold, seed, condition, model)
  seed_summary.csv           mean/SD over seeds and PCA-minus-raw deltas paired by seed
  bootstrap_ci.csv           day-block bootstrap CIs per seed, with paired deltas vs raw
  predictions/<exp>_<fold>.csv  hospital-day observed vs predicted for every model
  pca_variance_<exp>_<fold>[_s<seed>].csv  variance curve with Horn's parallel-analysis
                             reference; --variance-only rewrites just these, no model fits
  run_info.json
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

import design
import features

CODE_DIR = Path(__file__).resolve().parent
PASSTHROUGH = (features.CALENDAR + features.SEASONAL + features.REGIME
               + [features.COVID_FEATURE])
NAIVE_REF = "naive_ma7"  # reference of the delta_vs_naive columns in bootstrap_ci.csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--panel", type=Path, default=CODE_DIR / "panel_hospital_daily.csv")
    p.add_argument("--experiment", choices=["pca", "history", "small", "all"], default="all")
    p.add_argument("--pca-variance", default="0.80,0.90,0.95,0.99",
                   help="explained-variance targets of the pca experiment")
    p.add_argument("--history-pca", type=float, default=0.95,
                   help="single PCA condition of the history experiment")
    p.add_argument("--no-target-lags", action="store_true",
                   help="leave lags of the target out of the inputs (environment-only model)")
    p.add_argument("--n-estimators", type=int, default=500)
    p.add_argument("--xgb-objective", default="count:poisson")
    p.add_argument("--stack-folds", type=int, default=5)
    p.add_argument("--purge-days", type=int, default=features.WEATHER_LAGS,
                   help="days dropped around each inner validation block (lag overlap)")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seeds", default="42,123,2025",
                   help="comma-separated seeds; every configuration is fitted once per seed")
    p.add_argument("--infer-threads", default="1,24",
                   help="thread counts at which inference time and RAM are measured; "
                        "empty string skips the measurement")
    p.add_argument("--glm-inner-alpha", action="store_true",
                   help="choose the GLM penalty per training set on the purged inner folds "
                        "instead of taking it from --params")
    p.add_argument("--timing-repeats", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", type=Path, default=CODE_DIR / "results")
    p.add_argument("--params", type=Path,
                   help="JSON from tune.py: {condition: {model: hyperparameters}}")
    p.add_argument("--keep-models", default="",
                   help="'all', or FOLD:SEED (e.g. test2025:42) to keep only that fit's "
                        "models and test matrix, e.g. for edge_benchmark.py")
    p.add_argument("--horn-iter", type=int, default=100,
                   help="column permutations of Horn's parallel analysis")
    p.add_argument("--variance-only", action="store_true",
                   help="write only the variance curves (with Horn) of the chosen experiment")
    args = p.parse_args()
    args.seeds = [int(x) for x in args.seeds.split(",")]
    args.infer_threads = [int(x) for x in args.infer_threads.split(",") if x]
    args.passthrough = PASSTHROUGH + ([] if args.no_target_lags else features.TARGET_FEATURES)
    args.tuned = json.loads(args.params.read_text()) if args.params else {}
    return args


def keeps(args, fold_name: str, seed: int | None = None) -> bool:
    if args.keep_models == "all":
        return True
    if not args.keep_models:
        return False
    fold, kept_seed = args.keep_models.split(":")
    return fold == fold_name and (seed is None or int(kept_seed) == seed)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(panel_path: Path) -> pd.DataFrame:
    panel = pd.read_csv(panel_path, dtype={"hospital_code": str, "commune_code": str},
                        parse_dates=["date"])
    data = features.tabular(panel)
    data["threshold"] = data["hospital_code"].map(design.thresholds(panel))
    # Unreported days keep their lags as inputs for later days but are never targets.
    return data[data["reported"] & data["threshold"].notna()].reset_index(drop=True)


def preprocessor(env: list[str], other: list[str], pca_variance: float | None,
                 seed: int) -> ColumnTransformer:
    """Impute and scale every block; PCA only on the environmental lags.

    Scaling matters for PCA (mixed units) and for the GLM's penalty; trees ignore it and the
    log1p of the target lags, both monotone, so the tree models see the same splits.
    """
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if pca_variance is not None:
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full",
                                 random_state=seed)))
    target = [c for c in other if c in features.TARGET_FEATURES]
    rest = [c for c in other if c not in target]
    blocks = [("env", Pipeline(steps), env)]
    if target:
        # Log-linear Poisson autoregression: the log link meets log counts of past days.
        blocks.append(("target", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler())]), target))
    blocks += [
        ("other", Pipeline([("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler())]), rest),
        ("hospital", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["hospital_code"]),
    ]
    return ColumnTransformer(blocks)


def purged_folds(dates: np.ndarray, k: int, purge_days: int):
    """Contiguous date blocks; training drops `purge_days` on each side of the block.

    Rows within the lag horizon of a validation day share most of their lagged inputs,
    so keeping them in training would leak. Validation blocks still partition the data,
    as StackingRegressor requires. With very few training days a full purge can empty an
    inner training set, so the purge shrinks until none is empty; it only affects the
    meta-model's weights, never the outer test. Returns (folds, purge actually used).
    """
    blocks = np.array_split(np.unique(dates), k)
    for days in range(purge_days, -1, -1):
        purge = np.timedelta64(days, "D")
        folds = []
        for block in blocks:
            lo, hi = block[0], block[-1]
            val = (dates >= lo) & (dates <= hi)
            train = (dates < lo - purge) | (dates > hi + purge)
            folds.append((np.flatnonzero(train), np.flatnonzero(val)))
        if all(len(tr) for tr, _ in folds):
            return folds, days
    raise ValueError(f"cannot build {k} inner folds from {len(blocks)} blocks")


DEFAULTS = {
    "rf": {"max_features": 1 / 3, "min_samples_leaf": 5},
    "xgb": {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8,
            "colsample_bytree": 0.8},
    "glm": {"alpha": 1.0},
}


def base_models(args: argparse.Namespace, seed: int, params: dict | None = None) -> dict:
    """Unfitted base models; `params` ({model: hyperparameters}) overrides DEFAULTS."""
    hp = {m: {**DEFAULTS[m], **(params or {}).get(m, {})} for m in DEFAULTS}
    xgb_hp = {"n_estimators": args.n_estimators, **hp["xgb"]}
    return {
        "glm": PoissonRegressor(**hp["glm"], solver="newton-cholesky", max_iter=1000),
        "rf": RandomForestRegressor(n_estimators=args.n_estimators, **hp["rf"],
                                    n_jobs=args.n_jobs, random_state=seed),
        "xgb": XGBRegressor(**xgb_hp, tree_method="hist", objective=args.xgb_objective,
                            n_jobs=args.n_jobs, random_state=seed),
    }


# Half-decade steps like tune.py's grid, extended upward: a few drawn days give fewer
# rows than columns and can need a stronger penalty than any full year did.
GLM_INNER_ALPHAS = np.logspace(-5, 3, 17)


def select_glm_alpha(X: pd.DataFrame, y: np.ndarray, folds, env: list[str], other: list[str],
                     var: float | None, seed: int, glm: PoissonRegressor) -> tuple[float, float]:
    """GLM penalty with the lowest mean MAE over the purged inner validation blocks.

    The penalty frozen on the development split (two full years of rows) does not transfer
    to a few drawn days: with fewer rows than columns, the log link then extrapolates to
    absurd counts on test days unlike the drawn ones. Preprocessing, PCA included, is
    refitted on each inner training part, so the choice sees no validation rows.
    Returns (alpha, its inner MAE).
    """
    scores = np.zeros(len(GLM_INNER_ALPHAS))
    for tr, va in folds:
        prep = preprocessor(env, other, var, seed).fit(X.iloc[tr])
        X_tr, X_va = prep.transform(X.iloc[tr]), prep.transform(X.iloc[va])
        for i, a in enumerate(GLM_INNER_ALPHAS):
            pred = clone(glm).set_params(alpha=float(a)).fit(X_tr, y[tr]).predict(X_va)
            with np.errstate(over="ignore", invalid="ignore"):
                err = float(np.mean(np.abs(pred - y[va])))
            scores[i] += err if np.isfinite(err) else np.inf
    best = int(np.argmin(scores))
    return float(GLM_INNER_ALPHAS[best]), float(scores[best] / len(folds))


def stack_model(folds, args: argparse.Namespace, seed: int,
                params: dict | None = None) -> StackingRegressor:
    return StackingRegressor(estimators=list(base_models(args, seed, params).items()),
                             final_estimator=Ridge(alpha=1.0), cv=folds, n_jobs=1)


def measure_inference(model_path: Path, x_path: Path, day_rows: int, threads: int,
                      args) -> dict:
    # A fresh process per model and thread count keeps RAM readings independent.
    out = subprocess.run(
        [sys.executable, str(CODE_DIR / "measure_inference.py"), str(model_path), str(x_path),
         "--repeats", str(args.timing_repeats), "--day-rows", str(day_rows),
         "--threads", str(threads)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def parallel_analysis(z: np.ndarray, n_iter: int, seed: int) -> np.ndarray:
    """95th percentile of each ordered eigenvalue when every column is permuted on its own.

    Permuting keeps each predictor's distribution but destroys the correlations, so this is
    the spectrum PCA would find by chance (Horn 1965, with Glorfeld's 95th percentile).
    """
    rng = np.random.default_rng(seed)
    eig = np.empty((n_iter, z.shape[1]))
    for i in range(n_iter):
        zp = rng.permuted(z, axis=0)
        eig[i] = np.linalg.eigvalsh(np.cov(zp, rowvar=False))[::-1]
    return np.percentile(eig, 95, axis=0)


def save_variance_curve(X: pd.DataFrame, path: Path, n_iter: int, seed: int) -> None:
    z = Pipeline([("impute", SimpleImputer(strategy="median")),
                  ("scale", StandardScaler())]).fit_transform(X)
    pca = PCA(svd_solver="full").fit(z)
    ratio = pca.explained_variance_ratio_
    # With fewer rows than columns PCA keeps only min(n, p) components, while the
    # permuted covariance always has p eigenvalues.
    horn = parallel_analysis(z, n_iter, seed)[:len(ratio)]
    # Components are retained while each one beats its chance eigenvalue; the first
    # failure ends the count.
    above = pca.explained_variance_ > horn
    k_horn = int(np.argmin(above)) if not above.all() else len(above)
    log(f"{path.name}: Horn retains {k_horn} of {len(ratio)} components")
    pd.DataFrame({"component": np.arange(1, len(ratio) + 1), "explained": ratio,
                  "cumulative": np.cumsum(ratio), "eigenvalue": pca.explained_variance_,
                  "horn_p95": horn, "horn_retained": np.arange(len(ratio)) < k_horn}
                 ).to_csv(path, index=False)


def all_metrics(y, pred, thr) -> dict:
    return {**design.regression_metrics(y, pred), **design.class_metrics(y, pred, thr)}


BOOT_METRICS = ["mae", "rmse", "accuracy", "recall", "f1"]


def bootstrap(y, thr, dates, preds: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """Day-block bootstrap: hospitals on the same day share weather, so days are resampled."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(dates, return_inverse=True)
    rows_by_day = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    draws = {key: np.empty((n_boot, len(BOOT_METRICS))) for key in preds}
    for b in range(n_boot):
        idx = np.concatenate([rows_by_day[d] for d in rng.integers(0, len(uniq), len(uniq))])
        for key, p in preds.items():
            m = all_metrics(y[idx], p[idx], thr[idx])
            draws[key][b] = [m[k] for k in BOOT_METRICS]

    rows = []
    naive = draws.get(("raw", NAIVE_REF))
    for (cond, model), d in draws.items():
        base = draws.get(("raw", model))
        for j, metric in enumerate(BOOT_METRICS):
            row = {"condition": cond, "model": model, "metric": metric,
                   "ci_low": np.nanpercentile(d[:, j], 2.5),
                   "ci_high": np.nanpercentile(d[:, j], 97.5)}
            if cond != "raw":
                delta = d[:, j] - base[:, j]
                row.update(delta_vs_raw=np.nanmean(delta),
                           delta_ci_low=np.nanpercentile(delta, 2.5),
                           delta_ci_high=np.nanpercentile(delta, 97.5))
            if naive is not None and model != NAIVE_REF:
                delta = d[:, j] - naive[:, j]
                row.update(delta_vs_naive=np.nanmean(delta),
                           naive_ci_low=np.nanpercentile(delta, 2.5),
                           naive_ci_high=np.nanpercentile(delta, 97.5))
            rows.append(row)
    return pd.DataFrame(rows)


def naive_forecasts(test: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Forecasts that use only the target history known at the close of day t-1.

    A missing value (previous day unreported) falls back to the 7-day mean, and that one to
    the hospital's training mean, so every test row gets a forecast.
    """
    t = design.TARGET
    hosp_mean = test["hospital_code"].map(train.groupby("hospital_code")[t].mean())
    ma7 = test[f"{t}_mean7_l1"].astype(float).fillna(hosp_mean)
    return {"naive_l1": test[f"{t}_l1"].astype(float).fillna(ma7).to_numpy(),
            "naive_l7": test[f"{t}_l7"].astype(float).fillna(ma7).to_numpy(),
            NAIVE_REF: ma7.to_numpy(float)}


def sample_days(train: pd.DataFrame, n_days: int, seed: int) -> pd.DataFrame:
    days = np.sort(train["date"].unique())
    if n_days > len(days):
        raise ValueError(f"asked for {n_days} training days, only {len(days)} available")
    drawn = np.random.default_rng(seed).choice(days, size=n_days, replace=False)
    return train[train["date"].isin(drawn)]


def write_variance(experiment: str, fold: design.Fold, train: pd.DataFrame, env: list[str],
                   seed: int, args) -> None:
    # A fixed training set gets one curve; a drawn one (small) gets one per seed.
    suffix = f"_s{seed}" if fold.n_days else ""
    save_variance_curve(train[env], args.out / f"pca_variance_{experiment}_{fold.name}{suffix}.csv",
                        args.horn_iter, seed)


def run_fold(experiment: str, fold: design.Fold, conditions, data: pd.DataFrame,
             env: list[str], args, models_dir: Path, cache: dict):
    full_train = data[design.in_periods(data["date"], fold.train)]
    test = data[design.in_periods(data["date"], (fold.test,))]
    cols = env + args.passthrough + ["hospital_code"]
    X_test, y_test = test[cols], test[design.TARGET].to_numpy(float)
    thr = test["threshold"].to_numpy(float)
    log(f"{experiment}/{fold.name}: train {len(full_train)} rows"
        f"{f' (drawing {fold.n_days} days per seed)' if fold.n_days else ''}, "
        f"test {len(test)} rows, high-demand share test {np.mean(y_test > thr):.3f}")

    x_path = models_dir / f"X_test_{experiment}_{fold.name}.joblib"
    joblib.dump(X_test, x_path)
    day_rows = int(X_test["hospital_code"].nunique())  # one forecast per hospital = one day

    # Naive forecasts need no fit; they are repeated per seed so the per-seed tables and the
    # paired bootstrap treat them like any other model.
    naive = naive_forecasts(test, full_train)
    rows, preds = [], {}
    for seed in args.seeds:
        for name, pred in naive.items():
            preds[(seed, "raw", name)] = pred
            rows.append({"experiment": experiment, "fold": fold.name, "seed": seed,
                         "condition": "raw", "model": name, "n_test": len(test),
                         **all_metrics(y_test, pred, thr)})
        # A drawn training set differs per seed, so everything built on it is per seed too.
        train = sample_days(full_train, fold.n_days, seed) if fold.n_days else full_train
        X_train, y_train = train[cols], train[design.TARGET].to_numpy(float)
        if fold.n_days or seed == args.seeds[0]:
            write_variance(experiment, fold, train, env, seed, args)
        folds, purge_used = purged_folds(train["date"].to_numpy(), args.stack_folds,
                                         args.purge_days)
        if purge_used < args.purge_days:
            log(f"{experiment}/{fold.name}/seed {seed}: inner purge reduced to {purge_used} days")
        for cond, var in conditions:
            # history/A_post repeats pca/test2025: reuse it instead of refitting.
            key = (fold.train, fold.test, fold.n_days, cond, seed)
            if key in cache:
                log(f"{experiment}/{fold.name}/seed {seed}/{cond}: reusing identical fit")
                cached_rows, cached_preds = cache[key]
                rows += [{**r, "experiment": experiment, "fold": fold.name} for r in cached_rows]
                preds.update(cached_preds)
                continue
            log(f"{experiment}/{fold.name}/seed {seed}/{cond}: fitting")
            first_row = len(rows)
            params = args.tuned.get(cond) or {}
            if args.glm_inner_alpha:
                # Not part of fit_s: it is selection, like tune.py, not training.
                alpha, inner_mae = select_glm_alpha(
                    X_train, y_train, folds, env, args.passthrough, var, seed,
                    base_models(args, seed)["glm"])
                params = {**params, "glm": {**params.get("glm", {}), "alpha": alpha}}
                log(f"{experiment}/{fold.name}/seed {seed}/{cond}: GLM alpha {alpha:.3g} "
                    f"(inner MAE {inner_mae:.3f})")
            glm_alpha = {**DEFAULTS["glm"], **params.get("glm", {})}["alpha"]
            pipe = Pipeline([("prep", preprocessor(env, args.passthrough, var, seed)),
                             ("stack", stack_model(folds, args, seed, params))])
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_s = time.perf_counter() - t0

            prep, stack = pipe.named_steps["prep"], pipe.named_steps["stack"]
            n_env = (prep.named_transformers_["env"].named_steps["pca"].n_components_
                     if var is not None else len(env))
            n_total = prep.transform(X_test.iloc[:1]).shape[1]
            models = {name: Pipeline([("prep", prep), ("model", est)])
                      for name, est in stack.named_estimators_.items()}
            models["stack_ridge"] = pipe
            for name, model in models.items():
                pred = model.predict(X_test)
                preds[(seed, cond, name)] = pred
                model_path = models_dir / f"{experiment}_{fold.name}_s{seed}_{cond}_{name}.joblib"
                joblib.dump(model, model_path)
                inf = {}
                for t in args.infer_threads:
                    m = measure_inference(model_path, x_path, day_rows, t, args)
                    inf.update({f"{k}_t{t}": v for k, v in m.items()})
                rows.append({"experiment": experiment, "fold": fold.name, "seed": seed,
                             "condition": cond, "model": name, "pca_variance": var,
                             "n_env_features": n_env, "n_features_total": n_total,
                             "n_train": len(train), "n_test": len(test),
                             "train_days": int(train["date"].nunique()),
                             "inner_purge_days": purge_used, "glm_alpha": glm_alpha,
                             **all_metrics(y_test, pred, thr), "fit_time_stack_s": fit_s,
                             "model_disk_mb": model_path.stat().st_size / 2**20, **inf})
                if not keeps(args, fold.name, seed):
                    model_path.unlink()
            cache[key] = (rows[first_row:],
                          {k: v for k, v in preds.items() if k[:2] == (seed, cond)})
    if not keeps(args, fold.name):
        x_path.unlink()

    save_predictions(test, preds, args.out / "predictions" / f"{experiment}_{fold.name}.csv")
    log(f"{experiment}/{fold.name}: bootstrap")
    boots = []
    for seed in args.seeds:
        b = bootstrap(y_test, thr, test["date"].to_numpy(),
                      {k[1:]: v for k, v in preds.items() if k[0] == seed},
                      args.bootstrap, seed)
        b.insert(0, "seed", seed)
        boots.append(b)
    boot = pd.concat(boots)
    boot.insert(0, "fold", fold.name)
    boot.insert(0, "experiment", experiment)
    return rows, boot


def save_predictions(test: pd.DataFrame, preds: dict, path: Path) -> None:
    """Long hospital-day table: filter by hospital_code to get one hospital's forecasts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    base = test[["hospital_code", "hospital_name", "date", design.TARGET, "threshold"]]
    base = base.rename(columns={design.TARGET: "observed"}).reset_index(drop=True)
    parts = [base.assign(seed=seed, condition=cond, model=model, predicted=pred)
             for (seed, cond, model), pred in preds.items()]
    out = pd.concat(parts, ignore_index=True)
    out["high_demand_observed"] = (out["observed"] > out["threshold"]).astype(int)
    out["high_demand_predicted"] = (out["predicted"] > out["threshold"]).astype(int)
    out.to_csv(path, index=False, float_format="%.4g")


# Direction of improvement, used to count in how many seeds PCA beats raw.
LOWER_IS_BETTER = ("mae", "rmse", "fit_time", "infer_", "ram_", "model_disk")


def summarize_seeds(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds, and the PCA-minus-raw difference paired by seed."""
    keys = ["experiment", "fold", "condition", "model"]
    value_cols = [c for c in metrics.columns
                  if c not in keys + ["seed", "pca_variance", "n_train", "n_test"]
                  and pd.api.types.is_numeric_dtype(metrics[c])]
    long = metrics.melt(id_vars=keys + ["seed"], value_vars=value_cols, var_name="metric")
    raw = long[long["condition"] == "raw"].drop(columns="condition")
    long = long.merge(raw, on=["experiment", "fold", "model", "seed", "metric"],
                      suffixes=("", "_raw"))
    long["delta"] = long["value"] - long["value_raw"]
    lower = long["metric"].str.startswith(LOWER_IS_BETTER)
    long["pca_better"] = np.where(lower, long["delta"] < 0, long["delta"] > 0)
    summary = long.groupby(keys + ["metric"], sort=False).agg(
        mean=("value", "mean"), sd=("value", "std"), n_seeds=("seed", "nunique"),
        delta_vs_raw_mean=("delta", "mean"), delta_vs_raw_sd=("delta", "std"),
        seeds_pca_better=("pca_better", "sum")).reset_index()
    is_raw = summary["condition"] == "raw"
    summary.loc[is_raw, ["delta_vs_raw_mean", "delta_vs_raw_sd", "seeds_pca_better"]] = np.nan
    return summary


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models_dir = args.out / "models"
    models_dir.mkdir(exist_ok=True)

    data = load(args.panel)
    env = features.env_lag_columns()
    log(f"{len(data)} usable hospital-days, {data['hospital_code'].nunique()} hospitals, "
        f"{len(env)} environmental lag features")

    plan = []
    if args.experiment in ("pca", "all"):
        conds = [("raw", None)] + [(f"pca_{v}", float(v)) for v in args.pca_variance.split(",")]
        plan += [("pca", f, conds) for f in design.PCA_FOLDS]
    if args.experiment in ("history", "all"):
        conds = [("raw", None), (f"pca_{args.history_pca}", args.history_pca)]
        plan += [("history", f, conds) for f in design.HISTORY_FOLDS]
    # Not part of "all": the report reads it from its own --out (results_small/).
    if args.experiment == "small":
        conds = [("raw", None)] + [(f"pca_{v}", float(v)) for v in args.pca_variance.split(",")]
        plan += [("small", f, conds) for f in design.SMALL_FOLDS]

    if args.variance_only:
        for experiment, fold, _ in plan:
            full_train = data[design.in_periods(data["date"], fold.train)]
            for seed in (args.seeds if fold.n_days else args.seeds[:1]):
                train = sample_days(full_train, fold.n_days, seed) if fold.n_days else full_train
                write_variance(experiment, fold, train, env, seed, args)
        log(f"variance curves -> {args.out}")
        return

    rows, boots, cache = [], [], {}
    for experiment, fold, conds in plan:
        r, b = run_fold(experiment, fold, conds, data, env, args, models_dir, cache)
        rows += r
        boots.append(b)
        # Written after every fold so a long run that stops still leaves its results.
        metrics = pd.DataFrame(rows)
        metrics.to_csv(args.out / "metrics.csv", index=False)
        summarize_seeds(metrics).to_csv(args.out / "seed_summary.csv", index=False)
        pd.concat(boots).to_csv(args.out / "bootstrap_ci.csv", index=False)

    info = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "threshold": {"year": design.THRESHOLD_YEAR, "quantile": design.THRESHOLD_QUANTILE},
        "folds": {e: [vars(f) for f in fs] for e, fs in
                  (("pca", design.PCA_FOLDS), ("history", design.HISTORY_FOLDS),
                   ("small", design.SMALL_FOLDS))},
        "n_hospitals": int(data["hospital_code"].nunique()), "n_env_features": len(env),
        "passthrough": args.passthrough, "tuned_params": args.tuned,
        "python": sys.version.split()[0], "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(), "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    log(f"done -> {args.out}")


if __name__ == "__main__":
    main()
