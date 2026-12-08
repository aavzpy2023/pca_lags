"""Shrink saved models without refitting: fold the GLM into one linear map, truncate the forests.

Uses the models kept by pca_pipeline.py with --keep-models FOLD:SEED and the observed counts
of the same fold in predictions/. Two reductions, both exact or retraining-free:

* GLM folding. Every step between imputation (and log1p of the target lags) and the Poisson
  GLM is affine: standardization, PCA and one-hot encoding. Their composition with the GLM's
  linear predictor is a single coefficient per raw input plus a per-hospital offset, so a
  PCA-GLM needs no projection matrix on the device. The folded model is checked against the
  pipeline's predictions, in float64 and with float32 coefficients.
* Ensemble truncation. The first n trees of a random forest are themselves a random forest,
  and the first n rounds of XGBoost a valid (under-fitted) booster; MAE and serialized size
  are recorded for a grid of n.

Writes glm_fold.csv and truncation.csv in --out. With --export DIR it instead writes a
folder for edge_benchmark.py with truncated forests, folded GLMs (.npz, measured by
measure_folded.py without scikit-learn) and the full models they come from.
"""

import argparse
import copy
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

CODE_DIR = Path(__file__).resolve().parent
CONDITIONS = ["raw", "pca_0.80", "pca_0.90", "pca_0.95", "pca_0.99"]
RF_TREES = [1, 2, 5, 10, 20, 50, 100, 200, 500]
XGB_ROUNDS = [10, 20, 50, 100, 200, 300, 400, 500, 600, 800]


def nbytes(obj) -> int:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getbuffer().nbytes


def affine(steps: list, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Matrix A (d x k) and offset b (k) with tail(x) = x @ A + b, probed on 0 and the unit basis."""
    tail = Pipeline(steps) if steps else None
    if tail is None:
        return np.eye(d), np.zeros(d)
    b = tail.transform(np.zeros((1, d)))[0]
    return tail.transform(np.eye(d)) - b, b


def fold_glm(pipe: Pipeline) -> dict:
    """Collapse prep + PoissonRegressor into eta = c + sum_blocks w . g(impute(x)) + h[hospital]."""
    prep, glm = pipe.named_steps["prep"], pipe.named_steps["model"]
    beta, const = glm.coef_, float(glm.intercept_)
    blocks, offsets = [], None
    for name, trans, cols in prep.transformers_:
        if name == "remainder":
            continue
        coef = beta[prep.output_indices_[name]]
        if name == "hospital":
            offsets = dict(zip(trans.categories_[0], coef))
            continue
        steps = trans.steps
        imputer = steps[0][1]
        log = len(steps) > 1 and steps[1][0] == "log"
        A, b = affine(steps[2 if log else 1:], len(cols))
        const += float(b @ coef)
        blocks.append({"cols": list(cols), "median": imputer.statistics_, "log": log, "w": A @ coef})
    return {"const": const, "blocks": blocks, "hospital": offsets}


def predict_folded(folded: dict, X: pd.DataFrame, dtype=np.float64) -> np.ndarray:
    eta = np.full(len(X), folded["const"], dtype=dtype)
    for blk in folded["blocks"]:
        x = X[blk["cols"]].to_numpy(float)
        x = np.where(np.isnan(x), blk["median"], x)
        if blk["log"]:
            x = np.log1p(x)
        eta += x.astype(dtype) @ blk["w"].astype(dtype)
    eta += X["hospital_code"].map(folded["hospital"]).fillna(0.0).to_numpy(dtype)
    return np.exp(eta)


def folded_params(folded: dict) -> int:
    """Stored numbers: one weight and one imputation median per input, hospital offsets, constant."""
    return 1 + len(folded["hospital"]) + sum(2 * len(b["cols"]) for b in folded["blocks"])


def run_glm(models: Path, stem: str, X: pd.DataFrame, y: np.ndarray) -> list[dict]:
    rows = []
    for cond in CONDITIONS:
        path = models / f"{stem}_{cond}_glm.joblib"
        pipe = joblib.load(path)
        ref = pipe.predict(X)
        folded = fold_glm(pipe)
        p64, p32 = predict_folded(folded, X), predict_folded(folded, X, np.float32)
        n = folded_params(folded)
        rows.append({
            "condition": cond, "n_inputs": sum(len(b["cols"]) for b in folded["blocks"]) + 1,
            "n_params": n, "folded_bytes_f32": 4 * n, "pipeline_bytes": path.stat().st_size,
            "mae_pipeline": np.mean(np.abs(ref - y)), "mae_folded_f64": np.mean(np.abs(p64 - y)),
            "mae_folded_f32": np.mean(np.abs(p32 - y)),
            "max_abs_diff_f64": np.max(np.abs(p64 - ref)),
            "max_rel_diff_f64": np.max(np.abs(p64 - ref) / ref),
            "max_abs_diff_f32": np.max(np.abs(p32 - ref)),
        })
    return rows


def run_trees(models: Path, stem: str, X: pd.DataFrame, y: np.ndarray) -> list[dict]:
    rows = []
    for cond in CONDITIONS:
        for name in ("rf", "xgb"):
            pipe = joblib.load(models / f"{stem}_{cond}_{name}.joblib")
            prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
            Xp, prep_b = prep.transform(X), nbytes(prep)
            if name == "rf":
                total = len(est.estimators_)
                grid = sorted({n for n in RF_TREES if n < total} | {total})
            else:
                booster = est.get_booster()
                total = booster.num_boosted_rounds()
                grid = sorted({n for n in XGB_ROUNDS if n < total} | {total})
            for n in grid:
                if name == "rf":
                    sub = copy.copy(est)
                    sub.estimators_, sub.n_estimators = est.estimators_[:n], n
                    pred, est_b = sub.predict(Xp), nbytes(sub)
                    nodes = sum(t.tree_.node_count for t in sub.estimators_)
                else:
                    sliced = booster[:n]
                    pred = est.predict(Xp, iteration_range=(0, n))
                    est_b = len(sliced.save_raw("ubj"))
                    nodes = len(sliced.trees_to_dataframe())
                rows.append({"condition": cond, "model": name, "n_trees": n, "full_trees": total,
                             "nodes": nodes, "mae": np.mean(np.abs(pred - y)),
                             "estimator_bytes": est_b, "prep_bytes": prep_b})
            print(f"{cond}/{name}: {len(grid)} sizes")
    return rows


def save_folded(folded: dict, X: pd.DataFrame, ref: np.ndarray, path: Path) -> np.ndarray:
    """Flat arrays for measure_folded.py, which loads them with NumPy alone.

    Returns the input matrix in the column order of the arrays: the numeric inputs, then
    the hospital code as the last column.
    """
    cols = [c for b in folded["blocks"] for c in b["cols"]]
    codes = np.array(sorted(folded["hospital"]), dtype=float)
    np.savez(path, const=folded["const"],
             median=np.concatenate([b["median"] for b in folded["blocks"]]),
             weight=np.concatenate([b["w"] for b in folded["blocks"]]),
             log=np.concatenate([np.full(len(b["cols"]), b["log"]) for b in folded["blocks"]]),
             codes=codes, offsets=np.array([folded["hospital"][c] for c in sorted(folded["hospital"])]),
             cols=np.array(cols), ref=ref)
    return np.column_stack([X[cols].to_numpy(float), X["hospital_code"].to_numpy(float)])


def export_bundle(models: Path, stem: str, x_name: str, X: pd.DataFrame, out: Path,
                  rf_trees=(10, 50), refs=("raw_glm", "raw_rf", "pca_0.99_xgb"),
                  folded=("raw", "pca_0.80")):
    """Folder for edge_benchmark.py: truncated forests, folded GLMs and reference models."""
    import shutil

    mdir = out / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(models / x_name, mdir)
    for ref in refs:
        shutil.copy(models / f"{stem}_{ref}.joblib", mdir)
    rf = joblib.load(models / f"{stem}_raw_rf.joblib")
    for n in rf_trees:
        sub = copy.deepcopy(rf)
        est = sub.named_steps["model"]
        est.estimators_, est.n_estimators = est.estimators_[:n], n
        joblib.dump(sub, mdir / f"{stem}_raw_rf{n}.joblib")
    for cond in folded:
        pipe = joblib.load(models / f"{stem}_{cond}_glm.joblib")
        Xf = save_folded(fold_glm(pipe), X, pipe.predict(X), mdir / f"{stem}_{cond}_glmfold.npz")
    np.save(mdir / x_name.replace("X_test_", "X_fold_").replace(".joblib", ".npy"), Xf)
    for f in ("edge_benchmark.py", "measure_inference.py", "measure_folded.py",
              "requirements-edge.txt"):
        shutil.copy(CODE_DIR / f, out)
    print(f"bundle -> {out}: " + ", ".join(sorted(m.name for m in mdir.iterdir())))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=CODE_DIR / "results_paper")
    p.add_argument("--experiment", default="pca")
    p.add_argument("--fold", default="test2025")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_compress")
    p.add_argument("--export", type=Path, metavar="DIR",
                   help="only write a folder of reduced models for edge_benchmark.py")
    args = p.parse_args()
    models = args.results / "models"
    stem = f"{args.experiment}_{args.fold}_s{args.seed}"
    x_name = f"X_test_{args.experiment}_{args.fold}.joblib"
    X = joblib.load(models / x_name)
    if args.export:
        export_bundle(models, stem, x_name, X, args.export)
        return
    preds = pd.read_csv(args.results / "predictions" / f"{args.experiment}_{args.fold}.csv")
    # Every (seed, condition, model) block of the long table lists the test rows in X order.
    one = preds[(preds["seed"] == args.seed) & (preds["condition"] == "raw")
                & (preds["model"] == "glm")]
    y = one["observed"].to_numpy(float)
    assert len(y) == len(X), (len(y), len(X))

    args.out.mkdir(parents=True, exist_ok=True)
    glm = pd.DataFrame(run_glm(models, stem, X, y))
    glm.to_csv(args.out / "glm_fold.csv", index=False)
    print(glm.to_string(index=False))
    trees = pd.DataFrame(run_trees(models, stem, X, y))
    trees.to_csv(args.out / "truncation.csv", index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
