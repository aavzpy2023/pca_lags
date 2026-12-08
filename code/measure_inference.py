"""Time inference and sample RAM for one saved model; prints one JSON line.

Run by pca_pipeline.py in a fresh process per model, so RSS readings only contain
this model and the test matrix. RSS is sampled every millisecond by a background
thread, which also catches native allocations (XGBoost, numpy) that tracemalloc misses.
"""

import argparse
import json
import threading
import time

import joblib
import numpy as np
import psutil
from sklearn.ensemble import StackingRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits


class PeakRSS:
    def __init__(self, interval: float = 0.001):
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def set_threads(obj, threads: int) -> None:
    """Pin every fitted estimator (RF via joblib, XGBoost via OpenMP) to `threads`."""
    if isinstance(obj, Pipeline):
        for _, step in obj.steps:
            set_threads(step, threads)
    elif isinstance(obj, StackingRegressor):
        for est in obj.estimators_:
            set_threads(est, threads)
    elif hasattr(obj, "get_params") and "n_jobs" in obj.get_params(deep=False):
        obj.set_params(n_jobs=threads)


def timed(fn, repeats: int) -> np.ndarray:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return np.array(times)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("x_test")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--day-rows", type=int, default=24)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    # BLAS (PCA, Ridge) and OpenMP pools follow the same limit as the estimators.
    with threadpool_limits(limits=args.threads):
        run(args)


def run(args):
    proc = psutil.Process()
    X = joblib.load(args.x_test)
    rss_data = proc.memory_info().rss
    model = joblib.load(args.model)
    set_threads(model, args.threads)
    rss_model = proc.memory_info().rss

    model.predict(X.iloc[: args.day_rows])  # warm-up: lazy imports, thread pools
    rss_base = proc.memory_info().rss
    with PeakRSS() as mem:
        batch = timed(lambda: model.predict(X), args.repeats)
    day = timed(lambda: model.predict(X.iloc[: args.day_rows]), args.repeats * 5)

    mb = 2**20
    print(json.dumps({
        "infer_batch_median_s": float(np.median(batch)),
        "infer_batch_iqr_s": float(np.subtract(*np.percentile(batch, [75, 25]))),
        "infer_per_row_us": float(np.median(batch) / len(X) * 1e6),
        "infer_day_median_ms": float(np.median(day) * 1e3),
        "ram_model_loaded_mb": (rss_model - rss_data) / mb,
        "ram_infer_peak_mb": (mem.peak - rss_base) / mb,
        "ram_process_peak_mb": mem.peak / mb,
    }))


if __name__ == "__main__":
    main()
