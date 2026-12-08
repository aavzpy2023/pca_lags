"""Time inference and sample RAM for one folded GLM (.npz); prints one JSON line.

The folded GLM (compress_models.py) is one linear map, so this script imports only NumPy
and psutil: the RAM it reports is what the model needs without pandas, scikit-learn or
XGBoost. PeakRSS and timed mirror measure_inference.py, which is not imported because it
loads scikit-learn. Output keys match measure_inference.py, plus the largest difference from
the pipeline's forecasts saved in the .npz.
"""

import argparse
import json
import os
import threading
import time


class PeakRSS:
    def __init__(self, proc, interval: float = 0.001):
        self.proc = proc
        self.interval = interval
        self.peak = proc.memory_info().rss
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


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("x_fold", help="X_fold_*.npy written by compress_models.py --export")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--day-rows", type=int, default=24)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    # BLAS reads these when NumPy is first imported, so they are set before the import.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    import numpy as np
    import psutil

    def timed(fn, repeats: int):
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return np.array(times)

    proc = psutil.Process()
    X = np.load(args.x_fold)
    rss_data = proc.memory_info().rss
    m = dict(np.load(args.model))
    rss_model = proc.memory_info().rss
    n = len(m["weight"])

    def predict(x):
        z = np.where(np.isnan(x[:, :n]), m["median"], x[:, :n])
        z[:, m["log"]] = np.log1p(z[:, m["log"]])
        idx = np.clip(np.searchsorted(m["codes"], x[:, n]), 0, len(m["codes"]) - 1)
        off = np.where(m["codes"][idx] == x[:, n], m["offsets"][idx], 0.0)
        return np.exp(m["const"] + z @ m["weight"] + off)

    diff = float(np.max(np.abs(predict(X) - m["ref"])))  # also the warm-up
    rss_base = proc.memory_info().rss
    with PeakRSS(proc) as mem:
        batch = timed(lambda: predict(X), args.repeats)
    day = timed(lambda: predict(X[: args.day_rows]), args.repeats * 5)

    mb = 2**20
    print(json.dumps({
        "infer_batch_median_s": float(np.median(batch)),
        "infer_batch_iqr_s": float(np.subtract(*np.percentile(batch, [75, 25]))),
        "infer_per_row_us": float(np.median(batch) / len(X) * 1e6),
        "infer_day_median_ms": float(np.median(day) * 1e3),
        "ram_model_loaded_mb": (rss_model - rss_data) / mb,
        "ram_infer_peak_mb": (mem.peak - rss_base) / mb,
        "ram_process_peak_mb": mem.peak / mb,
        "max_abs_diff_vs_pipeline": diff,
    }))


if __name__ == "__main__":
    main()
