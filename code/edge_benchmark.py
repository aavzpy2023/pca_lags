"""Re-measure inference latency and RAM of saved models on a low-end machine.

Copy to the target machine: this file, measure_inference.py, requirements-edge.txt and a
folder with the *.joblib models plus the X_test_*.joblib written by pca_pipeline.py with
--keep-models FOLD:SEED. Then:
  python edge_benchmark.py <models_dir> --threads 1,2,4 --rounds 3
For reduced models, compress_models.py --export writes a ready folder (scripts included);
its folded GLMs (.npz) run through measure_folded.py, which needs only NumPy and psutil.

Every (model, threads) pair runs in a fresh process (measure_inference.py), as on the
server. Rounds visit the pairs in a new random order each time, so thermal throttling or
a background task spreads over all models instead of biasing the last ones; the load
average and CPU clock logged with every row let such rows be spotted afterwards.
Writes edge_raw.csv (one row per measurement) and edge_machine.json in --out.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

CODE_DIR = Path(__file__).resolve().parent
NAME = re.compile(r"(?P<experiment>[a-z]+)_(?P<fold>.+?)_s(?P<seed>\d+)_"
                  r"(?P<condition>raw|pca_[\d.]+)_(?P<model>.+)\.(?:joblib|npz)")


def machine_info() -> dict:
    freq = psutil.cpu_freq()
    return {
        "cpu": next((line.split(":", 1)[1].strip()
                     for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), platform.processor())
        if Path("/proc/cpuinfo").exists() else platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
        "cpu_max_mhz": freq.max if freq else None,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        **{lib: version(lib) for lib in
           ("numpy", "pandas", "scikit-learn", "xgboost", "joblib", "psutil")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models_dir", type=Path)
    p.add_argument("--threads", default="1,2,4")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10,
                   help="full-year predictions per measurement (one-day: 5x this)")
    p.add_argument("--day-rows", type=int, default=24)
    p.add_argument("--pause", type=float, default=5.0,
                   help="seconds idle between measurements, to let the CPU cool down")
    p.add_argument("--out", type=Path, default=CODE_DIR / "results_edge")
    args = p.parse_args()

    x_paths = sorted(args.models_dir.glob("X_test_*.joblib"))
    models = sorted(m for m in args.models_dir.glob("*.*") if NAME.fullmatch(m.name))
    if len(x_paths) != 1 or not models:
        raise SystemExit(f"need one X_test_*.joblib and model files in {args.models_dir}")
    x_path = x_paths[0]
    # Folded GLMs (.npz) are measured without scikit-learn, on the matrix saved next to them.
    x_fold = args.models_dir / x_path.name.replace("X_test_", "X_fold_").replace(".joblib", ".npy")
    if any(m.suffix == ".npz" for m in models) and not x_fold.exists():
        raise SystemExit(f"folded models need {x_fold.name} (compress_models.py --export)")
    threads = [int(t) for t in args.threads.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    info = machine_info()
    (args.out / "edge_machine.json").write_text(json.dumps(info, indent=2))
    print(f"{info['cpu']}, {info['ram_gb']} GB; {len(models)} models x {len(threads)} "
          f"thread counts x {args.rounds} rounds", flush=True)

    rows, rng = [], np.random.default_rng(0)
    pairs = [(m, t) for m in models for t in threads]
    for rnd in range(args.rounds):
        for i in rng.permutation(len(pairs)):
            model, t = pairs[i]
            time.sleep(args.pause)
            load_before = os.getloadavg()[0]
            script, x = (("measure_folded.py", x_fold) if model.suffix == ".npz"
                         else ("measure_inference.py", x_path))
            out = subprocess.run(
                [sys.executable, str(CODE_DIR / script), str(model),
                 str(x), "--repeats", str(args.repeats), "--day-rows",
                 str(args.day_rows), "--threads", str(t)],
                capture_output=True, text=True, check=True)
            freq = psutil.cpu_freq()
            rows.append({**NAME.fullmatch(model.name).groupdict(), "threads": t,
                         "round": rnd, "load1_before": load_before,
                         "cpu_mhz_after": freq.current if freq else None,
                         **json.loads(out.stdout.strip().splitlines()[-1])})
            print(f"[{time.strftime('%H:%M:%S')}] round {rnd} {model.name} t={t}: "
                  f"{rows[-1]['infer_day_median_ms']:.1f} ms/day", flush=True)
            # Written after every row so an interrupted night still leaves data.
            pd.DataFrame(rows).to_csv(args.out / "edge_raw.csv", index=False)
    print(f"done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
