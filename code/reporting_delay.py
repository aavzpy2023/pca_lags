"""How many study hospitals each daily DEIS dashboard snapshot still lacked, by age of the day.

The dashboard omits the column of a day a hospital has not reported. Age 1 is the day before the
dashboard update. Without --snapshots the script only summarises the stored table; the raw
snapshots are not distributed.

  python reporting_delay.py
  python reporting_delay.py --snapshots /path/to/snapshots
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
MAX_AGE = 7


def count_missing(snapshots: Path, hospitals: list[str], first: str, last: str) -> pd.DataFrame:
    rows = []
    for folder in sorted(p for p in snapshots.iterdir() if (p / "meta.json").exists()):
        if not first <= folder.name[:10] <= last:
            continue
        window_end = dt.date.fromisoformat(json.loads((folder / "meta.json").read_text())["window"][1])
        published = {}
        for h in hospitals:
            files = sorted(folder.glob(f"{h}_*.csv"))
            if not files:
                raise FileNotFoundError(f"{folder.name}: no file for hospital {h}")
            published[h] = {c for f in files
                            for c in pd.read_csv(f, sep=";", encoding="latin-1", nrows=0).columns[1:]}
        for age in range(1, MAX_AGE + 1):
            day = (window_end - dt.timedelta(days=age - 1)).isoformat()
            missing = sum(day not in published[h] for h in hospitals)
            rows.append({"snapshot": folder.name[:10], "age_days": age, "date": day,
                         "hospitals": len(hospitals), "missing": missing})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--snapshots", type=Path, help="folder with one subfolder per dashboard update")
    p.add_argument("--first", default="2026-12-09")
    p.add_argument("--last", default="2026-12-17")
    p.add_argument("--panel", type=Path, default=CODE_DIR / "panel_hospital_daily.csv")
    p.add_argument("--table", type=Path,
                   default=CODE_DIR / "results_reporting_delay" / "missing_by_age.csv")
    args = p.parse_args()

    if args.snapshots:
        codes = pd.read_csv(args.panel, usecols=["hospital_code"], dtype=str)["hospital_code"]
        table = count_missing(args.snapshots, sorted(codes.unique()), args.first, args.last)
        args.table.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.table, index=False)
    table = pd.read_csv(args.table)
    print(f"{table['snapshot'].nunique()} snapshots, {table['hospitals'].iloc[0]} hospitals")
    print(table.groupby("age_days")["missing"].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
