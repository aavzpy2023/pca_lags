"""Share of commune-days by assignment method for the communes of the study hospitals.

The panel carries the environmental values but not how each was assigned to its commune; the
scraping database (table ambiente_comuna_diario, keyed by commune name) does, in <var>_met:
0 measured in the commune, 1 inverse-distance interpolation from stations within 20 km,
2 extrapolated from the three nearest stations, 3 filled from a modelled series. Commune codes
are matched to names by their series, which the panel copied from that table; one variable is
not enough because neighbouring communes can share a PM2.5 series.

  python assignment_shares.py --db /path/to/datos_diarios_chile.db
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PERIOD = ("2022-01-01", "2025-12-31")
VARIABLES = ["pm25", "pm10", "o3", "no2", "co", "temp_media", "temp_max", "temp_min",
             "humedad", "lluvia_mm"]
MATCH_TOL = 0.01  # panel values were written with 4 significant digits
MATCH_ON = {"pm25": "pm25", "temp_mean": "temp_media", "humidity": "humedad", "rain_mm": "lluvia_mm"}


def commune_names(panel: pd.DataFrame, env: pd.DataFrame) -> dict[str, str]:
    panel = panel.drop_duplicates(["commune_code", "date"])
    err = None
    for ours_col, their_col in MATCH_ON.items():
        ours = panel.pivot(index="date", columns="commune_code", values=ours_col)
        theirs = env.pivot(index="fecha", columns="comuna", values=their_col).reindex(ours.index)
        e = pd.DataFrame({code: theirs.sub(ours[code], axis=0).abs().mean()
                          for code in ours.columns})
        err = e if err is None else err + e
    names = {}
    for code in err.columns:
        e = err[code]
        if e.min() > MATCH_TOL or (e < MATCH_TOL).sum() != 1:
            raise ValueError(f"commune {code}: no unique match (best {e.min():.3g})")
        names[code] = e.idxmin()
    if len(set(names.values())) != len(names):
        raise ValueError("two commune codes matched the same name")
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--panel", type=Path, default=CODE_DIR / "panel_hospital_daily.csv")
    p.add_argument("--out", type=Path,
                   default=CODE_DIR / "results_assignment" / "assignment_shares.csv")
    args = p.parse_args()

    panel = pd.read_csv(args.panel, usecols=["commune_code", "date", *MATCH_ON],
                        dtype={"commune_code": str})
    panel = panel[panel["date"].between(*PERIOD)]
    with sqlite3.connect(f"file:{args.db}?mode=ro", uri=True) as con:
        env = pd.read_sql("SELECT * FROM ambiente_comuna_diario WHERE fecha BETWEEN ? AND ?",
                          con, params=PERIOD)
    names = commune_names(panel, env)
    env = env[env["comuna"].isin(names.values())]

    rows = []
    for v in VARIABLES:
        method, dist = env[f"{v}_met"], env[f"{v}_dist_km"]
        for m, share in method.value_counts(normalize=True).sort_index().items():
            rows.append({"variable": v, "method": int(m), "share_pct": 100 * share,
                         "mean_dist_km": dist[method == m].mean(),
                         "commune_days": int((method == m).sum())})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.4f")
    print(f"{args.out}: {len(names)} communes, {len(env)} commune-days")


if __name__ == "__main__":
    main()
