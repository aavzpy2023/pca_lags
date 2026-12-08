"""Build the hospital-day base panel (no lags) from the local minsal_db container.

Hospitals: every RM hospital (establishment type 37) that reports respiratory emergency
attentions (J00-J98, cause 2) with a positive count on at least 90% of days in the
selection window. The panel is a full daily grid per hospital, pandemic years included:
which years a model uses is a design decision (design.py), not a data one.

Usage: python extract_data.py [--start-year 2011] [--end-year 2025]
"""

import argparse
import subprocess
from io import StringIO
from pathlib import Path

import pandas as pd

from design import AIR, PANDEMIC, POSTPANDEMIC_START, TARGET, WEATHER

OUT_DIR = Path(__file__).resolve().parent
CONTAINER = "minsal_db-db-1"
SELECTION = ("2022-01-01", "2025-12-31")
MIN_REPORTED_SHARE = 0.9

# rm_daily_panel.weekday and attention weekday: 0 = Monday ... 6 = Sunday
DOW_COLS = [f"dow_{d}" for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")]
AGES = {"age_under1": "under1", "age_1_4": "a1_4", "age_5_14": "a5_14",
        "age_15_64": "a15_64", "age_65_plus": "a65"}

HOSPITALS_SQL = f"""
SELECT e.code AS hospital_code, e.name AS hospital_name, e.commune_code,
       e.latitude, e.longitude
FROM establishment e
WHERE e.code IN (
    SELECT a.establishment_code
    FROM emergency_attention a
    JOIN establishment x ON x.code = a.establishment_code
    WHERE x.region_code = '13' AND x.type_id = 37 AND a.cause_id = 2 AND a.total > 0
      AND a.attention_date BETWEEN '{SELECTION[0]}' AND '{SELECTION[1]}'
      AND a.source_year BETWEEN {SELECTION[0][:4]} AND {int(SELECTION[1][:4]) + 1}
    GROUP BY 1
    HAVING COUNT(DISTINCT a.attention_date) >=
           {MIN_REPORTED_SHARE} * ('{SELECTION[1]}'::date - '{SELECTION[0]}'::date + 1)
)
ORDER BY 1
"""


def daily_sql(codes: list[str], start: str, end: str) -> str:
    ages = ", ".join(f"SUM({c}) FILTER (WHERE cause_id = 2) AS {TARGET}_{s}"
                     for c, s in AGES.items())
    return f"""
SELECT establishment_code AS hospital_code, attention_date AS date,
       SUM(total) FILTER (WHERE cause_id = 1) AS attentions_all,
       SUM(total) FILTER (WHERE cause_id = 2) AS {TARGET}, {ages},
       SUM(total) FILTER (WHERE cause_id IN (30, 31)) AS covid
FROM emergency_attention
WHERE establishment_code IN ({", ".join(f"'{c}'" for c in codes)})
  AND cause_id IN (1, 2, 30, 31)
  AND attention_date BETWEEN '{start}' AND '{end}'
  AND source_year BETWEEN {start[:4]} AND {int(end[:4]) + 1}
GROUP BY 1, 2
"""


def env_sql(communes: list[str], start: str, end: str) -> str:
    return f"""
SELECT commune_code, date, is_holiday, {", ".join(WEATHER + AIR)}
FROM rm_daily_panel
WHERE commune_code IN ({", ".join(f"'{c}'" for c in communes)})
  AND date BETWEEN '{start}' AND '{end}'
"""


def query(sql: str) -> pd.DataFrame:
    out = subprocess.run(
        ["docker", "exec", "-i", CONTAINER, "psql", "-U", "user", "-d", "dbname",
         "-c", f"COPY ({sql.strip().rstrip(';')}) TO STDOUT WITH CSV HEADER"],
        capture_output=True, text=True, check=True,
    )
    return pd.read_csv(StringIO(out.stdout), dtype={"hospital_code": str, "commune_code": str})


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start-year", type=int, default=2011)
    p.add_argument("--end-year", type=int, default=2025)
    args = p.parse_args()
    start, end = f"{args.start_year}-01-01", f"{args.end_year}-12-31"

    hospitals = query(HOSPITALS_SQL)
    daily = query(daily_sql(hospitals["hospital_code"].tolist(), start, end))
    env = query(env_sql(hospitals["commune_code"].unique().tolist(), start, end))
    for df in (daily, env):
        df["date"] = pd.to_datetime(df["date"])

    grid = pd.MultiIndex.from_product(
        [hospitals["hospital_code"], pd.date_range(start, end)],
        names=["hospital_code", "date"]).to_frame(index=False)
    panel = (grid.merge(hospitals, on="hospital_code")
                 .merge(daily, on=["hospital_code", "date"], how="left")
                 .merge(env, on=["commune_code", "date"], how="left"))

    # A day is reported when the hospital sent its total; then a missing cause means zero.
    reported = panel["attentions_all"].notna()
    counts = [TARGET, *(f"{TARGET}_{s}" for s in AGES.values()), "covid"]
    panel[counts] = panel[counts].where(~reported, panel[counts].fillna(0))
    panel["reported"] = reported

    panel["year"] = panel["date"].dt.year
    panel["month"] = panel["date"].dt.month
    panel["day_of_month"] = panel["date"].dt.day
    for i, col in enumerate(DOW_COLS):
        panel[col] = (panel["date"].dt.weekday == i).astype(int)
    panel["is_holiday"] = panel["is_holiday"].map({"t": 1, "f": 0})
    panel["pandemic"] = panel["date"].between(*map(pd.Timestamp, PANDEMIC)).astype(int)
    panel["postpandemic"] = (panel["date"] >= pd.Timestamp(POSTPANDEMIC_START)).astype(int)

    out = OUT_DIR / "panel_hospital_daily.csv"
    panel.to_csv(out, index=False, float_format="%.4g")
    print(f"{out.name}: {len(panel)} rows, {panel['hospital_code'].nunique()} hospitals, "
          f"{start} to {end}")
    print("Reported hospital-days by year:",
          panel.groupby("year")["reported"].mean().round(3).to_dict())
    na = panel[WEATHER + AIR].isna().mean()
    print("Environmental missing share:", na[na > 0].round(4).to_dict() or "none")


if __name__ == "__main__":
    main()
