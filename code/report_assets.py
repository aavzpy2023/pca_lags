"""Build the report's figures and LaTeX tables from the pipeline outputs in results/.

Every number in the tables is read from metrics.csv, bootstrap_ci.csv,
pca_variance_*.csv or alert_levels*.csv, so the report can be regenerated after a new run:
  python report_assets.py [--results results] [--small-results results_small]
                          [--fig ../figuras] [--tab ../secciones/tablas]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
MODELS = {"rf": "RF", "xgb": "XGBoost", "stack_ridge": "Stacking"}
# Validated categorical palette (dataviz skill); markers give a second, non-color encoding.
COLORS = {"rf": "#257de0", "xgb": "#f47230", "stack_ridge": "#00b894"}
MARKERS = {"rf": "o", "xgb": "s", "stack_ridge": "D"}
CONDITIONS = ["raw", "pca_0.80", "pca_0.90", "pca_0.95", "pca_0.99"]
COND_LABEL = {"raw": "Sin PCA", "pca_0.80": "PCA 80\\,\\%", "pca_0.90": "PCA 90\\,\\%",
              "pca_0.95": "PCA 95\\,\\%", "pca_0.99": "PCA 99\\,\\%"}
COND_TICK = {"raw": "Sin\nPCA", "pca_0.80": "80 %", "pca_0.90": "90 %", "pca_0.95": "95 %",
             "pca_0.99": "99 %"}
FOLD_LABEL = {"test2023": "Prueba 2023", "test2024": "Prueba 2024", "test2025": "Prueba 2025",
              "A_post": "A: 2022--2024", "B_pre_post": "B: 2017--2019 + 2022--2024",
              "C_with_pandemic": "C: 2017--2024"}
TEXT, GRID = "#191919", "#d9d9d9"
# Closing rule lives in the generated file: \bottomrule right after \input breaks the alignment.
BOTTOM = r"\bottomrule"


def dec(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", "{,}")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\\,")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(colors=TEXT, labelsize=8)


def sig_flags(boot: pd.DataFrame) -> pd.DataFrame:
    """Per (experiment, fold, condition, model, metric): sign of the paired delta when
    its 95% bootstrap CI excludes zero in every seed, else 0."""
    b = boot[boot["condition"] != "raw"].copy()
    b["pos"], b["neg"] = b["delta_ci_low"] > 0, b["delta_ci_high"] < 0
    g = b.groupby(["experiment", "fold", "condition", "model", "metric"])
    n = g["seed"].nunique()
    flag = np.where(g["pos"].sum() == n, 1, np.where(g["neg"].sum() == n, -1, 0))
    return pd.Series(flag, index=n.index, name="flag")


def fig_variance(results: Path, out: Path):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for fold, color, marker in zip(("test2023", "test2024", "test2025"),
                                   ("#257de0", "#f47230", "#00b894"), ("o", "s", "D")):
        v = pd.read_csv(results / f"pca_variance_pca_{fold}.csv")
        ax.plot(v["component"], v["cumulative"], color=color, linewidth=2,
                marker=marker, markevery=[0, 9, 49, 99, 199], markersize=5,
                label=f"{FOLD_LABEL[fold]} (entrenamiento 2022--{int(fold[-4:]) - 1})"
                .replace("--", "–").replace("2022–2022", "2022"))
        if "horn_retained" in v:
            k = int(v["horn_retained"].sum())
            ax.plot(k, v["cumulative"].iloc[k - 1], marker="*", markersize=11, color=color,
                    markeredgecolor=TEXT, markeredgewidth=0.6, linestyle="none", zorder=5)
    ax.plot([], [], marker="*", markersize=9, color="white", markeredgecolor=TEXT,
            linestyle="none", label="Análisis paralelo de Horn")
    for t in (0.80, 0.90, 0.95, 0.99):
        ax.axhline(t, color="#888888", linewidth=0.7, linestyle=":")
        ax.text(370, t, f"{int(t * 100)} %", va="center", ha="left", fontsize=7, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(1, 350)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 350], ["1", "2", "5", "10", "20", "50", "100",
                                                         "200", "350"])
    ax.set_ylim(0.45, 1.005)
    ax.set_xlabel("Número de componentes principales", fontsize=8, color=TEXT)
    ax.set_ylabel("Varianza explicada acumulada", fontsize=8, color=TEXT)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "varianza_acumulada.pdf")
    plt.close(fig)


def fig_f1(metrics: pd.DataFrame, out: Path):
    m = metrics[metrics["experiment"] == "pca"]
    agg = m.groupby(["fold", "condition", "model"])["f1"].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    x = np.arange(len(CONDITIONS))
    for ax, fold in zip(axes, ("test2023", "test2024", "test2025")):
        for k, model in enumerate(MODELS):
            a = agg.loc[fold].xs(model, level="model").reindex(CONDITIONS)
            ax.errorbar(x + (k - 1) * 0.12, a["mean"], yerr=a["std"], color=COLORS[model],
                        marker=MARKERS[model], markersize=5, linewidth=2, capsize=2,
                        label=MODELS[model])
        ax.set_xticks(x, [COND_TICK[c] for c in CONDITIONS])
        ax.set_title(FOLD_LABEL[fold], fontsize=8, color=TEXT)
        style(ax)
    axes[0].set_ylabel("F1 (clase alta demanda)", fontsize=8, color=TEXT)
    axes[1].set_xlabel("Varianza retenida por PCA", fontsize=8, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "f1_por_condicion.pdf")
    plt.close(fig)


def tab_folds(metrics: pd.DataFrame, results: Path, panel_share: pd.DataFrame, out: Path):
    lines = []
    for fold in ("test2023", "test2024", "test2025"):
        r = metrics[(metrics["experiment"] == "pca") & (metrics["fold"] == fold)]
        k = r.groupby("condition")["n_env_features"].first()
        train = f"2022--{int(fold[-4:]) - 1}" if fold != "test2023" else "2022"
        s = panel_share.loc[fold]
        v = pd.read_csv(results / f"pca_variance_pca_{fold}.csv")
        k_horn = str(int(v["horn_retained"].sum())) if "horn_retained" in v else "--"
        lines.append(f"{FOLD_LABEL[fold]} & {train} & {thousands(int(r['n_train'].iloc[0]))} & "
                     f"{thousands(int(r['n_test'].iloc[0]))} & {dec(100 * s['train'], 1)} & "
                     f"{dec(100 * s['test'], 1)} & "
                     + " & ".join(str(int(k[c])) for c in CONDITIONS[1:])
                     + f" & {k_horn}" + r" \\")
    (out / "tab_folds.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def tab_performance(metrics: pd.DataFrame, flags: pd.Series, out: Path):
    m = metrics[metrics["experiment"] == "pca"]
    agg = m.groupby(["fold", "condition", "model"])[["accuracy", "recall", "f1"]].mean()
    lines = []
    for fold in ("test2023", "test2024", "test2025"):
        best = {mod: agg.loc[fold].xs(mod, level="model")["f1"].idxmax() for mod in MODELS}
        for i, cond in enumerate(CONDITIONS):
            cells = []
            for mod in MODELS:
                a = agg.loc[(fold, cond, mod)]
                for metric in ("accuracy", "recall", "f1"):
                    v = dec(a[metric])
                    if metric == "f1" and cond == best[mod]:
                        v = rf"\textbf{{{v}}}"
                    if cond != "raw":
                        f = flags.get(("pca", fold, cond, mod, metric), 0)
                        v += r"$^{+}$" if f > 0 else (r"$^{-}$" if f < 0 else "")
                    cells.append(v)
            head = rf"\multirow{{5}}{{*}}{{{fold[-4:]}}}" if i == 0 else ""
            lines.append(f"{head} & {COND_LABEL[cond]} & " + " & ".join(cells) + r" \\")
        if fold != "test2025":
            lines.append(r"\midrule")
    (out / "tab_desempeno.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def tab_resources(metrics: pd.DataFrame, out: Path, fold: str = "test2025"):
    m = metrics[(metrics["experiment"] == "pca") & (metrics["fold"] == fold)]
    agg = m.groupby(["condition", "model"]).mean(numeric_only=True)
    lines = []
    for cond in CONDITIONS:
        a = agg.loc[cond]
        cells = [str(int(a["n_env_features"].iloc[0])), dec(a["fit_time_stack_s"].iloc[0], 0),
                 dec(a["ram_infer_peak_mb_t1"].mean(), 1)]
        cells += [dec(a.loc[mod, "ram_model_loaded_mb_t1"], 0) for mod in MODELS]
        cells += [dec(a.loc[mod, f"infer_day_median_ms_t{t}"], 1)
                  for t in (1, 24) for mod in MODELS]
        lines.append(f"{COND_LABEL[cond]} & " + " & ".join(cells) + r" \\")
    (out / "tab_recursos.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def tab_history(metrics: pd.DataFrame, flags: pd.Series, panel_share: pd.DataFrame, out: Path):
    m = metrics[metrics["experiment"] == "history"]
    agg = m.groupby(["fold", "condition", "model"]).mean(numeric_only=True)
    lines = []
    for fold in ("A_post", "B_pre_post", "C_with_pandemic"):
        cells = [thousands(int(agg.loc[(fold, "raw", "rf"), "n_train"])),
                 dec(100 * panel_share.loc[fold, "train"], 1)]
        for mod in MODELS:
            for cond in ("raw", "pca_0.95"):
                v = dec(agg.loc[(fold, cond, mod), "f1"])
                if cond != "raw":
                    f = flags.get(("history", fold, cond, mod, "f1"), 0)
                    v += r"$^{+}$" if f > 0 else (r"$^{-}$" if f < 0 else "")
                cells.append(v)
        cells += [dec(agg.loc[(fold, c, "rf"), "fit_time_stack_s"], 0) for c in ("raw", "pca_0.95")]
        lines.append(f"{FOLD_LABEL[fold]} & " + " & ".join(cells) + r" \\")
    (out / "tab_historia.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


# tau is ordinal, so PCA levels share one validated blue ramp; "raw" takes a distinct hue.
TAU_COLORS = {"raw": "#f47230", "pca_0.80": "#84b9f3", "pca_0.90": "#338ced",
              "pca_0.95": "#1b64be", "pca_0.99": "#0e3d7e"}
TAU_LEGEND = {"raw": "Sin PCA", "pca_0.80": "PCA 80 %", "pca_0.90": "PCA 90 %",
              "pca_0.95": "PCA 95 %", "pca_0.99": "PCA 99 %"}


def fig_small(metrics: pd.DataFrame, out: Path):
    m = metrics[metrics["experiment"] == "small"]
    agg = m.groupby(["train_days", "condition", "model"])["f1"].agg(["mean", "std"])
    days = sorted(m["train_days"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, model in zip(axes, MODELS):
        for cond in CONDITIONS:
            a = agg.xs((cond, model), level=("condition", "model")).reindex(days)
            ax.errorbar(days, a["mean"], yerr=a["std"], color=TAU_COLORS[cond],
                        marker="s" if cond == "raw" else "o", markersize=4,
                        linewidth=2.4 if cond == "raw" else 1.6, capsize=2,
                        label=TAU_LEGEND[cond], zorder=3 if cond == "raw" else 2)
        ax.set_xscale("log")
        ax.set_xticks(days, [str(d) for d in days])
        ax.minorticks_off()
        ax.set_title(MODELS[model], fontsize=8, color=TEXT)
        style(ax)
    axes[0].set_ylabel("F1 (clase alta demanda)", fontsize=8, color=TEXT)
    axes[1].set_xlabel("Días de entrenamiento sorteados de 2024 (× 24 hospitales)",
                       fontsize=8, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "f1_pocos_datos.pdf")
    plt.close(fig)


def tab_small(metrics: pd.DataFrame, flags: pd.Series, out: Path, tau: str = "pca_0.90"):
    m = metrics[metrics["experiment"] == "small"]
    agg = m.groupby(["fold", "condition", "model"]).mean(numeric_only=True)
    lines = []
    for fold in sorted(m["fold"].unique()):
        a = agg.loc[fold]
        cells = [str(int(a.loc[("raw", "rf"), "train_days"])),
                 thousands(round(a.loc[("raw", "rf"), "n_train"])),
                 dec(a.loc[(tau, "rf"), "n_env_features"], 1)]
        for mod in MODELS:
            for cond in ("raw", tau):
                v = dec(a.loc[(cond, mod), "f1"])
                if cond != "raw":
                    f = flags.get(("small", fold, cond, mod, "f1"), 0)
                    v += r"$^{+}$" if f > 0 else (r"$^{-}$" if f < 0 else "")
                cells.append(v)
        cells += [dec(a.loc[(c, "rf"), "fit_time_stack_s"], 1) for c in ("raw", tau)]
        # RF size depends on rows, not on input width: raw and PCA are equal, so one column.
        cells.append(dec(a.loc[("raw", "rf"), "ram_model_loaded_mb_t1"], 0))
        lines.append(" & ".join(cells) + r" \\")
    (out / "tab_pocos_datos.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


# Alert levels are states, so they take the reserved status palette (dataviz skill),
# always paired with their text label; dark text only on the warning yellow.
LEVEL_NAMES = ("Verde", "Amarillo", "Naranja", "Rojo")
LEVEL_COLORS = ("#0aac23", "#fbb315", "#f18a59", "#dc3c3d")
LEVEL_INK = ("white", "#0b0b0b", "white", "white")
LEVEL_RANGE = ((0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0))


def fig_alert_levels(results: Path, out: Path):
    lv = pd.read_csv(results / "alert_levels_by_level.csv")
    lv = lv[lv["condition"] == "raw"]
    agg = lv.groupby(["test_year", "model", "level"])[["observed_rate", "captured"]].mean()
    years = sorted(lv["test_year"].unique())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})

    for lvl, (lo, hi) in enumerate(LEVEL_RANGE):
        ax.add_patch(plt.Rectangle((lvl - 0.42, lo), 0.84, hi - lo, color="#ececec", zorder=0))
    for k, model in enumerate(MODELS):
        for j, year in enumerate(years):
            a = agg.loc[(year, model)].reindex(range(4))
            filled = j == len(years) - 1
            ax.plot(np.arange(4) + (k - 1) * 0.24 + (j - 0.5) * 0.09, a["observed_rate"],
                    linestyle="none", marker=MARKERS[model], markersize=5,
                    color=COLORS[model], markerfacecolor=COLORS[model] if filled else "white",
                    markeredgewidth=1.2, zorder=3)
    ax.set_xticks(range(4), [f"{n}\n{int(lo * 100)}–{int(hi * 100)} %"
                             for n, (lo, hi) in zip(LEVEL_NAMES, LEVEL_RANGE)])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Frecuencia observada de alta demanda", fontsize=8, color=TEXT)
    ax.set_title("(a) Calibración: gris = rango nominal de P", fontsize=8, color=TEXT)
    style(ax)
    model_h = [plt.Line2D([], [], linestyle="none", marker=MARKERS[m], color=COLORS[m],
                          markersize=5, label=MODELS[m]) for m in MODELS]
    year_h = [plt.Line2D([], [], linestyle="none", marker="o", color="#666666", markersize=5,
                         markerfacecolor="#666666" if j == len(years) - 1 else "white",
                         label=f"Prueba {y}") for j, y in enumerate(years)]
    ax.legend(handles=model_h + year_h, fontsize=6.5, frameon=False, loc="upper left")

    rows = [(y, m) for y in years for m in MODELS]
    for i, (year, model) in enumerate(rows):
        left = 0.0
        for lvl in range(4):
            w = agg.loc[(year, model, lvl), "captured"]
            bx.barh(i, w, left=left, height=0.7, color=LEVEL_COLORS[lvl], edgecolor="white",
                    linewidth=1.2)
            if w >= 0.08:
                bx.text(left + w / 2, i, f"{w * 100:.0f}", ha="center", va="center",
                        fontsize=6.5, color=LEVEL_INK[lvl])
            left += w
    bx.set_yticks(range(len(rows)), [f"{MODELS[m]} {y}" for y, m in rows])
    bx.invert_yaxis()
    bx.set_xlim(0, 1)
    bx.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100 %"])
    bx.set_xlabel("Días de alta demanda observados, por nivel asignado (%)", fontsize=8, color=TEXT)
    bx.set_title("(b) Dónde caen los días de alta demanda", fontsize=8, color=TEXT)
    style(bx)
    bx.grid(False)
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n)
                       for n, c in zip(LEVEL_NAMES, LEVEL_COLORS)],
              fontsize=6.5, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(out / "niveles_alerta.pdf")
    plt.close(fig)


def tab_alert_levels(results: Path, out: Path, tau: str = "pca_0.90"):
    a = pd.read_csv(results / "alert_levels.csv")
    agg = a.groupby(["test_year", "condition", "model"]).mean(numeric_only=True)
    lines = []
    for year in sorted(a["test_year"].unique()):
        for i, model in enumerate(MODELS):
            r, p = agg.loc[(year, "raw", model)], agg.loc[(year, tau, model)]
            first = rf"\multirow{{3}}{{*}}{{{year}}}" if i == 0 else ""
            cells = [first, MODELS[model],
                     dec(r["recall_bin"]), dec(r["precision_bin"]),
                     dec(r["recall_ge1"]), dec(r["precision_ge1"]), dec(100 * r["alert_ge1"], 0),
                     dec(r["recall_ge2"]), dec(r["precision_ge2"]),
                     dec(100 * r["fn_near"], 0),
                     dec(p["recall_bin"]), dec(p["recall_ge1"])]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = BOTTOM
    (out / "tab_niveles.tex").write_text("\n".join(lines) + "\n")


def tab_alert_sensitivity(results: Path, out: Path, tau: str = "pca_0.90"):
    """One row per cut set (slides only): ranges over the six year x model cells, no PCA."""
    s = pd.read_csv(results / "alert_sensitivity.csv")
    a = pd.read_csv(results / "alert_levels.csv")
    keys = ["cuts", "test_year", "condition", "model"]
    m = s.groupby(keys).mean(numeric_only=True).reset_index()
    m = m.merge(a.groupby(keys[1:])["recall_bin"].mean().reset_index(), on=keys[1:])
    m["gain"] = m["recall_ge1"] - m["recall_bin"]

    def rng(v: pd.Series, nd: int = 2, scale: float = 1.0) -> str:
        return f"{dec(scale * v.min(), nd)}--{dec(scale * v.max(), nd)}"

    lines = []
    for cuts, g in m.groupby("cuts"):
        raw = g[g["condition"] == "raw"]
        lo = float(cuts.split("/")[0])
        # A level is calibrated in a cell when most seeds put its observed rate in its band.
        inside = raw[[f"inside_{i}" for i in range(4)]] >= 0.5
        pca_gap = raw["recall_ge1"].mean() - g[g["condition"] == tau]["recall_ge1"].mean()
        cells = [cuts.replace(".", "{,}").replace("/", " / "), f"1:{1 / lo:.1f}".removesuffix(".0").replace(".", "{,}"),
                 rng(raw["recall_ge1"]), rng(raw["precision_ge1"]),
                 rng(raw["alert_ge1"], 0, 100), rng(raw["gain"]),
                 f"{int(inside.iloc[:, :3].to_numpy().sum())}/{3 * len(raw)}",
                 f"{int(inside.iloc[:, 3].sum())}/{len(raw)}", dec(pca_gap).replace("-", "$-$")]
        bold = abs(lo - 0.20) < 1e-9
        lines.append(" & ".join(rf"\textbf{{{c}}}" if bold else c for c in cells) + r" \\")
    (out / "tab_sensibilidad_niveles.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def tab_threshold_sensitivity(results: Path, out: Path):
    """Experiment 1 per high-demand percentile: F1 change range over models (mean of the tau
    levels) and how many tau x model cells are consistent in the three seeds."""
    s = pd.read_csv(results / "threshold_sensitivity_summary.csv")
    signs = pd.read_csv(results / "threshold_sensitivity_signs.csv").fillna("")
    s, signs = (d[d["fold"].str.startswith("pca_test")] for d in (s, signs))
    f1 = signs[signs["metric"] == "f1"]
    lines = []
    for q, g in s.groupby("quantile"):
        share = g.groupby("fold")["positive_share"].first() * 100
        cells = [f"P{round(100 * q)}", f"{dec(share.min(), 1)}--{dec(share.max(), 1)}"]
        for fold in ("pca_test2023", "pca_test2024", "pca_test2025"):
            d = g[(g["fold"] == fold) & (g["condition"] != "raw")].groupby("model")["delta_f1"].mean()
            c = f1[(f1["fold"] == fold) & (f1["quantile"] == q)]["consistent"]
            cells += [f"{dec(d.min())} a {dec(d.max())}".replace("-", "$-$"),
                      f"{(c == '+').sum()} / {(c == '-').sum()}"]
        bold = abs(q - 0.75) < 1e-9
        lines.append(" & ".join(rf"\textbf{{{c}}}" if bold else c for c in cells) + r" \\")
    (out / "tab_sensibilidad_umbral.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def high_demand_shares(panel_path: Path) -> pd.DataFrame:
    import design
    import features
    panel = pd.read_csv(panel_path, dtype={"hospital_code": str, "commune_code": str},
                        parse_dates=["date"])
    d = features.tabular(panel)
    d["thr"] = d["hospital_code"].map(design.thresholds(panel))
    d = d[d["reported"] & d["thr"].notna()]
    rows = {}
    for f in design.PCA_FOLDS + design.HISTORY_FOLDS:
        tr = d[design.in_periods(d["date"], f.train)]
        te = d[design.in_periods(d["date"], (f.test,))]
        rows[f.name] = {"train": (tr[design.TARGET] > tr["thr"]).mean(),
                        "test": (te[design.TARGET] > te["thr"]).mean()}
    return pd.DataFrame(rows).T


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=CODE_DIR / "results")
    p.add_argument("--small-results", type=Path, default=CODE_DIR / "results_small")
    p.add_argument("--panel", type=Path, default=CODE_DIR / "panel_hospital_daily.csv")
    p.add_argument("--fig", type=Path, default=CODE_DIR.parent / "figuras")
    p.add_argument("--tab", type=Path, default=CODE_DIR.parent / "secciones" / "tablas")
    args = p.parse_args()
    args.fig.mkdir(parents=True, exist_ok=True)
    args.tab.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(args.results / "metrics.csv")
    flags = sig_flags(pd.read_csv(args.results / "bootstrap_ci.csv"))
    shares = high_demand_shares(args.panel)

    fig_variance(args.results, args.fig)
    fig_f1(metrics, args.fig)
    tab_folds(metrics, args.results, shares, args.tab)
    tab_performance(metrics, flags, args.tab)
    tab_resources(metrics, args.tab)
    tab_history(metrics, flags, shares, args.tab)

    # Post-hoc alert levels (alert_levels.py) read the saved predictions, not the models.
    if (args.results / "alert_levels.csv").exists():
        fig_alert_levels(args.results, args.fig)
        tab_alert_levels(args.results, args.tab)
        tab_alert_sensitivity(args.results, args.tab)
    else:
        print(f"no alert_levels.csv in {args.results}; run alert_levels.py first")
    if (args.results / "threshold_sensitivity_summary.csv").exists():
        tab_threshold_sensitivity(args.results, args.tab)
    else:
        print(f"no threshold sensitivity in {args.results}; run threshold_sensitivity.py first")

    # The small-data experiment is run separately (--experiment small --out results_small).
    small = args.small_results / "metrics.csv"
    if small.exists():
        small_metrics = pd.read_csv(small)
        small_flags = sig_flags(pd.read_csv(args.small_results / "bootstrap_ci.csv"))
        fig_small(small_metrics, args.fig)
        tab_small(small_metrics, small_flags, args.tab)
    else:
        print(f"no small-data results in {args.small_results}; skipping its figure and table")
    print(f"figures -> {args.fig}, tables -> {args.tab}")


if __name__ == "__main__":
    main()
