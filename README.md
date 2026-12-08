<div align="center">

# Principal Component Analysis of Environmental Sensor Lags for Forecasting Daily Respiratory Emergency Visits

### Accuracy and Computational Cost

**Does compressing 350 lagged air-quality and weather readings with PCA make hospital-level
forecasts more accurate or cheaper to run?**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-189FDD)](https://xgboost.ai/)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C)](https://matplotlib.org/)
[![LaTeX](https://img.shields.io/badge/LaTeX-IEEEtran-008080?logo=latex&logoColor=white)](https://www.ctan.org/pkg/ieeetran)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Paper (PDF)](build/ieee-conf.pdf) · [Key results](#key-results) · [Reproduce](#reproduce) · [Data](#data) · [Cite](#citation)

</div>

---

> [!NOTE]
> **In short.** PCA of 350 lagged environmental readings lowered the error of a Poisson GLM
> (MAE 5.27 → 5.08 in 2025) and cut training time by 91 %, but did not make the tree models
> more accurate. Every model forecasts a day of 24 hospitals in ≤ 53.3 ms on a 15 W laptop,
> and the GLM with PCA folds into 3.1 kB of weights.

## Overview

Respiratory emergency visits in Santiago, Chile, follow air pollution and weather with a
delay of several days. A forecaster that is not told the shape of that delay must receive
each variable at many lags: here **10 weather variables × 28 lags + 5 pollutants × 14 lags
= 350 highly correlated inputs** per hospital and day, fed by public monitoring networks.

This repository holds the code, data, results and manuscript of a study that compresses
those inputs with principal component analysis (PCA) and measures, in the same experiment,
**accuracy** and **computational cost**, on a 24-core server and on a 15 W laptop processor,
and how far the fitted models shrink without refitting.

```mermaid
flowchart LR
    A["DEIS<br/>emergency visits"] --> D["Hospital-day data<br/>24 hospitals, 2022–2025"]
    B["SINCA<br/>air quality"] --> D
    C["Meteorological<br/>Office"] --> D
    D --> E["350 environmental lags<br/>+ past visits + calendar"]
    E --> F{"PCA<br/>none · 80–99 %"}
    F --> G["Poisson GLM · RF<br/>XGBoost · Stacking"]
    G --> H["Accuracy<br/>MAE, paired bootstrap"]
    G --> I["Cost<br/>server · 15 W laptop"]
    G --> J["Model reduction<br/>fold · truncate"]
```

| | |
|---|---|
| 🏥 **Hospitals** | 24 public hospitals of the Santiago Metropolitan Region |
| 🎯 **Target** | daily emergency visits for respiratory causes (ICD-10 J00–J98) |
| 📅 **Period** | 2022–2025 (post-pandemic); tuning on 2022→2023, tests on 2024 and 2025 |
| 🧠 **Models** | Poisson GLM · Random forest · XGBoost · stacked ensemble (Ridge) |
| 🗜️ **PCA conditions** | none, and 80 / 90 / 95 / 99 % of retained variance |
| 📏 **Reference** | naive forecasts (previous day, same weekday, 7-day mean) |
| 🎲 **Uncertainty** | 3 seeds × day-level paired bootstrap (1,000 replicates) |

## Key results

| | Finding | Evidence (test 2025) |
|:-:|---|---|
| ✅ | Every model beats the 7-day mean | best MAE **4.97** vs **5.50** visits per hospital-day (−9.7 %) |
| 📉 | PCA improves the linear model | Poisson GLM MAE **5.27 → 5.08** with 80 % variance retained |
| ➖ | PCA does not improve tree models | RF and XGBoost unchanged at 80–90 %, worse at 99 % |
| ⏱️ | PCA makes retraining cheaper | full pipeline **669 s → 61 s** (−91 %); peak prediction memory −53 % |
| 💻 | Serving is cheap on modest hardware | every model forecasts a day in **≤ 53.3 ms** on an Intel Core i3-8145U |
| 🗜️ | Models shrink without refitting | GLM with PCA folds into **3.1 kB**, **0.06 ms**/day with NumPy alone; RF with 50 of 500 trees: MAE +0.7 %, **47 → 4.7 MB** |
| 🌱 | Short histories: PCA helps trees | with 20 training days PCA lowers tree error (no model yet beats the 7-day mean); the GLM is unstable below 160 days |

<table>
  <tr>
    <td width="50%"><img src="docs/pca_effect.png" alt="Change in MAE when the environmental lags are replaced by principal components"></td>
    <td width="50%"><img src="docs/model_reduction.png" alt="MAE against serialized size of truncated random forests and XGBoost"></td>
  </tr>
  <tr>
    <td><em>Change in MAE when the 350 lags are replaced by principal components (negative: PCA helps). Mean ± SD over three seeds.</em></td>
    <td><em>MAE against model size when RF and XGBoost keep only their first trees (seed 42). The folded GLM, at 3.1 kB, lies off the axis.</em></td>
  </tr>
</table>

## Repository structure

<details>
<summary>File tree</summary>

```
pca_lags/
├── ieee-conf.tex              # manuscript (IEEEtran conference)
├── referencias.bib            # cited references
├── build/ieee-conf.pdf        # compiled paper
├── figuras/                   # paper figures (generated)
├── secciones/tablas/          # paper tables and \val{} numbers (generated)
├── docs/                      # README images (generated)
└── code/
    ├── panel_hospital_daily.csv   # hospital-day data used by every experiment
    ├── design.py                  # target, years, folds, small-data sizes
    ├── features.py                # environmental lags, autoregressive and calendar inputs
    ├── tune.py                    # hyperparameter search (train 2022, validate 2023)
    ├── pca_pipeline.py            # experiments, bootstrap, cost measurements
    ├── measure_inference.py       # latency and memory of one saved model
    ├── edge_benchmark.py          # the same measurements on another machine
    ├── compress_models.py         # folded GLM and truncated forests, no refitting
    ├── measure_folded.py          # latency and memory of a folded GLM, NumPy only
    ├── paper_assets.py            # every table, figure and number of the paper
    ├── report_assets.py           # shared plotting helpers
    ├── extract_data.py            # how the panel was built (needs a local database)
    └── results_*/                 # results used in the paper
```

</details>

Every number in the manuscript is a `\val{key}` macro written by `code/paper_assets.py`
from the result files, so text, tables and results cannot drift apart.

## Reproduce

```bash
git clone https://github.com/aavzpy2023/pca_lags.git && cd pca_lags
python -m venv .venv
.venv/bin/pip install -r code/requirements.txt
```

### ⚡ From the included results (minutes)

```bash
cd code && ../.venv/bin/python paper_assets.py && cd ..
latexmk -pdf -outdir=build ieee-conf.tex
```

Regenerates all tables, figures and values, and the README images in `docs/`, then compiles the paper.

### 🔁 From the data (about 6 h on 24 cores)

```bash
cd code
# 1. hyperparameters per model and PCA condition (~30 min)
python tune.py --n-jobs 24 --out results_tune
# 2. main experiment: tests 2024 and 2025, three seeds (~3 h)
python pca_pipeline.py --experiment pca --params results_tune/tuned_params.json \
    --n-jobs 24 --keep-models test2025:42 --out results_paper
# 3. amount of training data: 10–365 days of 2024, test 2025 (~2 h)
python pca_pipeline.py --experiment small --params results_tune/tuned_params.json \
    --glm-inner-alpha --infer-threads "" --n-jobs 24 --out results_small_paper
# 4. robustness check with default hyperparameters
python pca_pipeline.py --experiment pca --n-jobs 24 --out results_ar
# 5. model reduction: folded GLM and truncated forests, from the models kept in step 2
python compress_models.py --out results_compress
```

<details>
<summary>Notes on the full run</summary>

- Accuracy is deterministic given the seeds; times and memory depend on the machine.
- Step 4 was originally run with a pipeline version without the GLM, so its stacked-ensemble
  values differ with the current code. The paper uses only its RF and XGBoost values.
- `pca_pipeline.py` also computes classification metrics on a high-demand threshold, kept
  from an earlier version of the study; the paper reports regression metrics only.
- Fitted models (~0.9 GB) and per-day predictions (~0.5 GB) are not versioned; the run
  writes them again.

</details>

### 💻 On low-power hardware

Copy the models written by step 2 (`code/results_paper/models/`), `measure_inference.py`,
`edge_benchmark.py` and `requirements-edge.txt` (exact versions, needed to load the models):

```bash
pip install -r requirements-edge.txt
python edge_benchmark.py models/ --threads 1,2,4 --rounds 3
```

Each model and thread count runs in a fresh process, three rounds in random order; copy the
resulting `results_edge/` back into `code/`.

For the reduced models, `python compress_models.py --export <dir>` writes a ready folder
(truncated forests, folded GLMs, reference models and scripts); run the same command there
with `--out results_edge_compress` and copy that folder back into `code/`.

**Tested environment:** Python 3.14.6, scikit-learn 1.9.1, XGBoost 3.4.1, NumPy 2.5.5,
pandas 3.1.2, SciPy 1.18.1, Matplotlib 3.11.2 (Linux). Laptop measurements: Python 3.12.0
with the same libraries.

## Data

`code/panel_hospital_daily.csv` has one row per hospital and day (24 hospitals, 2011–2025;
the study uses 2022–2025), built from public sources:

| Source | Content |
|---|---|
| [DEIS, Chilean Ministry of Health](https://analiticadeis.minsal.cl/urgencias/) | daily emergency visits by cause (public CSV files and dashboard) |
| [SINCA](https://sinca.mma.gob.cl) | PM2.5, PM10, O₃, NO₂, CO |
| Chilean Meteorological Office | temperature, humidity, precipitation, wind, pressure, radiation, cloud cover |

Counts are aggregated by hospital and day and contain no patient-level data.

## Citation

```bibtex
@misc{vinajerazamora2026pcalags,
  author = {Vinajera-Zamora, Andrey and Montejo-Sanchez, Samuel and Arias-Carrasco, Raul},
  title  = {Principal Component Analysis of Environmental Sensor Lags for Forecasting
            Daily Respiratory Emergency Visits: Accuracy and Computational Cost},
  year   = {2026},
  note   = {Manuscript prepared for IEEE LatinIoT 2027. Code and data:
            https://github.com/aavzpy2023/pca_lags}
}
```

## Authors

Instituto Universitario de Investigación y Desarrollo Tecnológico,
Universidad Tecnológica Metropolitana, Santiago, Chile.

| Author | ORCID |
|---|---|
| Andrey Vinajera-Zamora | [0000-0002-4922-457X](https://orcid.org/0000-0002-4922-457X) |
| Samuel Montejo-Sanchez | [0000-0003-1622-3180](https://orcid.org/0000-0003-1622-3180) |
| Raul Arias-Carrasco | [0000-0003-1698-9282](https://orcid.org/0000-0003-1698-9282) |

## Acknowledgments

Supported in part by ANID FONDECYT Regular No. 1241977, FONDECYT Iniciación No. 11261195,
and ANID CPS-RTC CIA250016, Chile.

## License

Code under the [MIT License](LICENSE). The data derive from public sources and remain
subject to their terms of use.
