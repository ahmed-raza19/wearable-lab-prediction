# Phase 1: Reproducing *Wearable sensors enable personalized predictions of clinical laboratory measurements*

**Course:** AI3002 Machine Learning (instructor: Ahmad Raza)
**Group 74:** Ahmed Raza (24i-0026), Abdul Sammad (24i-0095)
**Base paper:** J. Dunn *et al.*, *Nature Medicine* 27, 1105–1112 (2021), doi:[10.1038/s41591-021-01339-0](https://doi.org/10.1038/s41591-021-01339-0).
Authors' original R code: <https://github.com/jessilyn/wearables_vitalsigns>.

This folder is a Python re-implementation of the paper's main method:
- turning wearable heart rate, skin temperature, electrodermal activity (EDA) and step data into the paper's 153 features;
- random-forest and Lasso models scored with leave-one-person-out cross-validation and the paper's R statistic;
- bootstrap confidence bounds with Bonferroni correction;
- the resting-heart-rate analysis, the monitoring-window analysis and personalised models.

The compiled report, `Group74_Phase1_Report.pdf`, was submitted in Phase 1. Its LaTeX source is in [`report/`](report/).

## Important: what could and could not be reproduced

The paper's clinical lab results and clinic vital signs for its wearables cohort (iPOP) are **not public**. The authors' code reads them from a private `SECURE_data` folder, and the Stanford hospital records cohort is also private. The paper's data link provides only the watch data. So:

| Paper analysis | What we ran | Data |
|---|---|---|
| Fig. 1c–e, Ext. Data Fig. 1a: resting HR/temperature from the watch, resting definitions, circadian pattern, variance over 1 week / 2 weeks / 1 month | **E1**, reproduced on the public watch data. Clinic visit dates are private, so visits are placed every 30 days. The public files have no step counts, so a step proxy is calibrated to the paper's 4.05 steps/min. | Stanford public Basis release |
| Fig. 3a–c, Suppl. Table 2b: predicting labs from the 153 wearable features (RF, Lasso, linear baselines) vs clinic vitals | **E2**, same pipeline on a substitute dataset whose targets include two of the paper's 44 labs (glucose, HbA1c). Clinic vitals are replaced by "snapshot" vitals: 5 minutes of watch data just before the visit. | BIG IDEAs (PhysioNet) |
| Fig. 4a, Ext. Data Fig. 2a: monitoring-window length | **E3**, with windows of 1 day, 3 days, 5 days and all prior data (participants wore the devices for 8–10 days) | BIG IDEAs |
| Fig. 5a: personalised models | **E4**: personal mean, personal RF with an ID feature, and a mixed-effects model, predicting each visit from earlier visits | BIG IDEAs |
| Fig. 3d: penalised CCA on a group of related labs | **E5**, PMD-CCA on the group of four glucose/HbA1c targets | BIG IDEAs |
| Fig. 4b–c (single-person case study), all SEHR results | not reproduced: these need the private labs or hospital records | — |

None of the numbers here are a reproduction of the paper's 44-lab results. They test whether the *method* behaves the same way on comparable data. The report compares trends with the paper's published values in `paper_reported/`.

## Folder layout

```
phase1/
├── README.md               this file
├── requirements.txt        pinned Python dependencies
├── run_all.ps1 / run_all.sh  every step in order
├── src/
│   ├── config.py           paths, URLs, seed (42), bootstrap count
│   ├── data/
│   │   ├── stanford_basis.py        stream 48 watch CSVs from the remote tar -> per-minute Parquet
│   │   ├── stanford_tar_manifest.tsv byte offsets of each CSV inside the tar
│   │   └── big_ideas.py             download + checksum + per-minute Parquet for BIG IDEAs
│   ├── features.py         the paper's 153 wearable features (Suppl. Table 2a)
│   ├── evaluation.py       R statistic, LOPOCV, bootstrap, RF / Lasso+OLS / linear models
│   ├── bigideas_dataset.py visits, targets, snapshot vitals, feature table
│   ├── plotstyle.py        figure style
│   ├── make_report_assets.py  results CSVs -> LaTeX tables in report/tables, figures -> report/figures
│   └── experiments/        e0_describe_bigideas, e1_resting_hr, e2_lab_prediction,
│                           e3_time_windows, e4_personalized, e5_cca
├── paper_reported/         the paper's own source data (Fig. 1 and Fig. 3 spreadsheets)
├── results/
│   ├── tables/             every number in the report (CSV)
│   └── figures/            every figure in the report (PNG)
├── report/                 LaTeX source (main.tex, figures/, tables/)
└── data/                   created by the download scripts (not submitted)
```

## Requirements

- Python 3.12 (tested on 3.12.7, Windows 11; Linux/macOS should work)
- `curl` on the PATH (included with Windows 10/11, macOS and most Linux)
- About 25 GB of download and about 10 GB of free disk at peak (the 5 GB zip plus up to four 1 GB watch files). Raw files are deleted once they have been summarised; the per-minute Parquet files kept total about 150 MB.
- Runtime on a 10-core laptop: downloads take 1–3 hours depending on your connection; experiments take about 4 hours with the default bootstrap counts (measured: E2 2¾ h, E3 70 min, everything else under 15 min).

```bash
python -m pip install -r requirements.txt
```

## Data

1. **Stanford wearables release** (watch-data source named in the paper's data statement):
   <http://ipop-data.stanford.edu/wearable_data/Stanford_Wearables_data.tar> (20.4 GB).
   `src/data/stanford_basis.py` fetches each of the 48 `Basis_*.csv` files with an HTTP range request (offsets in `stanford_tar_manifest.tsv`), reduces it to one row per minute and deletes the raw file. It resumes where it stopped if interrupted.
2. **BIG IDEAs Lab Glycemic Variability and Wearable Device Data** (Bent *et al.*, PhysioNet, ODC-By 1.0):
   <https://physionet.org/content/big-ideas-glycemic-wearable/>. `src/data/big_ideas.py` downloads the v1.1.2 zip from PhysioNet's AWS open-data mirror, which is far faster than physionet.org. It verifies the SHA-256 checksums and compares every file used with v1.1.3 on physionet.org (`data/processed/big_ideas/version_check_vs_1.1.3.csv`): all are byte-identical except four food logs, which it replaces with their v1.1.3 versions. It then streams only HR, EDA, TEMP, ACC, Dexcom and food logs out of the zip and deletes the zip.

```bash
python -m src.data.stanford_basis --workers 4
python -m src.data.big_ideas download --parts 8
python -m src.data.big_ideas process --workers 4
```

## Reproducing the results

Run from the `phase1` folder, in this order (or run `run_all.ps1` / `run_all.sh`):

```bash
python -m src.experiments.e0_describe_bigideas           # dataset tables, example-day figure
python -m src.experiments.e1_resting_hr                  # resting HR / temperature (paper Fig. 1)
python -m src.experiments.e2_lab_prediction --n-boot 200 # lab prediction (paper Fig. 3, Suppl. Table 2b)
python -m src.experiments.e3_time_windows --n-boot 100   # window length (paper Fig. 4a)
python -m src.experiments.e4_personalized                # personalised models (paper Fig. 5a)
python -m src.experiments.e5_cca --n-boot 100            # penalised CCA on the glycaemic group (paper Fig. 3d)
python -m src.make_report_assets                         # CSV results -> LaTeX tables, figures -> report/
```

Outputs go to `results/tables/*.csv` and `results/figures/*.png`. All random processes use seed 42 (`src/config.py`).

- The paper used 1,000 bootstrap replicates. We used 200 (E2) and 100 (E3, E5) to keep the experiments to about four hours on a laptop. Pass `--n-boot 1000` to match the paper exactly.
- E4 bootstraps its held-out predictions 1,000 times.
- To redraw the E2 figures from the saved tables without rerunning the models, use `python -m src.experiments.e2_lab_prediction --plots-only`.

## Results at a glance

Full numbers, figures and the claim-by-claim comparison are in `report/` (sections Results and Comparison). Numbers from the paper are labelled *paper*; everything else is ours.

| Experiment | Our result | Paper | Verdict |
|---|---|---|---|
| E1 circadian resting HR | lowest 64.7 bpm at 05:00, highest 72.1 bpm at 20:00 | lowest at night / early morning | reproduced |
| E1 resting definition | < 50 steps adds 5.2 bpm in the daytime; 5-min windows 1–2 bpm above 10-min | looser definitions give higher wRHR | reproduced |
| E1 monitoring length | within-person SD 3.5 → 3.1 bpm (1 week → 1 month) | variance falls with longer monitoring | reproduced |
| E1 wRHR vs clinic HR variance | pooled 105.4 (within-person 11.9, between-person 101.1) | 53.2 vs clinic 93.2 | not reproduced (pooled) |
| E2 glucose / HbA1c, unseen people | R = 0 for all 9 models (bootstrap 0.00–0.08), P = 1 | R = 0.24 / 0.26, P = 0.26 (n.s.) | consistent (both n.s.) |
| E2 RF vs Lasso, wVS vs snapshot vitals | no significant difference (Wilcoxon P ≥ 0.11) | RF > Lasso; wVS > cVS for 37/44 labs | not reproduced |
| E2 pipeline controls | own mean HR R = 0.73–0.79; shuffled target R = 0 | — | pipeline works |
| E3 window length | no consistent effect across 1, 3, 5 days and all prior data (differences ≤ 0.13, bootstrap SD ≈ 0.2); all P ≥ 0.26 | haematology R = 0.411 (1 day) → 0 (1 month) | not reproduced (1 month not testable) |
| E4 personalised models | personal mean R = 0.82 (glucose) vs population 0–0.29 | +43 % variance explained | reproduced (larger) |
| E5 penalised CCA | glycaemic group R = 0.23 ± 0.20, P = 0.26 | Metabolic group 0.20 ± 0.04 | similar size, n.s. |

## Key settings (paper → this code)

| Setting | Paper (R 3.3.3) | Here (Python) |
|---|---|---|
| Random forest | `randomForest`, 500 trees, mtry = p/3, nodesize 5 | `RandomForestRegressor(n_estimators=500, max_features=1/3, min_samples_leaf=5)` |
| Lasso | `cv.glmnet`, nlambda = 100, one fold per training participant; non-zero features at λmin / λ1se refit with `lm` | same, implemented with `sklearn.linear_model.lasso_path` (`LassoSelectOLS` in `src/evaluation.py`) |
| Evaluation | LOPOCV; R = √(1 − RSS_model/RSS_null), clamped at 0 | same |
| Confidence / P-value | 1,000 bootstraps; mean and SD of R; P = share of bootstrap R = 0, × number of tests (Bonferroni) | same rule, B = 200 / 100 |
| Features | 153 (Suppl. Table 2a) over the 24 h before the visit | same 153 names. Day = 06:00–22:00. Resting = no steps in 10 minutes. High activity = ≥ 60 steps/min (the paper does not give its threshold). |
| Outliers | values > 3 SD from the mean removed | same, per participant and signal |

## Code provenance

No code in this folder was copied from another repository. The following are re-implemented from the authors' published R script `PaperCode.R`:
- the evaluation logic: null model, R statistic, clamping at 0, Lasso feature selection followed by an OLS refit, leave-one-person-out inner folds;
- the resting-heart-rate definitions.

The paper's reported values in `paper_reported/` are the Nature Medicine source-data files for Fig. 1 and Fig. 3.
