# Phase 2: Few-day personal calibration for predicting daily glucose from a wristband

**Course:** AI3002 Machine Learning (instructor: Ahmad Raza)
**Group 74:** Ahmed Raza (24i-0026), Abdul Sammad (24i-0095)
**Base paper:** J. Dunn *et al.*, *Nature Medicine* 27, 1105–1112 (2021), doi:[10.1038/s41591-021-01339-0](https://doi.org/10.1038/s41591-021-01339-0)

Phase 2 extends our Phase 1 reproduction ([`../phase1`](../phase1)) with a research contribution. The paper is in [`paper/`](paper/) (IEEE conference format).

## Research gap and idea

The base paper found that **personalised models** beat population models by a wide margin, but its personalised models needed more than 50 clinic visits per person and did not use the wearable. In Phase 1 we saw the same pattern on the public BIG IDEAs data: the paper's population random forest could not predict glucose for new people, while a person's own history could.

Phase 2 asks: *if a person wears a glucose monitor (CGM) for only the first k = 1, 2 or 3 days, how well can we then predict their daily glucose from the wristband alone, and does the wristband add anything once their personal level is known?*

| Research question | Comparison |
|---|---|
| RQ1: do a few calibration days beat the base paper's population model? | personal mean vs. population RF |
| RQ2: does shrinking the personal mean towards the population help when k is small? | empirical-Bayes shrunk mean vs. personal mean |
| RQ3: do day-to-day changes in the wristband signals add information? | baseline + within-person wearable model vs. baseline alone |

**Proposed predictor:** an empirical-Bayes shrunk personal baseline, `b = mu + w_k (ybar_k - mu)` with `w_k = k tau² / (k tau² + sigma²)` estimated on other people, plus a random forest trained on *within-person* changes of the 153 features. Baselines: the base paper's population random forest, the same forest with a personal offset, a paper-style mixed-effects model, and the plain personal mean. Every model is scored on the **same test days** (each person's 4th visit onwards), so only k changes.

## Main results

RMSE in mg/dL on the same test days (lower is better). Full table in the paper.

| Target | Population RF (base paper) | Personal mean, k = 1 | Personal mean, k = 3 | Shrunk mean, k = 1 |
|---|---|---|---|---|
| Fasting glucose (25 days, 9 people) | 20.3 | 15.4 | 11.7 | 14.7 |
| 24-h mean glucose (46 days, 14 people) | 12.4 | 10.0 | 7.6 | 9.7 |
| 24-h glucose SD (46 days, 14 people) | 7.4 | 7.7 | 5.7 | 6.7 |

- **RQ1:** three calibration days cut the population model's error by 42 %, 38 % and 24 %; the person-level bootstrap interval of the gain excludes zero for all three targets.
- **RQ2:** shrinkage helps when only one day is available (most for glucose SD), and is neutral by three days.
- **RQ3:** the within-person wearable model gives no reliable gain; electrodermal activity (EDA) is the only signal that carries some information.

## How to run

Phase 2 reuses the Phase 1 code (`phase1/src`) and the processed BIG IDEAs data. Python 3.12 and the pinned packages of Phase 1:

```bash
cd phase1
python -m pip install -r requirements.txt
python -m src.data.big_ideas download --parts 8      # 5 GB zip from PhysioNet's AWS mirror
python -m src.data.big_ideas process --workers 4     # per-minute Parquet files; the zip is deleted afterwards
cd ../phase2
python -m p2.personalise --n-boot 1000 2>&1 | grep -v -e "sklearn.utils.parallel.delayed" -e "warnings.warn(" | tee results/p2_run.log
python -m p2.figures                                 # figures -> results/figures, LaTeX tables -> paper/tables
```

The first command runs all models, the bootstrap, the importance analysis and the robustness check (about 12 minutes). With scikit-learn 1.9.1 / joblib 1.6.0 the parallel random forests print a harmless notice (`sklearn.utils.parallel.delayed should be used with ...`) millions of times; the `grep -v` drops it. It does not affect any result: two full runs gave identical output files. `python -m p2.personalise --summary-only` re-scores the saved predictions without refitting any model.

No trained weights are stored: every model is small and is refit from the data in the run above. All held-out predictions are saved in `results/tables/p2_predictions.csv` and `p2_sensitivity_predictions.csv`, so every table and figure can be rebuilt without refitting. The paper compiles with pdfLaTeX (e.g. Overleaf, upload the `paper/` folder) or Tectonic.

## Folder layout

```
phase2/
├── README.md
├── p2/
│   ├── __init__.py         paths; makes the Phase 1 package importable
│   ├── personalise.py      the experiment: calibration protocol, models, bootstrap, tests, importance
│   └── figures.py          figures and LaTeX tables from the saved results
├── results/
│   ├── tables/             predictions, results, planned comparisons, importance, robustness check (CSV)
│   ├── figures/            figures used in the paper (PNG)
│   └── p2_run.log          console output of the full run
├── paper/                  IEEE conference paper (main.tex, figures/, tables/)
├── prior_work_bigideas.md  survey of published work on the BIG IDEAs dataset
└── prior_work_bigideas.bib
```

## Settings

| Setting | Value |
|---|---|
| Data | BIG IDEAs v1.1.2 (PhysioNet), 16 people, 07:00 visits, 24-h feature window (as in Phase 1) |
| Targets | fasting glucose, 24-h mean and SD of CGM glucose (HbA1c excluded: one value per person) |
| Calibration days | k = 1, 2, 3 (each person's first k visits of that target) |
| Test days | each person's 4th visit onwards, identical for every k |
| Random forests | 500 trees, 1/3 of features per split, min. 5 samples per leaf (as in the base paper) |
| Uncertainty | 1,000 bootstrap resamples of **people**; paired Wilcoxon tests on per-person MSE |
| Seed | 42 |
| Runtime | about 12 minutes on a 10-core laptop CPU, no GPU |
