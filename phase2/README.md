# Phase 2: Few-day personal calibration for predicting daily glucose from a wristband

**Course:** AI3002 Machine Learning (instructor: Ahmad Raza)
**Group 74:** Ahmed Raza (24i-0026), Abdul Sammad (24i-0095)
**Base paper:** J. Dunn *et al.*, *Nature Medicine* 27, 1105–1112 (2021), doi:[10.1038/s41591-021-01339-0](https://doi.org/10.1038/s41591-021-01339-0)

Phase 2 extends our Phase 1 reproduction ([`../phase1`](../phase1)) with a research contribution. The paper is in [`paper/`](paper/) (IEEE conference format).

## Research gap and idea

The base paper found that **personalised models** beat population models by a wide margin, but its personalised models needed more than 50 clinic visits per person and did not use the wearable. In Phase 1 we saw the same pattern on the public BIG IDEAs data: the paper's population random forest could not predict glucose for new people, while a person's own history could.

Phase 2 asks: *if a person wears a glucose monitor (CGM) for only the first k days, how well can we then predict their daily glucose from the wristband (and a food log) alone, how many days are needed, and is that worth more than a single HbA1c lab test?*

| Research question | Comparison |
|---|---|
| RQ1: do a few calibration days beat the base paper's population model? | personal mean vs. population RF |
| RQ2: does shrinking the personal mean towards the population help when k is small? | empirical-Bayes shrunk mean vs. personal mean |
| RQ3: do day-to-day changes in the wristband signals add information? | shrunk mean + wearable deviation model vs. shrunk mean |
| RQ4: does a food log add information, alone or with the wristband? | shrunk mean + diet (+ wearable) vs. without |
| RQ5: how do calibration days compare with one HbA1c test, and does HbA1c help as a prior? | shrunk mean vs. HbA1c regression; shrunk to HbA1c vs. shrunk mean |

Two further baselines from the literature are compared with the shrunk mean: a linear mixed model (the base paper's personalised model type) and a mixed-effects random forest (MERF; Hajjem *et al.*, 2014).

**Proposed predictor:** an empirical-Bayes shrunk personal baseline, `b = m + w_k (ybar_k - m)` with `w_k = k tau² / (k tau² + sigma²)`, where the prior mean `m` is either the population mean or the level predicted from the person's HbA1c, and `tau²`, `sigma²` are estimated on the other people. A random forest trained on *within-person* changes of the wearable and/or diet features can be added on top. Every model is scored on the **same test days** for every k, so only k changes. Theory gives the expected error of each baseline in closed form, and a simulation (`p2/simulate.py`) checks it to within 3 %.

## Data

| | BIG IDEAs (main) | CGMacros (external validation) |
|---|---|---|
| Source | PhysioNet v1.1.2 (open) | PhysioNet v1.0.0 (open, CC BY-NC-SA 4.0) |
| People | 16 (normal to prediabetic) | 45 (15 healthy, 16 prediabetic, 14 type 2 diabetes) |
| Wearable | Empatica E4: heart rate, steps (from the accelerometer), EDA, skin temperature | Fitbit Sense: heart rate, activity (METs) |
| Features | 153 (Phase 1, the paper's schema) | 81 (same schema on the Fitbit signals) |
| Visits per person | 3–8 (median 6.5) | 4–11 (median 10) |
| Calibration days k | 1, 2, 3 (test: 4th visit on) | 1–5 (test: 6th visit on) |
| Food log | logged foods with nutrients | logged meals with macronutrients |
| HbA1c | one value per person | one value per person |

Targets (one value per person per 07:00 visit): fasting glucose (GLU), and the mean (MEAN24) and SD (SD24) of CGM glucose over the 24 hours before the visit.

Two CGMacros details are handled explicitly (see [`p2/cgmacros.py`](p2/cgmacros.py)):

- **METs:** 11 of 45 files have no METs column, only activity calories. METs are rebuilt as calories divided by the person's resting-calorie floor. On the 33 people that have both columns, this matches the recorded METs to 0.1 in 97.7 % of minutes, and the share of resting minutes exactly in 32 of 33 (`python -m p2.cgmacros check-mets`).
- **Non-wear time:** Fitbit books resting energy while the watch is off. Activity is therefore kept only for minutes with a heart-rate reading.

## Main results

RMSE in mg/dL on the same test days (lower is better). Full tables, intervals and tests are in `results/tables/` and the paper.

**CGMacros** (45 people)

| Target (test days, people) | Population RF (base paper) | HbA1c regression | Shrunk mean, k = 1 | Shrunk to HbA1c, k = 1 | Personal mean, k = 5 | MERF, k = 5 |
|---|---|---|---|---|---|---|
| Fasting glucose (163, 36) | 26.9 | 20.0 | 20.8 | 19.7 | 15.2 | 14.6 |
| 24-h mean glucose (193, 42) | 32.5 | 20.9 | 19.2 | 18.1 | 13.1 | 12.7 |
| 24-h glucose SD (193, 42) | 13.7 | 10.1 | 10.5 | 9.4 | 7.4 | 7.6 |

**BIG IDEAs** (16 people)

| Target (test days, people) | Population RF (base paper) | HbA1c regression | Shrunk mean, k = 1 | Shrunk to HbA1c, k = 1 | Personal mean, k = 3 | MERF, k = 3 |
|---|---|---|---|---|---|---|
| Fasting glucose (25, 9) | 20.3 | 18.7 | 14.7 | 15.1 | 11.7 | 12.0 |
| 24-h mean glucose (46, 14) | 12.4 | 12.9 | 9.7 | 9.9 | 7.6 | 7.1 |
| 24-h glucose SD (46, 14) | 7.4 | 6.6 | 6.7 | 6.6 | 5.7 | 6.4 |

P values below are Holm-adjusted paired Wilcoxon tests on per-person error, within each planned comparison and dataset (over all targets and k).

- **RQ1, calibration beats the population model.**
  - On CGMacros, five calibration days cut the base-paper model's error by 43 %, 60 % and 46 % (all P ≤ 0.002). For 24-h mean glucose a single day is already enough (−12.4 mg/dL, P = 0.037).
  - On BIG IDEAs, three days cut it by 42 %, 38 % and 24 %. The bootstrap intervals exclude zero, but with 9–14 people no comparison survives the Holm correction.
- **RQ2, shrinkage helps with few days.** On CGMacros fasting glucose, the shrunk mean beats the raw personal mean at k = 2–4 (P ≤ 0.027). The gain shrinks as k grows, as theory predicts.
- **RQ3, wristband changes do not help.** On CGMacros, adding the wearable deviation model makes 24-h glucose SD *worse* after one calibration day (P < 0.001). It never gives a significant gain.
- **RQ4, food log does not help.** The diet features give no reliable gain in either dataset.
- **RQ5, HbA1c versus calibration.**
  - One HbA1c value explains about two thirds of the between-person variance on CGMacros (14–40 % on BIG IDEAs, where HbA1c varies little). The fitted slope for mean glucose, 25.2 mg/dL per HbA1c point, is close to the ADAG value of 28.7.
  - Three or more CGM days beat HbA1c for 24-h mean glucose and SD (P = 0.011 and 0.038 at k = 3), but not for fasting glucose.
  - Using HbA1c as the prior lowers the one-day error on CGMacros (e.g. glucose SD 10.5 → 9.4 mg/dL; not significant after Holm), and the benefit disappears by k = 3.
- **Simple is enough.** The shrunk mean is as accurate as MERF everywhere. On CGMacros fasting glucose it is slightly better than the paper-style mixed model.
- **Drift.** In the same people, the error of a one-day calibration grows over the following week. On CGMacros fasting glucose, 27 of 38 people have larger errors 5+ days later than 1–2 days later (Wilcoxon P = 0.01, before multiplicity correction). For fasting and mean glucose the observed learning curves lie above the theory line, which assumes a stable personal level; drift accounts for much of that gap.
- **Pooled secondary analysis** (added after the main results, [`p2/pooled.py`](p2/pooled.py)). Both cohorts are combined with a sign-flip test on each person's log(MSE ratio), stratified by cohort, at the k both share (1–3), Holm-adjusted within each comparison.
  - At k = 3 the typical person's RMSE drops by 48 % vs. 51 % (MEAN24) and 30 % vs. 40 % (SD24) in BIG IDEAs vs. CGMacros, so BIG IDEAs replicates the CGMacros effect.
  - Pooled, calibration beats the population forest for MEAN24 from k = 1 (P = 0.014) and SD24 from k = 2 (P = 0.004), but not for fasting glucose. It beats HbA1c for MEAN24 from k = 2 and SD24 at k = 3. No other comparison reaches P < 0.05.
  - The one-day gain of the HbA1c prior on CGMacros (observed 1.0–1.1 mg/dL) matches the size the closed-form theory predicts (0.7–1.3 mg/dL), as does its fading by k = 3 (`results/tables/a1c_prior_theory.csv`).

## How to run

Phase 2 reuses the Phase 1 code (`phase1/src`) and its processed BIG IDEAs data. Python 3.12; package versions are pinned in [`requirements.txt`](requirements.txt), which includes Phase 1's.

```bash
cd phase2
python -m pip install -r requirements.txt

# data (once)
cd ../phase1
python -m src.data.big_ideas download --parts 8      # BIG IDEAs: 5 GB zip from PhysioNet's AWS mirror
python -m src.data.big_ideas process --workers 4     # per-minute Parquet files; the zip is deleted afterwards
cd ../phase2
python -m p2.cgmacros download                       # CGMacros: 657 MB zip, checksum-checked, keeps only the CSVs
python -m p2.cgmacros build                          # visit table -> data/processed/cgmacros_table.parquet

# experiments
python -m pytest -q tests                            # 11 tests, about 3 minutes
python -m p2.personalise --datasets bigideas cgmacros --n-boot 1000 2>&1 | grep -v -e "sklearn.utils.parallel.delayed" -e "warnings.warn(" -e "catastrophic cancellation" -e "kurtosis(x, fisher" > results/p2_run.log
python -m p2.simulate                                # theory check -> results/tables/simulation.csv
python -m p2.figures                                 # figures -> results/figures, LaTeX tables -> paper/tables
python -m p2.pooled                                  # secondary analysis (needs reliability.csv from p2.figures)
```

On Windows, run these commands in Git Bash. In PowerShell, leave out everything from `2>&1` onwards in the `p2.personalise` line (`grep` is not available there); the results are the same.

The experiment fits every model for every person, target and k, and runs the bootstrap, the tests, the importance analysis, the robustness check and the drift analysis. It takes about 2 hours on a 12-thread laptop CPU with no GPU: 20 minutes for BIG IDEAs and 95 for CGMacros.

With scikit-learn 1.9.1 / joblib 1.6.0, the parallel random forests print a harmless notice (`sklearn.utils.parallel.delayed should be used with ...`) millions of times; the `grep -v` drops it and a few numerical warnings from constant feature windows. Repeated runs give identical output files. `python -m p2.personalise --summary-only` re-scores the saved predictions without refitting any model.

No trained weights are stored: every model is small and is refit from the data in the run above. All held-out predictions are saved (`results/tables/*_predictions.csv`), so every table and figure can be rebuilt without refitting. The paper compiles with pdfLaTeX (e.g. Overleaf, upload the `paper/` folder) or Tectonic.

## Folder layout

```
phase2/
├── README.md
├── requirements.txt
├── p2/
│   ├── __init__.py         paths; makes the Phase 1 package importable
│   ├── datasets.py         the two datasets as visit tables with wearable, diet and HbA1c columns
│   ├── cgmacros.py         CGMacros download, checks and feature table
│   ├── diet.py             diet features from the food logs (24 h before each visit)
│   ├── models.py           variance components, shrinkage, HbA1c prior, mixed model, MERF
│   ├── personalise.py      the experiment: calibration protocol, all models, bootstrap, tests, importance, drift
│   ├── simulate.py         closed-form theory and its simulation check
│   ├── figures.py          figures and LaTeX tables from the saved results
│   └── pooled.py           secondary analysis: pooled two-cohort test, theory check of the HbA1c prior
├── tests/test_core.py      tests on synthetic data, including a leakage test
├── results/
│   ├── tables/             predictions, results, comparisons, importance, drift, simulation (CSV), per dataset
│   ├── figures/            figures (PNG)
│   └── p2_run.log          console output of the full run
└── paper/                  IEEE conference paper (main.tex, figures/, tables/)
```

## Settings

| Setting | Value |
|---|---|
| Visits | one per study day at 07:00, 24-h feature window (as in Phase 1) |
| Targets | fasting glucose, 24-h mean and SD of CGM glucose |
| Designs | main: the same test days for every k; robustness: all days after the k calibration days (also used for drift) |
| Leakage control | everything learned from data is learned on the other people; a test checks that changing a person's test-day glucose leaves their predictions unchanged |
| Random forests | 500 trees, 1/3 of features per split, min. 5 samples per leaf (as in the base paper) |
| MERF | EM with out-of-bag residuals, up to 10 iterations; a new person's intercept is the BLUP from their calibration days |
| Uncertainty | 1,000 bootstrap resamples of **people**; paired Wilcoxon tests on per-person MSE, Holm-adjusted within each planned comparison and dataset |
| Importance | grouped permutation importance (per signal) on held-out days, 30 repeats |
| Seed | 42 |
| Runtime | about 2 hours on a 12-thread laptop CPU, no GPU |
