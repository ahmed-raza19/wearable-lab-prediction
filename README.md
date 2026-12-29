# Predicting Clinical Laboratory Measurements from Wearable Vital Signs

Semester project for **AI3002 Machine Learning**: a Python reproduction and extension of

> J. Dunn, L. Kidziński, R. Runge, *et al.* **Wearable sensors enable personalized predictions of clinical laboratory measurements.** *Nature Medicine* 27, 1105–1112 (2021). doi:[10.1038/s41591-021-01339-0](https://doi.org/10.1038/s41591-021-01339-0)

| | |
|---|---|
| **Group** | 74 |
| **Members** | Ahmed Raza (24i-0026), Abdul Sammad (24i-0095) |
| **Instructor** | Ahmad Raza |
| **Language** | Python 3.12 (scikit-learn, statsmodels, pandas) |

## Project phases

| Phase | Goal | Status | Where |
|---|---|---|---|
| **Phase 1** | Re-implement the paper's method and compare our results with the published ones | Complete (report dated 19 Nov 2026) | [`phase1/`](phase1/) · report in [Releases](../../releases/tag/v1.0-phase1) |
| **Phase 2** | Few-day personal calibration: how many days of personal glucose data a wristband model needs, and whether the wristband adds anything on top (IEEE-style paper) | Complete (paper dated 7 Dec 2026) | [`phase2/`](phase2/) · paper in [Releases](../../releases/tag/v2.0.1-phase2), LaTeX source in [`phase2/paper/`](phase2/paper/) |
| **Phase 3** | Calibration scheduling: does which k calibration days are used (early/spaced/late) matter? | Complete | [`phase3/`](phase3/) |

## Repository structure

```
.
├── phase1/                     Phase 1: base-paper implementation
│   ├── README.md               setup, data download and exact commands to reproduce every result
│   ├── requirements.txt        pinned Python dependencies
│   ├── run_all.ps1 / .sh       full pipeline: download -> preprocess -> experiments -> report assets
│   ├── src/                    source code (data download, 153 features, models, evaluation, experiments E0-E5)
│   ├── results/                every table (CSV) and figure (PNG) reported, plus run logs
│   ├── paper_reported/         the paper's published source data, used for comparison
│   └── report/                 LaTeX source of the Phase 1 report
├── phase2/                     Phase 2: research contribution
│   ├── README.md               research questions, results summary and exact commands
│   ├── p2/                     datasets, models, experiment, theory check and figure code (reuses phase1/src)
│   ├── tests/                  tests on synthetic data, including a leakage test
│   ├── results/                predictions, results, comparisons and figures
│   ├── paper/                  IEEE conference paper (LaTeX)
│   └── prior_work_bigideas.*   survey of published work on the same dataset
├── LICENSE                     MIT (code); third-party data keeps its own terms
└── README.md                   this file
```

## Phase 1 in brief

The paper's clinical lab results are private, so we ran the watch-only analysis (E1) on the authors' **public watch data** and the lab-prediction pipeline (E2–E5) on **BIG IDEAs**, a public wearable and glucose dataset from the same research group (approved by the instructor). Numbers marked *paper* are the authors'; all others come from our code.

| Experiment | Our result | Paper | Verdict |
|---|---|---|---|
| E1 resting heart rate: daily rhythm, resting definitions, longer monitoring | all three effects present on the paper's own data | same effects | reproduced |
| E1 watch vs. clinic heart-rate variance | pooled variance 105 vs. clinic 93 | 53 vs. 93 | not reproduced (pooled) |
| E2 glucose and HbA1c from wearables, unseen people | R = 0 for all 9 models | R = 0.24 / 0.26, not significant | consistent |
| E2 random forest vs. Lasso; wearables vs. clinic vitals | no significant difference | RF and wearables better | not reproduced |
| E3 length of the monitoring window | no consistent effect | shorter is better | not reproduced |
| E4 personalised vs. population models | personal mean R = 0.82 vs. 0–0.29 | +43 % variance explained | reproduced |
| E5 penalised CCA on a lab group | R = 0.23, not significant | Metabolic group R = 0.20 | partly |

Full details, figures and the claim-by-claim comparison are in the Phase 1 report (attached to the [v1.0-phase1 release](../../releases/tag/v1.0-phase1)).

## Phase 2 in brief

Phase 1 showed that the paper's population model cannot predict glucose for a new person, but a person's own history can. Phase 2 measures how much personal data is needed: a person wears a glucose monitor for the first few days, then only the wristband. It is tested on BIG IDEAs and, as external validation, on CGMacros (45 people, including type 2 diabetes). On CGMacros, five calibration days cut the error of the paper's population model by 43 % (fasting glucose), 60 % (daily mean glucose) and 46 % (daily glucose spread). A simple empirical-Bayes shrunk baseline is as accurate as a mixed-effects random forest. Three CGM days are worth more than one HbA1c test for daily mean glucose and spread, and day-to-day wristband and food-log changes add no reliable information. Details in [`phase2/README.md`](phase2/README.md).

## Phase 3 in brief

Phase 3: calibration scheduling study, by Abdul Samad, extending the team project. With the same k CGM calibration days, same estimator and same test days, it compares early, spaced and late schedules on CGMacros (BIG IDEAs exploratory). Spaced beats early reliably in one of six primary tests; late was as good as or better than spaced for glucose level targets; this is consistent with freshness, not proof of it. In a post-hoc check removing each person's first day, the fasting-glucose spacing gain disappeared (-3.06 to +0.05 mg/dL) and the mean-glucose late-vs-early gain shrank but remained, so first-day effects may explain part of it. Details, limitations and exact commands in [`phase3/README.md`](phase3/README.md).

## Quick start

```bash
cd phase1
python -m pip install -r requirements.txt
./run_all.sh            # or run_all.ps1 on Windows
```

The data (about 25 GB of downloads, reduced to about 150 MB on disk) is **not** stored in this repository; the scripts download it from the public sources. See [`phase1/README.md`](phase1/README.md) for step-by-step commands, runtimes and settings.

## Data sources

- **Stanford wearables release** (watch data cited by the paper): <http://ipop-data.stanford.edu/wearable_data/>
- **BIG IDEAs Lab Glycemic Variability and Wearable Device Data**, PhysioNet, ODC-By 1.0: <https://physionet.org/content/big-ideas-glycemic-wearable/>
- **CGMacros** (Phase 2 external validation), PhysioNet, CC BY-NC-SA 4.0: <https://physionet.org/content/cgmacros/1.0.0/>

## License

MIT covers code only. Files derived from CGMacros follow CC BY-NC-SA 4.0 and BIG IDEAs follows ODC-By 1.0. The code and documentation written for this project are released under the [MIT License](LICENSE). Third-party material keeps its own terms:

- `phase1/paper_reported/`: source-data files published with Dunn *et al.* (2021), included for comparison only;
- the datasets (not stored in this repository): the Stanford wearables release, BIG IDEAs (PhysioNet, Open Data Commons Attribution 1.0) and CGMacros (PhysioNet, CC BY-NC-SA 4.0).
