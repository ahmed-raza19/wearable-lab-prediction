# Phase 3: Does the timing of calibration days matter?

Calibration scheduling study by Abdul Samad, extending the team project with Ahmed Raza (AI3002 Machine Learning).

## Question
Phase 2 showed a person's level from their first k CGM days, shrunk towards the population, predicts later days well, with error growing within a week (drift). With the same k CGM days, does it matter *which* days they are: `early` (first k), `spaced` (spread over the window), or `late` (last k of the window)? `spaced` vs `early` is the practical question but mixes spread and freshness; `spaced` vs `late` separates them. Recency weighting of visits 1–5 is also tested (H4).

## Design
Locked in `PROTOCOL.md` (tag `protocol-v1`, before any new result). Primary dataset CGMacros v1.0.0 (window W=5, test = visits after 5); BIG IDEAs secondary, exploratory only (W=3). Targets GLU, MEAN24, SD24. Eligible: at least W+1 visits for that target; training = all other people, all their visits. Estimator: existing `variance_components`/`shrink_weight` from `p2.models`, `mu + w_k*(mean_cal - mu)`. No HbA1c, wearable, diet, random forests or MERF. Statistics: RMSE/MAE over all test days (mg/dL), 1,000 bootstrap resamples of people (seed 42, 95% percentile intervals, same resamples for both models), two-sided paired Wilcoxon on per-person MSE, Holm within each hypothesis family. A win needs Holm P < 0.05 and |difference| ≥ 1.0 mg/dL; otherwise "no reliable difference".

## Results (CGMacros; all numbers from `results/*.csv`)
RMSE by schedule:

| Target | k | Schedule | People | Test days | RMSE [95% CI] | MAE |
|---|---|---|---|---|---|---|
| GLU | 1 | early | 36 | 163 | 20.79 [15.39, 26.12] | 14.77 |
| GLU | 1 | late | 36 | 163 | 16.95 [12.40, 21.42] | 11.57 |
| GLU | 1 | mid | 36 | 163 | 20.02 [10.80, 30.66] | 11.72 |
| GLU | 2 | early | 36 | 163 | 20.35 [15.48, 25.26] | 14.84 |
| GLU | 2 | late | 36 | 163 | 14.70 [11.04, 18.23] | 10.27 |
| GLU | 2 | spaced | 36 | 163 | 17.29 [12.74, 21.78] | 11.96 |
| GLU | 3 | early | 36 | 163 | 17.55 [13.45, 21.74] | 12.85 |
| GLU | 3 | late | 36 | 163 | 13.67 [10.35, 17.03] | 9.46 |
| GLU | 3 | spaced | 36 | 163 | 15.42 [11.56, 19.22] | 10.86 |
| GLU | 5 | unweighted | 36 | 163 | 14.83 [11.28, 18.47] | 10.63 |
| GLU | 5 | weighted | 36 | 163 | 14.96 [10.55, 19.28] | 10.13 |
| MEAN24 | 1 | early | 42 | 193 | 19.23 [14.94, 23.90] | 14.51 |
| MEAN24 | 1 | late | 42 | 193 | 11.86 [9.45, 14.30] | 8.65 |
| MEAN24 | 1 | mid | 42 | 193 | 13.86 [10.39, 17.36] | 9.45 |
| MEAN24 | 2 | early | 42 | 193 | 16.81 [12.10, 22.40] | 12.09 |
| MEAN24 | 2 | late | 42 | 193 | 12.10 [9.34, 14.96] | 8.47 |
| MEAN24 | 2 | spaced | 42 | 193 | 13.63 [11.00, 16.68] | 10.08 |
| MEAN24 | 3 | early | 42 | 193 | 15.13 [10.87, 19.85] | 10.83 |
| MEAN24 | 3 | late | 42 | 193 | 11.98 [9.18, 14.89] | 8.24 |
| MEAN24 | 3 | spaced | 42 | 193 | 13.15 [10.47, 16.11] | 9.65 |
| MEAN24 | 5 | unweighted | 42 | 193 | 13.10 [9.72, 17.00] | 9.14 |
| MEAN24 | 5 | weighted | 42 | 193 | 11.69 [9.05, 14.41] | 8.18 |
| SD24 | 1 | early | 42 | 193 | 10.52 [8.42, 12.52] | 8.02 |
| SD24 | 1 | late | 42 | 193 | 9.53 [6.67, 12.62] | 6.13 |
| SD24 | 1 | mid | 42 | 193 | 7.98 [6.62, 9.24] | 5.93 |
| SD24 | 2 | early | 42 | 193 | 8.39 [6.99, 9.63] | 6.52 |
| SD24 | 2 | late | 42 | 193 | 8.69 [6.74, 10.88] | 6.23 |
| SD24 | 2 | spaced | 42 | 193 | 8.55 [6.86, 10.37] | 6.26 |
| SD24 | 3 | early | 42 | 193 | 7.71 [6.39, 8.85] | 5.82 |
| SD24 | 3 | late | 42 | 193 | 7.89 [6.19, 9.61] | 5.67 |
| SD24 | 3 | spaced | 42 | 193 | 7.96 [6.50, 9.36] | 5.84 |
| SD24 | 5 | unweighted | 42 | 193 | 7.38 [6.09, 8.63] | 5.59 |
| SD24 | 5 | weighted | 42 | 193 | 7.42 [6.09, 8.71] | 5.60 |

Hypothesis comparisons (difference = RMSE first − second; negative favours first):

| Hyp. | Target | k | Comparison | Diff [95% CI] | Holm P | Verdict |
|---|---|---|---|---|---|---|
| H1 | GLU | 2 | spaced − early | -3.06 [-6.42, 0.56] | 0.0234 | win for first |
| H1 | GLU | 3 | spaced − early | -2.13 [-4.48, 0.43] | 0.0763 | no reliable difference |
| H2 | GLU | 2 | spaced − late | 2.59 [0.14, 4.68] | 0.1540 | no reliable difference |
| H2 | GLU | 3 | spaced − late | 1.74 [0.12, 3.41] | 0.0210 | win for second |
| H3 | GLU | 1 | late − early | -3.84 [-8.64, 1.10] | 0.1538 | no reliable difference |
| H3 | GLU | 2 | late − early | -5.64 [-8.96, -2.02] | 0.0261 | win for first |
| H3 | GLU | 3 | late − early | -3.88 [-6.97, -0.69] | 0.0584 | no reliable difference |
| H4 | GLU | 5 | weighted − unweighted | 0.12 [-1.44, 2.40] | 0.1045 | no reliable difference |
| H1 | MEAN24 | 2 | spaced − early | -3.18 [-6.03, -0.51] | 0.0763 | no reliable difference |
| H1 | MEAN24 | 3 | spaced − early | -1.97 [-3.88, -0.12] | 0.1915 | no reliable difference |
| H2 | MEAN24 | 2 | spaced − late | 1.53 [-0.37, 3.25] | 0.4181 | no reliable difference |
| H2 | MEAN24 | 3 | spaced − late | 1.17 [0.00, 2.31] | 0.4181 | no reliable difference |
| H3 | MEAN24 | 1 | late − early | -7.37 [-10.67, -3.86] | 0.0001 | win for first |
| H3 | MEAN24 | 2 | late − early | -4.70 [-7.93, -1.11] | 0.0128 | win for first |
| H3 | MEAN24 | 3 | late − early | -3.15 [-5.39, -0.68] | 0.0327 | win for first |
| H4 | MEAN24 | 5 | weighted − unweighted | -1.41 [-2.87, 0.15] | 0.1045 | no reliable difference |
| H1 | SD24 | 2 | spaced − early | 0.15 [-0.96, 1.41] | 0.7302 | no reliable difference |
| H1 | SD24 | 3 | spaced − early | 0.25 [-0.45, 0.96] | 0.7950 | no reliable difference |
| H2 | SD24 | 2 | spaced − late | -0.14 [-1.05, 0.92] | 1.0000 | no reliable difference |
| H2 | SD24 | 3 | spaced − late | 0.07 [-0.68, 0.86] | 1.0000 | no reliable difference |
| H3 | SD24 | 1 | late − early | -1.00 [-3.41, 1.50] | 0.0254 | no reliable difference |
| H3 | SD24 | 2 | late − early | 0.29 [-1.14, 1.99] | 0.5938 | no reliable difference |
| H3 | SD24 | 3 | late − early | 0.18 [-0.89, 1.24] | 0.5938 | no reliable difference |
| H4 | SD24 | 5 | weighted − unweighted | 0.03 [0.00, 0.10] | 0.3173 | no reliable difference |

In short: H1 (spaced − early) is a win for spaced only for GLU k=2; the other five H1 tests show no reliable difference. H2 (spaced − late) is a win for late only for GLU k=3; otherwise no reliable difference. Late was as good as or better than spaced for glucose level targets; this is consistent with freshness, not proof of it. In a post-hoc check removing each person's first day, the fasting-glucose spacing gain disappeared (-3.06 to +0.05 mg/dL) and the mean-glucose late-vs-early gain shrank but remained, so first-day effects may explain part of it. H3 (late − early) wins for late in GLU k=2 and MEAN24 k=1,2,3. H4 (weighted − unweighted) shows no reliable difference for any target. SD24 shows no reliable difference in any H1–H4 test. BIG IDEAs and `mid` are exploratory only (see `results/comparisons.csv`); no P values are reported for them.

Figures: `results/figures/schedule_diagram.png`, `rmse_by_schedule.png`, `h1_h2_differences.png`. Demo: `demo/index.html` (aggregate numbers only).

## Limitations
- About 10 days per person, so "spaced" means spread over 5 days.
- `spaced` needs a longer deployment than `early` (sensor off and on, or worn longer).
- The hypothesis came from drift seen in these same datasets, so this is not an independent confirmation.
- CGM values are not lab glucose. Small samples.

## Exact commands
From the repo root (Python 3.12):
```bash
python -m venv .venv
.venv/bin/pip install -r phase2/requirements.txt
cd phase2 && ../.venv/bin/python -m p2.cgmacros download && ../.venv/bin/python -m p2.cgmacros build && cd ..
cd phase1 && ../.venv/bin/python -m src.data.big_ideas download --parts 8 && ../.venv/bin/python -m src.data.big_ideas process --workers 4 && cd ..
cd phase3
../.venv/bin/python -m p3.evaluate   # full run: writes results/*.csv and run.log
../.venv/bin/python -m p3.posthoc_first_day   # post-hoc: writes results/posthoc_first_day.csv
../.venv/bin/python -m p3.figures
../.venv/bin/python -m p3.export_demo
../.venv/bin/python -m pytest -q tests
```
Datasets are not committed; the download steps above fetch them from PhysioNet.
