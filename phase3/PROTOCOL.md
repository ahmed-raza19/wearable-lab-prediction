# Phase 3 protocol (locked before any new result)

Copied exactly from PLAN.md section 2, plus limitations. Tag: `protocol-v1`.

## 2. Locked decisions

| Item | Decision |
|---|---|
| Primary dataset | CGMacros v1.0.0 |
| Secondary, exploratory only | BIG IDEAs (the version the existing scripts download) |
| Targets | `GLU`, `MEAN24`, `SD24` |
| Visit order | Per person and target: drop missing target, sort by `visit` date, number from 1 |
| Window W | CGMacros 5, BIG IDEAs 3 |
| Test days | All visits after W. Identical for every schedule |
| Eligible to be tested | At least W+1 visits for that target |
| Training data | All **other** people, all their visits (eligible or not) |
| Estimator | Existing `variance_components` and `shrink_weight` from `p2.models`: `mu + w_k * (mean_cal - mu)` |
| HbA1c, wearable, diet, random forests, MERF | Not used |

**CGMacros schedules** (visit numbers)

| k | early | spaced | late |
|---|---|---|---|
| 1 | 1 | 3 (called `mid`, secondary) | 5 |
| 2 | 1,2 | 1,5 | 4,5 |
| 3 | 1,2,3 | 1,3,5 | 3,4,5 |

**BIG IDEAs:** k=1: {1}, {3}. k=2: early {1,2}, spaced {1,3}, late {2,3}.

**Recency weighting (CGMacros only, calibration = visits 1 to 5)**

- Weight `w_i = 2 ** (-d_i / h)`, where `d_i` = calendar days between visit i and visit 5.
- `mean_cal = sum(w_i*y_i) / sum(w_i)`; effective days `n_eff = sum(w_i)**2 / sum(w_i**2)`; pass `n_eff` to `shrink_weight` as k.
- `h` grid: 1, 2, 4, 8, infinity. Infinity = unweighted.
- Choose `h` separately for each target and held-out person p, using training people only: for each eligible q in the training set T, estimate `mu, tau2, sigma2` from T without q, predict q's test days, take q's mean squared error; average over q; pick the smallest. Within 1e-9, pick the larger h.

**Hypotheses** (difference = RMSE of first minus second; negative favours the first)

| ID | Comparison | Tests in the Holm family |
|---|---|---|
| H1 (primary) | spaced − early | k=2,3 × 3 targets = 6 |
| H2 (primary) | spaced − late | k=2,3 × 3 targets = 6 |
| H3 (secondary) | late − early | k=1,2,3 × 3 targets = 9 |
| H4 (secondary) | weighted − unweighted | 3 targets = 3 |

`mid` and all BIG IDEAs comparisons are exploratory: report differences and intervals, no P values.

**Statistics**

- RMSE over all test days, mg/dL; also MAE.
- 1,000 bootstrap resamples of **people**, seed 42, 95% percentile intervals. Both models use the same resamples.
- Two-sided paired Wilcoxon on per-person mean squared error. If all differences are zero, P = 1.
- Holm correction within each hypothesis family.
- A comparison counts as a **win** only if Holm P < 0.05 **and** the difference is at least 1.0 mg/dL in size. Otherwise write "no reliable difference". Never write "equivalent" or "no effect".

**Limitations to state in every write-up**

- About 10 days per person, so "spaced" means spread over 5 days.
- `spaced` needs a longer deployment than `early` (sensor off and on, or worn longer).
- The hypothesis came from drift seen in these same datasets, so this is not an independent confirmation.
- CGM values are not lab glucose. Small samples.
