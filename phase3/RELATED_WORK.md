# Related work: does the timing of calibration days matter?

Phase 3 question (PLAN.md): with the same number k of CGM calibration days, does it
matter *which* days they are — `early` (first k), `spaced` (k spread over the window)
or `late` (last k) — when predicting later days, with identical test days for every
schedule? This file surveys calibration timing/scheduling for personalised glucose
estimation, intermittent CGM for personalisation, and recalibration frequency of
wearable glucose models. Searched 2026-12-28. Every link below was checked and opens.

## Answer to the key question

**No study found has tested our exact question**: same k, same estimator, same test
days, comparing early vs spaced vs late calibration days for predicting later glucose
days. The closest work varies *how much* calibration data or *how often* recalibration
happens, not *which* days at fixed k:

- Yao et al. (2026) train on the first ~2 (or 3) consecutive days only — an `early`
  schedule; no spaced/late arm.
- DirecNet (2006) varied number and timing of fingerstick calibrations within 24 h,
  but k changed together with timing, and the target was sensor accuracy, not
  prediction of later days.
- Acciaroli et al. (2018) reduce calibration *frequency* (2/day →
  0.25/day); again k is not held fixed.
- Dunn et al. (2021) note monitoring length and proximity to prediction date matter,
  but do not compare schedules at fixed k.
- Periodic-CGM trials (e.g. ACCEDE) compare wearing schedules for clinical outcomes,
  not calibration-day choice for a personalised predictor.

So the early/spaced/late comparison at fixed k appears untested; Phase 3 proceeds as
planned. (Absence of evidence from this search, not proof of absence.)

## Entries

### 1. Yao et al., Nature Communications 2026 — short MI-CGM training, then NI-CGM alone
- Link: https://pubmed.ncbi.nlm.nih.gov:443/42957678/ (doi:10.1038/s41467-026-74531-w)
- What they did: "Adaptive Non-invasive CGM": a minimally invasive CGM (MI-CGM) and a
  metabolic-heat non-invasive CGM (NI-CGM) worn together for ~2 days of training; a
  GRU model learns the person-specific mapping; MI-CGM removed, NI-CGM continues alone.
  MARD ~15.6% in a 5-day test; ~23.9% in interval use >2 months later. A variant
  trained on the first 3 days was also evaluated on later days.
- Data: 18 participants round 1 (9 diabetic, 9 healthy); 6 in round 2 (>2 months).
- Split type: temporal (train first ~2–3 days, test following days / later round).
  Calibration days are always the earliest consecutive days — no spaced/late arm.
- Access: abstract only (full text via nature.com returned 503 to automated fetch).

### 2. Dunn et al., Nature Medicine 2021 — wearable personalised lab prediction (Phase 2 base paper)
- Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC8293303/ (doi:10.1038/s41591-021-01339-0)
- What they did: smartwatch vital signs predict clinical lab results; personalised
  models beat population models. Abstract states monitoring length and proximity of
  the monitoring period to the prediction date play a critical role — motivation for
  timing mattering, but schedules at fixed k are not compared.
- Data: 54 participants, ~3 years, ~40 clinic visits each.
- Split type: personalised vs population models over longitudinal visits.
- Access: full text.

### 3. Bent et al., npj Digital Medicine 2021 — BIG IDEAs smartwatch glucose
- Link: https://pubmed.ncbi.nlm.nih.gov/34079049/ (doi:10.1038/s41746-021-00465-w)
- What they did: noninvasive smartwatch + food logs over 10 days detect personalised
  glucose deviations and predict interstitial glucose (up to 84% / 87% accuracy).
  Source study of the BIG IDEAs dataset used here.
- Data: 25,000 simultaneous interstitial glucose and wearable measurements.
- Split type: population leave-one-person-out and personalised models.
- Access: abstract only.

### 4. DirecNet Study Group, Diabetes Technology & Therapeutics 2006 — "Evaluation of factors affecting CGMS calibration"
- Link: https://pubmed.ncbi.nlm.nih.gov/16800753/ (doi:10.1089/dia.2006.8.318), 8(3):318-325
- What they did: retrospectively recalibrated CGMS varying number (3, 4, 5, 7) and
  timing of fingerstick calibrations within ~24 h; concluded timing appeared more
  important than number; calibrating during glucose stability helped. Closest
  "timing matters" evidence, but k and timing change together and the horizon is 24 h.
- Data: 50 subjects with type 1 diabetes (10–18 y), two ~24 h inpatient stays.
- Split type: retrospective recalibration against laboratory reference.
- Access: full text.

### 5. Acciaroli, Vettoretti, Facchinetti, Sparacino, Cobelli, IEEE Trans Biomed Eng 2018 — "Reduction of blood glucose measurements to calibrate subcutaneous glucose sensors: a Bayesian multiday framework"
- Link: https://pubmed.ncbi.nlm.nih.gov/28541194/ (doi:10.1109/TBME.2017.2706974), 65(3):587-595
- What they did: multiple-day sensor-variability model + Bayesian estimation reduces
  calibration frequency from 2/day to 0.25/day while improving MARD vs manufacturer
  calibration (12.83% → 11.62%). Frequency, not day choice at fixed k.
- Data: 108 CGM signals, 7 days, Dexcom G4 Platinum.
- Split type: retrospective, progressively fewer-calibration scenarios.
- Access: abstract only.

### 6. Lei, Zou, Cheng, Li, Guo, Translational Medical Engineering 2026 — "A two-stage calibration algorithm for long-term fingerstick-free continuous glucose monitoring"
- Link: https://www.lumoscience.com/Journals/TME/articles/tme.2026.v1.i2.002 (doi:10.64187/tme.2026.v1.i2.002), 1(2):16-33
- What they did: two-stage calibration algorithm aimed at long-term
  fingerstick-free CGM. Drift correction, not schedule choice.
- Access: full text (new journal, vol. 1).

### 7. Akturk, Sakamoto, Vigers, Shah, Pyle, J Diabetes Sci Technol 2025 — "Minimum sampling duration for continuous glucose monitoring metrics to achieve representative glycemic outcomes in suboptimal continuous glucose monitor use"
- Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC11874234/ (doi:10.1177/19322968231200901), 19(2):345-351
- What they did: minimum sampling duration for CGM metrics in users with
  type 1 diabetes and CGM use below full wear (suboptimal, <70% over 90 days).
  About representativeness of a window, not calibration scheduling.
- Data: 336 real-life CGM users with type 1 diabetes, 90 days.
- Split type: sampling-period vs full-90-day correlation.
- Access: full text.

### 8. FIND investment-case report, South Africa, May 2026 — "Investment case for CGM access for people living with type 1 diabetes: accessing care in the public sector in South Africa"
- Link: https://www.finddx.org/wp-content/uploads/2026/05/ACCEDE_v5_20260505.pdf
- What they did: investment-case report (FIND, Diagnosis for All; no individual
  authors named) synthesising the ACCEDE trial: continuous vs periodic CGM
  (2 weeks every 3 months) vs SMBG in type 1 diabetes. At 6 months periodic CGM
  gave significant HbA1c reductions vs SMBG; by 9 months neither continuous nor
  periodic differed significantly; across analyses periodic performed similarly
  to continuous. (Not "similarly at 6 months".) Intermittent wear for outcomes,
  not for training a personalised predictor.
- Data: people with type 1 diabetes in South African public sector, 9-month intervention.
- Split type: randomised three-arm trial.
- Access: full text (report PDF).

### 9. Datasets used in Phase 3 (from Phase 2 references)
- BIG IDEAs Lab glycemic variability and wearable device data v1.1.2, PhysioNet 2023.
  Link: https://doi.org/10.13026/zthx-5212 — dataset record, full text.
- CGMacros v1.0.0, PhysioNet 2025. Link: https://doi.org/10.13026/3z8q-x658 —
  dataset record, full text.

## Implications for Phase 3

- The fixed-k early/spaced/late comparison is not answered by the work above; the
  nearest evidence (DirecNet timing > number; Dunn proximity matters; Yao accuracy
  decay >2 months) motivates the hypothesis without settling it.
- Recency weighting (H4) is the continuous analogue of `late`; prior drift-correction
  work (entries 5–6) supports testing it, with h chosen on training people only.
- Limitations from PLAN.md section 2 apply: ~10 days/person, spaced = spread over
  5 days, longer deployment than early, hypothesis from drift in these same datasets,
  CGM values are not lab glucose, small samples.
