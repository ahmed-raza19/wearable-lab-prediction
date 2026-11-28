# Prior work on the BIG IDEAs dataset (for Phase 2)

The instructor approved BIG IDEAs as our substitute dataset. He asked us to find earlier published work on the same dataset, so that Phase 2 results can be compared with it. This note lists that work and the numbers we can compare against.

**How the papers were found (17 Nov 2026).**
- I searched the OpenAlex index for every paper citing the dataset (DOI 10.13026/aw6y-fc44) or its two companion papers (Bent *et al.* 2021, two papers). That gave 174 citing papers.
- About 20 of them actually use the BIG IDEAs data. The rest only cite it.
- **Full text checked:** Bent 2021 (npj), Bent 2021 (BMJ), Karunarathna 2025 and Miyakoshi 2024.
- **Abstract only:** all other numbers. Check those papers' full text before quoting them in the Phase 2 paper.
- OpenAlex can miss papers. Before submitting Phase 2, also check Google Scholar's "Cited by" list for the dataset.

BibTeX for every paper below is in [`prior_work_bigideas.bib`](prior_work_bigideas.bib); the keys are given in brackets.

---

## 1. Short answer

- About 20 papers and preprints (2021–2026) use BIG IDEAs.
- Two are by the dataset's own authors (Bent *et al.* 2021). They are the closest to our work.
- Most of the others predict the **5-minute glucose reading**, which is a different task from ours. We predict daily or visit-level targets: fasting glucose, 24-hour mean and SD of glucose, and HbA1c.
- The papers split into two groups by how they test their models:
  - **Person-level split** (the test person is never in training): results are weak, about as good as predicting the average.
  - **Random split of time points** (the same person appears in both training and test): results look very good.
  
  Our Phase 1 uses a person-level split, so our results belong with the first group.

---

## 2. Same targets as our E2: person-level glucose summaries and HbA1c

**Bent *et al.* 2021, *BMJ Open Diabetes Research & Care*** [`bent2021hba1c`], full text checked.

- **Setup:**
  - Same 16 participants.
  - One value per person for each target: HbA1c, plus 27 glucose-variability metrics computed over the whole 8–10 days.
  - Model: a random forest on summary features of the wristband signals.
  - Evaluation: leave-one-person-out cross-validation (LOOCV).
  - HbA1c was also tested on an external group of 10 people from the iPOP cohort, which is the same cohort as our base paper.
- **HbA1c:**
  - Leave-one-person-out: RMSE 0.281, MAPE 4.87%, R² = 26%.
  - External group: RMSE 0.357, MAPE 5.12%, R² = 4.3%.
  - The authors write that the model **"did not exceed the performance of the mean model"**, which they explain by the narrow HbA1c range (5.2–6.4).
- **Glucose summaries** (their Table 1, leave-one-person-out):

  | Target | Spread between people (SD) | Model's average error |
  |---|---|---|
  | Mean glucose | 9.98 mg/dL | RMSE 11.04 mg/dL (MAPE 9.8%) |
  | Glucose SD | 4.27 mg/dL | RMSE 4.48 mg/dL (MAPE 22.7%) |

  In both cases the error is about as large as the spread between people. That is no better than predicting the average for everyone, even though the paper counts 11 of its 27 metrics as "high accuracy" (MAPE < 10%).
- **Comparison with our Phase 1 (E2):**
  - **HbA1c:** we get R = 0 for every model, which matches the authors' own conclusion.
  - **Mean glucose:** our random forest is somewhat above zero (R = 0.355, bootstrap 0.25, not significant). Their mean-glucose model is not better than the mean.
  - **Unit of analysis differs:** they predict one value per person; we predict one value per day or visit.
- **Sensor importance for HbA1c (theirs):** skin temperature 33%, EDA 28%, accelerometry 25%, heart rate 14%. Skin temperature and EDA were also our top random-forest features in E2.

---

## 3. Predicting the 5-minute glucose reading

How the data is split decides the result, so the table records it for each paper.

| Paper | Inputs | Split | Best result | Checked |
|---|---|---|---|---|
| Bent *et al.* 2021, *npj Digit. Med.* [`bent2021glucose`] (the dataset paper) | 69 features: wristband + **food log** + sex + HbA1c | **Leave-one-person-out** | XGBoost RMSE 21.22 ± 4.14 mg/dL, MAPE 14.3%. Personalised model (first half of each person's data → second half): RMSE 21.10, MAPE 13.3% | full text |
| Seyedebrahimi *et al.* 2026, medRxiv [`seyedebrahimi2026leakage`] | wristband only; CGM history; both | **Person-grouped CV** (15 people) | **Wristband only: RMSE 22.58 ≈ time of day only 22.63 ≈ predicting the training mean 22.76.** "Wrist signals carry no glucose information beyond the cohort mean." Forecasting 30 min ahead from CGM history: 13.9; adding wrist signals doesn't help | abstract |
| Snajdr *et al.* 2025, CIEES [`snajdr2025generative`] | wristband; generative models (VAE, seq2seq), XGBoost, LSTM | Leave-one-person-out, plus personalised models | Leave-one-person-out RMSE down to 17.45 (generative). Personalised XGBoost 4.04, VAE + LSTM 12.9 | abstract |
| Beten *et al.* 2025, ECSA [`beten2025shift`] | wristband; XGBoost | 10 people train / 5 people test | Models do badly on new people; the error grows with how different the test person's glucose distribution is | abstract |
| Karunarathna & Liang 2025, *Sensors* [`karunarathna2025freeliving`] | 236 passive features, **no food log** | **Random 80/20 split of 5-min windows** (same people in train and test) | XGBoost RMSE 11.9, MARD 7.1%, R² 0.73, 99.4% in Clarke error grid zones A+B | full text |
| Shan & Yu 2026, *Appl. Sci.* [`shan2026fusion`] | wristband + **food log** | 5-fold CV (abstract doesn't say person-level) | LightGBM RMSE 12.9, MARD 7.9%, R² 0.69 | abstract |
| Ali *et al.* 2024, *Electronics* [`ali2024comparison`] | wristband + **food log**; 10 models | not stated in abstract | Regression RMSE 9.04–68.07, R² up to 0.84; high/normal/low classification accuracy 40–78% | abstract |
| Ali *et al.* 2023, CSDE [`ali2023prediction`] | 73 features (69 from Bent 2021 + 4 new) | Stratified k-fold | Classification accuracy SVM 69.1%, decision tree 72.4% | abstract |
| Bent *et al.* 2021 (as above), classification | same 69 features | Repeated stratified k-fold over samples | Personal high/normal/low glucose classes: balanced accuracy 84.3% | full text |

**Main point:** on a person-level split, the best wristband-only result (RMSE ≈ 22.6) equals predicting the average, and even with food logs it barely improves (21.2). The papers reporting RMSE 9–13 mg/dL use random splits, where the same person is in training and test, and/or food logs. Those numbers can't be compared with person-level results.

---

## 4. Other studies on the dataset

- **Miyakoshi & Ito 2024, *JMIR Diabetes*** [`miyakoshi2024association`] (full text):
  - Correlations between glucose and the wrist signals are weak, |r| ≤ 0.24 (EDA SD r = −0.24 at a 15-minute lag).
  - Carbohydrate intake is the strongest predictor of the post-meal glucose rise.
- **Piersanti *et al.* 2025, *Sensors*** [`piersanti2025skintemp`]: new skin-temperature variability measures differ between in-range and out-of-range glucose (Wilcoxon test, within each subject; 15 subjects).
- **López *et al.* 2026, *Diabetes Technol. Obes. Med.*** [`lopez2026glucowise`]:
  - Predicts post-meal glucose peaks with leave-one-person-out evaluation on 15 people.
  - Notes that a previous pipeline on this dataset had *generated* demographic variables and HbA1c instead of reading them from `Demographics.csv`. This is a warning about data quality in earlier work.
- **Zhao 2026, Research Square** [`zhao2026reliability`]: transfers a post-meal glucose model between the CGMacros dataset and BIG IDEAs. The transfer largely fails, and measurement reliability limits what any model can reach.
- **Prioleau *et al.* 2025, arXiv** [`prioleau2025glucoseml`]: includes BIG IDEAs in a benchmark of 10 public CGM datasets (forecasting from glucose history only).
- **Alamelu *et al.* 2026** [`alamelu2026flhybrid`]: reports 97.85% accuracy for "diabetes diagnosis" on BIG IDEAs. **Treat with caution:** no participant in the dataset has diabetes (HbA1c 5.2–6.4), so it's unclear what the labels were.
- **Also use BIG IDEAs** (citation and abstract only, not checked): an LSTM on the BVP signal (ICBBS 2024), the AIM-W input-adaptive framework (WF-IoT 2025), SHAP-based per-subject feature selection (GCCE 2025), a recurrence-plot deep-learning model (EMBC 2024), and DTW-clustered personalised LSTMs on 16 people (IEEE BigData 2023).

---

## 5. What this means for Phase 2

1. **Our Phase 1 results agree with the published work.**
   - HbA1c and glucose summaries can't be predicted for a new person from the wristband alone (the dataset authors' own BMJ paper).
   - Wristband-only glucose estimation equals predicting the average under a person-level split (Seyedebrahimi 2026).
   
   We can cite both in Phase 2 to show our null result isn't an implementation error.
2. **Compare only against person-level-split numbers:** Bent 2021 (RMSE 21.2) and Seyedebrahimi 2026 (22.6 wristband only; 22.8 for predicting the mean). Random-split numbers (RMSE 9–13) aren't comparable. Always report the mean-predictor baseline next to our model, as Phase 1 already does with the R statistic.
3. **Possible directions.** These are ideas to discuss with the instructor; each still needs a novelty check against this list.
   - **Personalisation with a short calibration period.** Our E4 showed a person's own history dominates. Snajdr 2025 and Beten 2025 point the same way. A study of how many calibration days are needed would extend the base paper's Fig. 5.
   - **Leakage and evaluation study.** Re-run published pipelines under a person-level split vs a random split. Seyedebrahimi 2026 has already done much of this for 5-minute glucose, so that alone isn't novel. Doing it for the daily and HbA1c targets could be.
   - **Food log + wristband for daily targets.** The base paper had no food logs; BIG IDEAs has them.
