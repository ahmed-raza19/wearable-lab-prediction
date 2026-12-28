# PLAN: Does the timing of calibration days matter?

Owner: Abdul Samad. Builder: an AI agent. This file is the single source of truth.

## 0. Rules for the agent (read before every step)

1. Do **one step at a time**, in order. After each step, run its **Check**, commit, update `PROGRESS.md`, and report.
2. At every **STOP**, wait for Abdul's written "go".
3. If anything is missing, unclear, fails twice, or differs from this plan: stop and ask. Do not guess or substitute.
4. Never change a locked decision (section 2), a test, or an expected number to make something pass.
5. Do not edit `phase1/` or `phase2/`. New work goes in `phase3/` (exception: step 6.3).
6. Never compute or look at any result for a `spaced`, `late` or weighted schedule before tag `protocol-v1` is pushed.
7. Never commit datasets, `data/` folders or tokens. The repo is Ahmed's (`ahmed-raza19/wearable-lab-prediction`). Work and push **only** on branch `phase3`. Never push to `main`, force-push, merge, delete branches or tags, edit releases or settings, or contact anyone.
8. Never invent a citation, number or result. Every number in any text must come from a CSV in `phase3/results/`.
9. A null or negative result is a valid outcome. Report it as it is.

## 1. Background

The repo is a team project by Ahmed Raza and Abdul Samad (AI3002). Phase 2 showed that a person's level, taken from their first k glucose-monitor (CGM) days and shrunk towards the population, predicts later days far better than a population random forest. It also found error growing within a week (drift).

**New question:** with the same k CGM days, does it matter *which* days they are?

- `early`: the first k days (what Phase 2 did)
- `spaced`: k days spread over a window
- `late`: the last k days of the window

`spaced` vs `early` is the practical question, but it mixes two things: spread and freshness. `spaced` vs `late` separates them.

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

## 3. Repo layout

```
PLAN.md  PROGRESS.md
phase3/
  README.md  PROTOCOL.md  RELATED_WORK.md
  p3/__init__.py  schedules.py  weighting.py  evaluate.py  figures.py  export_demo.py
  tests/test_p3.py
  results/  predictions.csv  results.csv  comparisons.csv  half_life.csv  figures/  run.log
  demo/index.html
```

`p3/__init__.py` must `import p2` after adding `../phase2` to `sys.path`. Run everything from `phase3/`.

## 4. Phases and steps

### Phase 0: setup

- **0.1 (Abdul, by hand)** Confirm Ahmed agrees to Phase 3 and to making the repo public, and that the instructor allows it. After it is public, create a **classic** token with only the `public_repo` scope and a 30-day expiry, and enter it through the agent's secure credential prompt, never in chat. (A fine-grained token cannot write to another person's repo. This scope can write to every public repo you have access to, so delete the token when done.) Then:
  ```bash
  git clone https://github.com/ahmed-raza19/wearable-lab-prediction
  cd wearable-lab-prediction
  git checkout -b phase3
  # copy PLAN.md into this folder
  git add PLAN.md && git commit -m "Add Phase 3 plan" && git push -u origin phase3
  ```
- **0.2** Clone the repo and check out `phase3`. Set `git config user.name "Abdul Samad"` and `user.email` to the GitHub email Abdul gives you (ask; do not guess). Confirm `PLAN.md` and the earlier commit history are there. Report Python version, free disk, RAM, and whether physionet.org and physionet-open.s3.amazonaws.com are reachable. **Check:** Python 3.12, at least 12 GB free. **STOP**
- **0.3** Create a venv; `pip install -r phase2/requirements.txt`. **Check:** versions match the file.
- **0.4** In `phase2/`: `python -m pytest -q tests`. **Check:** 11 passed.
- **0.5** Create `PROGRESS.md` (step, date, commit, check result, open questions). Read it first in every new session.

### Phase 1: data

- **1.1** In `phase2/`: `python -m p2.cgmacros download`, then `python -m p2.cgmacros build`. **Check:** no checksum errors; table loads through `p2.datasets.cgmacros()`.
- **1.2** In `phase1/`: `python -m src.data.big_ideas download --parts 8`, then `process --workers 4` (about 5 GB). **Check:** `p2.datasets.bigideas()` loads. If it cannot be done, ask Abdul; do not drop it silently.
- **1.3** Report only counts: people and eligible people per dataset and target. **Check:** CGMacros eligible GLU 36, MEAN24 42, SD24 42. **STOP**
- Do **not** run `phase1/run_all`, the Stanford download, or `p2.personalise`.

### Phase 2: protocol, before any new result

- **2.1** Write `RELATED_WORK.md`. Search: calibration timing or scheduling for personalised glucose estimation; intermittent CGM for personalisation; recalibration frequency of wearable glucose models. Start from Yao et al., *Nature Communications* 17, 11211 (2026), doi:10.1038/s41467-026-74531-w, and the Phase 2 paper's references. For each entry: link, what they did, data, split type, and "full text" or "abstract only". **Check:** every link opens. **STOP** (if someone already answered our question, Abdul decides what changes.)
- **2.2** Write `PROTOCOL.md` copying section 2 exactly, plus limitations. Commit on `phase3`, tag `protocol-v1`, push the branch and tag. **STOP**

### Phase 3: code, one module at a time

- **3.1** Add `!phase3/results/*.log` to `.gitignore`. Then `schedules.py`: visit numbering, eligibility, schedule table, leave-one-person-out prediction. Output columns: `dataset, target, k, schedule, subject, visit, y, pred`. Run it for `early` only.
- **3.2 Regression test.** `early` predictions must equal the `Shrunk mean` column of `phase2/results/tables/{dataset}_predictions.csv` for CGMacros k=1,2,3,5 (k=5 = visits 1 to 5) and BIG IDEAs k=1,2, matched on target, subject, visit date; absolute difference ≤ 1e-6. **If this fails, stop.** **STOP**
- **3.3** `weighting.py` as specified. **Check:** `h = infinity` gives exactly the unweighted k=5 predictions.
- **3.4** `tests/test_p3.py` on synthetic data: (a) schedules pick the stated visits; (b) test days identical across schedules; (c) changing a held-out person's test values changes none of their predictions or their `h`; (d) changing one of their calibration values does change predictions; (e) `n_eff = k` for equal weights and lies between 1 and k; (f) `h` selection never reads the held-out person; (g) a simulated drifting person gives lower error for `late` than `early` over many draws. **Check:** all new tests and the old 11 pass. **STOP**
- **3.5** `evaluate.py`: metrics, bootstrap, Wilcoxon, Holm, win rule. Reuse `holm` and `_boot_indices` from `p2.personalise`. **Check:** unit test on a hand-made example.

### Phase 4: the run

- **4.1** Run once. Save all CSVs and `run.log`. **Check:** same n_test for all schedules within a dataset and target; a second run gives identical files.
- **4.2** Summarise H1 to H4 in a table with difference, interval, Holm P, verdict. No interpretation yet. **STOP**
- Any analysis added after this point goes in a section titled "Post-hoc".

### Phase 5: outputs

- **5.1** `figures.py`: (i) schedule diagram; (ii) RMSE by schedule and k, per target, with intervals; (iii) H1 and H2 differences with a zero line.
- **5.2** `phase3/README.md`: question, design, results, limitations, exact commands.
- **5.3** `export_demo.py` + `demo/index.html`: one self-contained file, no external libraries, no network calls. Controls: dataset, target, k. Shows which days each schedule uses and its RMSE with interval, the verdict, and "exploratory" for BIG IDEAs. **Aggregate numbers only, no per-person rows.** Works at 360 px width. **STOP**
- **5.4** A report of at most 4 pages (`phase3/report/main.tex`, IEEEtran). Say "report" or "preprint", not "published paper".

### Phase 6: release preparation

- **6.1** Add a Phase 3 row and a short section to the root README: "Phase 3: calibration scheduling study, by Abdul Samad, extending the team project."
- **6.2** State that MIT covers code only; files derived from CGMacros follow CC BY-NC-SA 4.0 and BIG IDEAs follows ODC-By 1.0.
- **6.3** Only if Abdul confirms Ahmed agrees and it was not already fixed on `main`: fix "Abdul Sammad" to "Abdul Samad" in README, LICENSE and paper sources, in its own commit.
- **6.4** Fresh clone, follow the README, reproduce the CSVs. **Check:** identical. Scan history for secrets and data files. **STOP**
- **6.5** Open a pull request from `phase3` to `main`, summarising the work and results. Do not merge. **STOP** Ahmed reviews and merges. DOI and portfolio page come after.

## 5. Report format after every step

```
Step: x.y   Status: done / blocked
Changed: files
Check: command and real output (last lines)
Commit: hash
Question for Abdul: (or "none")
```
