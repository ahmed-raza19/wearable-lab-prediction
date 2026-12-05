"""Phase 2 - few-day personal calibration of daily glucose prediction from a wristband.

Setting. A person wears a glucose monitor (CGM) for the first k study days to calibrate. After that only the
wristband (and, optionally, a food log) is available, and we predict that person's daily glucose targets for the
remaining days: fasting glucose (GLU), and the mean (MEAN24) and SD (SD24) of CGM glucose over the 24 hours before
each 07:00 visit. k = 0 is the base paper's setting: a population model that has never seen the person.

Designs
  fixed    every k is scored on the same test visits (each person's visits from ``test_from`` on), so results for
           different k are directly comparable (main analysis)
  after_k  every k is scored on all visits after its k calibration visits (robustness check; also used for drift)
Nothing from a person's test visits is used for training, calibration or tuning.

Models (W = wearable features, D = diet features; anything learned from data is learned on the other people)
  Population RF            base paper: random forest on the raw wearable features
  Population RF + offset   the same forest shifted by its mean error on the person's calibration days
  HbA1c regression         no CGM at all: the person's level predicted from one HbA1c lab value (a line fitted
                           through the training people's mean target against their HbA1c)
  Mixed effects            base paper's personalised model type: linear mixed model with a random intercept
  MERF                     mixed-effects random forest (Hajjem et al. 2014); the new person's intercept is the BLUP
                           from their calibration days
  Personal mean            mean of the target over the k calibration days
  Shrunk mean              empirical-Bayes shrinkage of the personal mean: mu + w_k (ybar_k - mu),
                           w_k = k tau2 / (k tau2 + sigma2)
  Shrunk to HbA1c          the shrunk mean with the HbA1c prediction as the prior mean, and tau2 the between-person
                           variance that HbA1c leaves unexplained
  ... + W / + D / + W+D    plus a random forest trained on within-person changes (features and target minus their
                           calibration-day means) of the wearable features, the diet features, or both

Statistics: 1,000 bootstrap resamples of people; paired Wilcoxon tests on per-person MSE for planned comparisons,
with Holm's correction within each planned comparison and dataset; grouped permutation importance on held-out days; drift as
the within-person change in error from 1-2 to 5+ days after calibration.

Usage (from the phase2 folder):
  python -m p2.personalise --datasets bigideas cgmacros --n-boot 1000
  python -m p2.personalise --summary-only          # re-score saved predictions without fitting any model
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import TABLES
from .datasets import LOADERS, Dataset
from .models import (MERF, SEED, covariate_prior, deviation_set, feature_means, mixed_effects_predict,
                     shrink_weight, variance_components)
from src.evaluation import make_model, r_statistic  # noqa: E402  (phase1 package)

MODELS = ["Population RF", "Population RF + offset", "HbA1c regression", "Mixed effects", "MERF", "Personal mean",
          "Personal mean + W", "Shrunk mean", "Shrunk to HbA1c", "Shrunk mean + W", "Shrunk mean + D",
          "Shrunk mean + W+D"]
# Planned comparisons (question, model A, model B); a negative RMSE difference means A is better.
COMPARISONS = [
    ("RQ1 calibration vs population", "Personal mean", "Population RF"),
    ("RQ2 shrinkage", "Shrunk mean", "Personal mean"),
    ("RQ3 wearables on personal mean", "Personal mean + W", "Personal mean"),
    ("RQ3 wearables on shrunk mean", "Shrunk mean + W", "Shrunk mean"),
    ("RQ4 diet on shrunk mean", "Shrunk mean + D", "Shrunk mean"),
    ("RQ4 wearables on top of diet", "Shrunk mean + W+D", "Shrunk mean + D"),
    ("vs paper-style mixed model", "Shrunk mean", "Mixed effects"),
    ("vs MERF", "Shrunk mean", "MERF"),
    ("RQ5 calibration vs HbA1c", "Shrunk mean", "HbA1c regression"),
    ("RQ5 HbA1c prior", "Shrunk to HbA1c", "Shrunk mean"),
]
DRIFT_MODELS = ["Population RF", "Personal mean", "Shrunk mean", "Shrunk to HbA1c", "Shrunk mean + D", "MERF"]
DRIFT_BINS = [(1, 2, "1-2 days"), (3, 4, "3-4 days"), (5, 99, "5+ days")]


# ------------------------------------------------------------------------------------------------- experiment
def run_target(ds: Dataset, target: str, mode: str = "fixed") -> tuple[list[dict], dict[str, list[dict]]]:
    d = ds.table.dropna(subset=[target]).sort_values(["subject", "visit"]).reset_index(drop=True)
    d["idx"] = d.groupby("subject").cumcount()
    first_test = ds.test_from if mode == "fixed" else min(ds.k_values)
    people = sorted(d.loc[d["idx"] >= first_test, "subject"].unique())
    W, D = ds.wearable, ds.diet
    rows, held = [], {"W": [], "W+D": []}
    for p in people:
        own, others = d[d["subject"] == p], d[d["subject"] != p]
        pop_rf = make_model("rf", seed=SEED, n_jobs=-1).fit(others[W].to_numpy(float), others[target])
        merf = MERF(seed=SEED).fit(others[W].to_numpy(float), others[target].to_numpy(float),
                                   others["subject"].to_numpy())
        mu, tau2, sigma2 = variance_components(others, target)
        a0, a1, tau2_a, sigma2_a = covariate_prior(others, target, ds.a1c)
        prior_a = a0 + a1 * float(own[ds.a1c].iloc[0])
        null = float(others[target].mean())
        for k in ds.k_values:
            test_p = own[own["idx"] >= (ds.test_from if mode == "fixed" else k)]
            cal_p = own[own["idx"] < k]
            if test_p.empty or len(cal_p) < k:
                continue
            Xt = test_p[W].to_numpy(float)
            rf_test = pop_rf.predict(Xt)
            ybar = float(cal_p[target].mean())
            w = shrink_weight(k, tau2, sigma2)
            shrunk = mu + w * (ybar - mu)
            w_a = shrink_weight(k, tau2_a, sigma2_a)
            offset = float(np.mean(cal_p[target].to_numpy() - pop_rf.predict(cal_p[W].to_numpy(float))))
            dev, models = {}, {}
            for tag, cols in (("W", W), ("D", D), ("W+D", W + D)):
                Xd, yd = deviation_set(others, target, k, cols)
                models[tag] = make_model("rf", seed=SEED, n_jobs=-1).fit(Xd, yd)
                dx = test_p[cols].to_numpy(float) - feature_means(cal_p, cols)
                dev[tag] = (models[tag].predict(dx), dx)
            preds = {
                "Population RF": rf_test,
                "Population RF + offset": rf_test + offset,
                "HbA1c regression": np.full(len(test_p), prior_a),
                "Mixed effects": mixed_effects_predict(others, cal_p, test_p, target, p, ds.mixed_covariates,
                                                       np.full(len(test_p), ybar)),
                "MERF": merf.predict_new(cal_p[W].to_numpy(float), cal_p[target].to_numpy(float), Xt),
                "Personal mean": np.full(len(test_p), ybar),
                "Personal mean + W": ybar + dev["W"][0],
                "Shrunk mean": np.full(len(test_p), shrunk),
                "Shrunk to HbA1c": np.full(len(test_p), prior_a + w_a * (ybar - prior_a)),
                "Shrunk mean + W": shrunk + dev["W"][0],
                "Shrunk mean + D": shrunk + dev["D"][0],
                "Shrunk mean + W+D": shrunk + dev["W+D"][0],
            }
            last_cal = cal_p["visit"].max()
            for j, (_, r) in enumerate(test_p.iterrows()):
                rows.append({"dataset": ds.name, "target": target, "k": k, "subject": p, "visit": r["visit"],
                             "days_after": int(round((r["visit"] - last_cal) / pd.Timedelta(days=1))),
                             "y": r[target], "null": null, "shrink_weight": w, "shrink_weight_a1c": w_a,
                             **{m: float(preds[m][j]) for m in MODELS}})
            if mode == "fixed" and k == max(ds.k_values):
                for tag in held:
                    held[tag].append({"model": models[tag], "dx": dev[tag][1], "base": shrunk,
                                      "y": test_p[target].to_numpy(float)})
        print(f"  [{ds.name} {mode}] {target} person {p}: shrink weights "
              f"{', '.join(f'{shrink_weight(k, tau2, sigma2):.2f}' for k in ds.k_values)}; with HbA1c prior "
              f"{', '.join(f'{shrink_weight(k, tau2_a, sigma2_a):.2f}' for k in ds.k_values)}", flush=True)
    return rows, held


def grouped_importance(ds: Dataset, target: str, tag: str, held: list[dict], repeats: int,
                       rng: np.random.Generator) -> list[dict]:
    """Rise in RMSE of 'shrunk mean + deviation model' when one signal's deviation features are shuffled across
    all held-out days. Every day is still predicted by the model that never saw its person."""
    cols = ds.wearable if tag == "W" else ds.wearable + ds.diet
    dx = np.vstack([h["dx"] for h in held])
    owner = np.concatenate([[i] * len(h["dx"]) for i, h in enumerate(held)])
    base = np.concatenate([[h["base"]] * len(h["dx"]) for h in held])
    y = np.concatenate([h["y"] for h in held])

    def rmse(X):
        pred = base.copy()
        for i, h in enumerate(held):
            m = owner == i
            pred[m] += h["model"].predict(X[m])
        return float(np.sqrt(np.mean((y - pred) ** 2)))

    ref = rmse(dx)
    out = []
    for group, idx in ds.groups(cols).items():
        inc = []
        for _ in range(repeats):
            Xp = dx.copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
            inc.append(rmse(Xp) - ref)
        out.append({"dataset": ds.name, "target": target, "model": f"Shrunk mean + {tag}", "signal": group,
                    "n_features": len(idx), "rmse_ref": ref, "rmse_increase_mean": float(np.mean(inc)),
                    "rmse_increase_sd": float(np.std(inc, ddof=1))})
    return out


# ------------------------------------------------------------------------------------------------- evaluation
def _boot_indices(subjects: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[np.ndarray]:
    people = pd.unique(subjects)
    pos = {p: np.flatnonzero(subjects == p) for p in people}
    return [np.concatenate([pos[p] for p in rng.choice(people, len(people), replace=True)]) for _ in range(n_boot)]


def holm(p: pd.Series) -> pd.Series:
    """Holm's step-down adjustment of a family of P values."""
    order = np.argsort(p.to_numpy())
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p.iloc[i]))
        adj[i] = running
    return pd.Series(adj, index=p.index)


def summarise(pr: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows, tests = [], []
    for (dataset, target, k), d in pr.groupby(["dataset", "target", "k"], sort=False):
        subj = d["subject"].to_numpy()
        y, null = d["y"].to_numpy(float), d["null"].to_numpy(float)
        boot = _boot_indices(subj, n_boot, rng)
        for m in MODELS:
            pred = d[m].to_numpy(float)
            err = y - pred
            rb = [r_statistic(y[b], pred[b], null[b]) for b in boot]
            eb = [np.sqrt(np.mean(err[b] ** 2)) for b in boot]
            rows.append({"dataset": dataset, "target": target, "k": k, "model": m, "n_test": len(d),
                         "n_people": len(pd.unique(subj)), "R": r_statistic(y, pred, null),
                         "R_ci_low": np.percentile(rb, 2.5), "R_ci_high": np.percentile(rb, 97.5),
                         "RMSE": float(np.sqrt(np.mean(err ** 2))), "RMSE_ci_low": np.percentile(eb, 2.5),
                         "RMSE_ci_high": np.percentile(eb, 97.5), "MAE": float(np.mean(np.abs(err)))})
        mse = d.assign(**{m: (d["y"] - d[m]) ** 2 for m in MODELS}).groupby("subject")[MODELS].mean()
        for question, a, b in COMPARISONS:
            diff = mse[a] - mse[b]
            p = wilcoxon(mse[a], mse[b]).pvalue if np.any(diff != 0) else 1.0
            ea, eb_ = y - d[a].to_numpy(float), y - d[b].to_numpy(float)
            delta = [np.sqrt(np.mean(ea[i] ** 2)) - np.sqrt(np.mean(eb_[i] ** 2)) for i in boot]
            tests.append({"dataset": dataset, "target": target, "k": k, "question": question, "model_a": a,
                          "model_b": b, "n_people": len(mse), "a_better_in": int((diff < 0).sum()),
                          "delta_RMSE": float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb_ ** 2))),
                          "delta_ci_low": float(np.percentile(delta, 2.5)),
                          "delta_ci_high": float(np.percentile(delta, 97.5)), "p_value": float(p)})
    res, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby(["dataset", "question"])["p_value"].transform(holm)
    return res, tests


def balanced_people(d: pd.DataFrame) -> list[str]:
    """People with test days in both the first and the last drift bin."""
    (lo1, hi1, _), (lo2, hi2, _) = DRIFT_BINS[0], DRIFT_BINS[-1]
    a = set(d.loc[d["days_after"].between(lo1, hi1), "subject"])
    b = set(d.loc[d["days_after"].between(lo2, hi2), "subject"])
    return sorted(a & b)


def drift(ps: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Error by number of days since the last calibration day (after_k design).

    Only people with test days both early (first bin) and late (last bin) are used, so every bin holds the same
    people: pooling everyone would compare the people with long records against everyone else. For each model:
    RMSE per bin, the late-minus-early change with a person-level bootstrap interval, and a paired Wilcoxon test
    of each person's late against early mean squared error."""
    rng = np.random.default_rng(seed)
    out = []
    for (dataset, target, k), d0 in ps.groupby(["dataset", "target", "k"], sort=False):
        keep = balanced_people(d0)
        if len(keep) < 3:
            continue
        d = d0[d0["subject"].isin(keep)].reset_index(drop=True)
        boot = _boot_indices(d["subject"].to_numpy(), n_boot, rng)
        y, days = d["y"].to_numpy(float), d["days_after"].to_numpy()
        masks = {lab: (days >= lo) & (days <= hi) for lo, hi, lab in DRIFT_BINS}
        first, last = masks[DRIFT_BINS[0][2]], masks[DRIFT_BINS[-1][2]]
        for m in DRIFT_MODELS:
            e2 = (y - d[m].to_numpy(float)) ** 2
            row = {"dataset": dataset, "target": target, "k": k, "model": m, "n_people": len(keep)}
            for lab, msk in masks.items():
                row[f"n {lab}"] = int(msk.sum())
                row[f"RMSE {lab}"] = float(np.sqrt(e2[msk].mean())) if msk.any() else np.nan
            diffs = [np.sqrt(e2[b][last[b]].mean()) - np.sqrt(e2[b][first[b]].mean()) for b in boot]
            row["late_minus_early"] = row[f"RMSE {DRIFT_BINS[-1][2]}"] - row[f"RMSE {DRIFT_BINS[0][2]}"]
            row["ci_low"], row["ci_high"] = np.percentile(diffs, [2.5, 97.5])
            per = d.assign(e2=e2, late=last, early=first)
            late = per[per["late"]].groupby("subject")["e2"].mean()
            early = per[per["early"]].groupby("subject")["e2"].mean()
            delta = (late - early).dropna()
            row["people_worse_late"] = int((delta > 0).sum())
            row["p_value"] = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------ main
def run_dataset(ds: Dataset, rng: np.random.Generator) -> None:
    rows, sens, imp = [], [], []
    for target in ds.targets:
        r, held = run_target(ds, target, mode="fixed")
        rows += r
        for tag, h in held.items():
            imp += grouped_importance(ds, target, tag, h, repeats=30, rng=rng)
        sens += run_target(ds, target, mode="after_k")[0]
    pd.DataFrame(rows).to_csv(TABLES / f"{ds.name}_predictions.csv", index=False)
    pd.DataFrame(sens).to_csv(TABLES / f"{ds.name}_sensitivity_predictions.csv", index=False)
    pd.DataFrame(imp).to_csv(TABLES / f"{ds.name}_importance.csv", index=False)


def score(name: str, n_boot: int) -> None:
    pr = pd.read_csv(TABLES / f"{name}_predictions.csv", dtype={"subject": str}, parse_dates=["visit"])
    ps = pd.read_csv(TABLES / f"{name}_sensitivity_predictions.csv", dtype={"subject": str}, parse_dates=["visit"])
    for suffix, frame in (("", pr), ("_sensitivity", ps)):
        res, tests = summarise(frame, n_boot, SEED + 1)
        res.to_csv(TABLES / f"{name}{suffix}_results.csv", index=False)
        tests.to_csv(TABLES / f"{name}{suffix}_comparisons.csv", index=False)
    drift(ps, n_boot, SEED + 2).to_csv(TABLES / f"{name}_drift.csv", index=False)
    res = pd.read_csv(TABLES / f"{name}_results.csv")
    print(f"== {name}: RMSE (main design)")
    print(res.pivot_table(index="model", columns=["target", "k"], values="RMSE").round(2).to_string())


def main(datasets: list[str], n_boot: int, summary_only: bool) -> None:
    pd.set_option("display.width", 220)
    for name in datasets:
        if not summary_only:
            run_dataset(LOADERS[name](), np.random.default_rng(SEED))
        score(name, n_boot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["bigideas", "cgmacros"], choices=sorted(LOADERS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--summary-only", action="store_true", help="re-score saved predictions (no model fitting)")
    a = ap.parse_args()
    main(a.datasets, a.n_boot, a.summary_only)
