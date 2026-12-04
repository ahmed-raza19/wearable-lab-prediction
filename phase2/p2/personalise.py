"""Phase 2 - few-day personalisation of wearable glucose models.

Setting. A person wears a glucose monitor (CGM) for the first k study days to calibrate. After that only the
wristband is worn, and we predict that person's daily glucose targets (fasting glucose, 24-h mean, 24-h SD) for
the remaining days. k = 0 is the base paper's setting: a population model that has never seen the person.

Every k is scored on the same test days (each person's 4th visit of that target onwards), so the numbers for
different k are directly comparable. Nothing from a person's test days is ever used for training or calibration.

Models
  Population RF            the base paper's model: random forest on the 153 features, trained on other people only
  Population RF + offset   the same forest, shifted by its mean error on the person's k calibration days
  Mixed effects            the paper's personalised model type: wRHR + wRTemp with a random intercept per person,
                           fit on other people's visits plus the person's k calibration days
  Personal mean            mean of the target over the k calibration days
  Personal mean + W        personal mean plus a wearable deviation model (see below)
  Shrunk mean              personal mean pulled towards the population mean by an empirical-Bayes weight
                           w = k*tau2 / (k*tau2 + sigma2), with tau2 and sigma2 estimated on other people
  Shrunk mean + W          proposed model: shrunk baseline plus the wearable deviation model

Wearable deviation model (W). A random forest trained on other people that maps the change of the 153 features
from the person's own calibration average (x - mean of x over calibration days) to the change of the target from
the person's calibration average (y - mean of y over calibration days). Training people are processed with the
same k, so training and test use the same kind of noisy baseline.

Uncertainty: 1,000 bootstrap resamples of people (cluster bootstrap). Paired Wilcoxon tests on per-person MSE.
Grouped permutation importance (per signal) of the proposed model is computed on held-out predictions.

Usage (from the phase2 folder):  python -m p2.personalise [--n-boot 1000]
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon

from . import TABLES
from src.bigideas_dataset import build_table  # noqa: E402  (phase1 package, added to sys.path in p2/__init__)
from src.evaluation import make_model, r_statistic  # noqa: E402
from src.features import FEATURES_153  # noqa: E402

SEED = 42
TARGETS = ["GLU", "MEAN24", "SD24"]          # HbA1c has one value per person, so it cannot be personalised
K_VALUES = [1, 2, 3]
TEST_FROM = 3                                # 0-based visit index: test days are each person's 4th visit onwards
MODELS = ["Population RF", "Population RF + offset", "Mixed effects", "Personal mean", "Personal mean + W",
          "Shrunk mean", "Shrunk mean + W"]
PROPOSED = "Shrunk mean + W"
# Pre-planned comparisons, one per research question: (question, model A, model B). Negative delta = A better.
COMPARISONS = [
    ("RQ1 calibration vs population", "Personal mean", "Population RF"),
    ("RQ2 shrinkage", "Shrunk mean", "Personal mean"),
    ("RQ3 wearables on personal mean", "Personal mean + W", "Personal mean"),
    ("RQ3 wearables on shrunk mean", "Shrunk mean + W", "Shrunk mean"),
    ("vs paper-style mixed model", "Shrunk mean", "Mixed effects"),
]
SIGNALS = {"hr": "Heart rate", "st": "Steps", "gsr": "EDA", "sk": "Skin temperature", "rhr": "Resting HR"}
MIXED_COLS = ["rhr_mean", "wRTemp_mean"]


def signal_of(feature: str) -> str:
    """Signal token of a feature name such as 'night_highAct_hr_median' -> 'hr'."""
    tokens = feature.split("_")
    return tokens[-2]


GROUPS = {s: [i for i, f in enumerate(FEATURES_153) if signal_of(f) == s] for s in SIGNALS}
assert sum(len(v) for v in GROUPS.values()) == len(FEATURES_153)


# --------------------------------------------------------------------------------------------- building blocks
def feature_means(cal: pd.DataFrame) -> np.ndarray:
    """Per-feature mean over the calibration days. A feature that is undefined on every calibration day (e.g.
    kurtosis of very few minutes) stays NaN; the forest's median imputer handles it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice" for such features
        return np.nanmean(cal[FEATURES_153].to_numpy(float), axis=0)


def variance_components(d: pd.DataFrame, target: str) -> tuple[float, float, float]:
    """One-way random-effects estimates from training people: population mean, between-person variance tau2
    and within-person (day-to-day) variance sigma2."""
    g = d.groupby("subject")[target]
    n, means = g.count(), g.mean()
    n = n[n > 0]
    sigma2 = float(((d[target] - g.transform("mean")) ** 2).sum() / max(len(d) - len(n), 1))
    tau2 = float(max(means.var(ddof=1) - np.mean(sigma2 / n), 0.0))
    return float(means.mean()), tau2, sigma2


def deviation_set(d: pd.DataFrame, target: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Training rows for the wearable deviation model: for every person, visits after their first k, expressed as
    differences from the mean of their first k visits."""
    xs, ys = [], []
    for _, p in d.groupby("subject"):
        if len(p) <= k:
            continue
        cal, rest = p.iloc[:k], p.iloc[k:]
        X = rest[FEATURES_153].to_numpy(float) - feature_means(cal)
        xs.append(X)
        ys.append(rest[target].to_numpy(float) - cal[target].mean())
    return np.vstack(xs), np.concatenate(ys)


def mixed_effects_predict(train: pd.DataFrame, cal_p: pd.DataFrame, test_p: pd.DataFrame, target: str,
                          person: str, fallback: np.ndarray) -> np.ndarray:
    md = pd.concat([train, cal_p])[["subject", target] + MIXED_COLS].dropna().rename(columns={target: "y"})
    mu, sd = md[MIXED_COLS].mean(), md[MIXED_COLS].std()
    md[MIXED_COLS] = (md[MIXED_COLS] - mu) / sd
    xs = ((test_p[MIXED_COLS] - mu) / sd).fillna(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("y ~ rhr_mean + wRTemp_mean", md, groups=md["subject"]).fit(method="lbfgs")
            fe = fit.fe_params
            re_p = fit.random_effects.get(person, pd.Series([0.0])).iloc[0]
            pred = fe["Intercept"] + fe["rhr_mean"] * xs["rhr_mean"] + fe["wRTemp_mean"] * xs["wRTemp_mean"] + re_p
            pred = pred.to_numpy(float)
            return np.where(np.isfinite(pred), pred, fallback)
        except Exception:
            return fallback


# ------------------------------------------------------------------------------------------------- experiment
def run_target(table: pd.DataFrame, target: str, mode: str = "fixed") -> tuple[list[dict], list[dict]]:
    """mode 'fixed': every k is tested on each person's 4th visit onwards (main analysis).
    mode 'after_k': every k is tested on all visits after the k calibration visits (robustness check; the test
    days and people then differ between values of k)."""
    d = table.dropna(subset=[target]).sort_values(["subject", "visit"]).reset_index(drop=True)
    d["idx"] = d.groupby("subject").cumcount()
    first_test = TEST_FROM if mode == "fixed" else min(K_VALUES)
    people = sorted(d.loc[d["idx"] >= first_test, "subject"].unique())
    rows, held_out = [], []
    for p in people:
        own = d[d["subject"] == p]
        others = d[d["subject"] != p]
        pop_rf = make_model("rf", seed=SEED, n_jobs=-1).fit(others[FEATURES_153].to_numpy(float), others[target])
        mu, tau2, sigma2 = variance_components(others, target)
        for k in K_VALUES:
            test_p = own[own["idx"] >= (TEST_FROM if mode == "fixed" else k)]
            if test_p.empty:
                continue
            Xt = test_p[FEATURES_153].to_numpy(float)
            rf_test = pop_rf.predict(Xt)
            cal_p = own[own["idx"] < k]
            ybar = cal_p[target].mean()
            w = k * tau2 / (k * tau2 + sigma2) if (k * tau2 + sigma2) > 0 else 0.0
            shrunk = mu + w * (ybar - mu)
            offset = float(np.mean(cal_p[target].to_numpy() - pop_rf.predict(cal_p[FEATURES_153].to_numpy(float))))
            Xd_tr, yd_tr = deviation_set(others, target, k)
            dev_rf = make_model("rf", seed=SEED, n_jobs=-1).fit(Xd_tr, yd_tr)
            dx = Xt - feature_means(cal_p)
            dev = dev_rf.predict(dx)
            preds = {
                "Population RF": rf_test,
                "Population RF + offset": rf_test + offset,
                "Mixed effects": mixed_effects_predict(others, cal_p, test_p, target, p, np.full(len(test_p), ybar)),
                "Personal mean": np.full(len(test_p), ybar),
                "Personal mean + W": ybar + dev,
                "Shrunk mean": np.full(len(test_p), shrunk),
                "Shrunk mean + W": shrunk + dev,
            }
            for j, (_, r) in enumerate(test_p.iterrows()):
                rows.append({"target": target, "k": k, "subject": p, "visit": r["visit"], "y": r[target],
                             "null": others[target].mean(), "shrink_weight": w,
                             **{m: float(preds[m][j]) for m in MODELS}})
            if mode == "fixed" and k == max(K_VALUES):
                held_out.append({"subject": p, "model": dev_rf, "dx": dx, "base": shrunk,
                                 "y": test_p[target].to_numpy(float)})
        print(f"  [{mode}] {target} person {p}: shrink weight k=1..3 = "
              f"{', '.join(f'{k * tau2 / (k * tau2 + sigma2):.2f}' for k in K_VALUES)}", flush=True)
    return rows, held_out


def grouped_importance(target: str, held_out: list[dict], repeats: int, rng: np.random.Generator) -> list[dict]:
    """Increase in RMSE of the proposed model when one signal's deviation features are shuffled across all
    held-out days (each day is still predicted by the model that never saw its person)."""
    dx = np.vstack([h["dx"] for h in held_out])
    owner = np.concatenate([[i] * len(h["dx"]) for i, h in enumerate(held_out)])
    base = np.concatenate([[h["base"]] * len(h["dx"]) for h in held_out])
    y = np.concatenate([h["y"] for h in held_out])

    def rmse(X):
        pred = base.copy()
        for i, h in enumerate(held_out):
            m = owner == i
            pred[m] += h["model"].predict(X[m])
        return float(np.sqrt(np.mean((y - pred) ** 2)))

    ref = rmse(dx)
    out = []
    for s, cols in GROUPS.items():
        inc = []
        for _ in range(repeats):
            Xp = dx.copy()
            Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]
            inc.append(rmse(Xp) - ref)
        out.append({"target": target, "signal": SIGNALS[s], "n_features": len(cols), "rmse_ref": ref,
                    "rmse_increase_mean": float(np.mean(inc)), "rmse_increase_sd": float(np.std(inc, ddof=1))})
    return out


# ------------------------------------------------------------------------------------------------- evaluation
def summarise(pr: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tests = [], []
    for (target, k), d in pr.groupby(["target", "k"]):
        people = d["subject"].unique()
        pos = {p: np.flatnonzero(d["subject"].to_numpy() == p) for p in people}
        y, null = d["y"].to_numpy(float), d["null"].to_numpy(float)
        boot_idx = [np.concatenate([pos[p] for p in rng.choice(people, len(people), replace=True)])
                    for _ in range(n_boot)]
        for m in MODELS:
            pred = d[m].to_numpy(float)
            err = y - pred
            r = r_statistic(y, pred, null)
            rb = [r_statistic(y[b], pred[b], null[b]) for b in boot_idx]
            eb = [np.sqrt(np.mean(err[b] ** 2)) for b in boot_idx]
            rows.append({"target": target, "k": k, "model": m, "n_test": len(d), "n_people": len(people),
                         "R": r, "R_ci_low": np.percentile(rb, 2.5), "R_ci_high": np.percentile(rb, 97.5),
                         "RMSE": float(np.sqrt(np.mean(err ** 2))), "RMSE_ci_low": np.percentile(eb, 2.5),
                         "RMSE_ci_high": np.percentile(eb, 97.5), "MAE": float(np.mean(np.abs(err)))})
        mse = d.assign(**{m: (d["y"] - d[m]) ** 2 for m in MODELS}).groupby("subject")[MODELS].mean()
        for question, a, b in COMPARISONS:
            diff = mse[a] - mse[b]
            p = wilcoxon(mse[a], mse[b]).pvalue if np.any(diff != 0) else 1.0
            ea, eb_ = y - d[a].to_numpy(float), y - d[b].to_numpy(float)
            delta = [np.sqrt(np.mean(ea[i] ** 2)) - np.sqrt(np.mean(eb_[i] ** 2)) for i in boot_idx]
            tests.append({"target": target, "k": k, "question": question, "model_a": a, "model_b": b,
                          "n_people": len(mse), "a_better_in": int((diff < 0).sum()),
                          "delta_RMSE": float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb_ ** 2))),
                          "delta_ci_low": float(np.percentile(delta, 2.5)),
                          "delta_ci_high": float(np.percentile(delta, 97.5)), "p_value": float(p)})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main(n_boot: int, summary_only: bool) -> None:
    rng = np.random.default_rng(SEED)
    if summary_only:  # re-score saved predictions without refitting any model
        pr = pd.read_csv(TABLES / "p2_predictions.csv", dtype={"subject": str})
        ps = pd.read_csv(TABLES / "p2_sensitivity_predictions.csv", dtype={"subject": str})
    else:
        table = build_table(hours=24)
        all_rows, sens_rows, imp = [], [], []
        for target in TARGETS:
            rows, held_out = run_target(table, target, mode="fixed")
            all_rows += rows
            imp += grouped_importance(target, held_out, repeats=30, rng=rng)
            sens_rows += run_target(table, target, mode="after_k")[0]
        pr, ps = pd.DataFrame(all_rows), pd.DataFrame(sens_rows)
        pr.to_csv(TABLES / "p2_predictions.csv", index=False)
        ps.to_csv(TABLES / "p2_sensitivity_predictions.csv", index=False)
        pd.DataFrame(imp).to_csv(TABLES / "p2_importance.csv", index=False)
    pd.set_option("display.width", 220)
    for name, frame in [("", pr), ("_sensitivity", ps)]:
        res, tests = summarise(frame, n_boot, np.random.default_rng(SEED + 1))
        res.to_csv(TABLES / f"p2{name}_results.csv", index=False)
        tests.to_csv(TABLES / f"p2{name}_comparisons.csv", index=False)
        print(f"== {name or 'main'}")
        print(res.round(3).to_string(index=False))
        print(tests.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--summary-only", action="store_true", help="re-score saved predictions (no model fitting)")
    a = ap.parse_args()
    main(a.n_boot, a.summary_only)
