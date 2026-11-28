"""E4 - Personalised versus population models (paper Fig. 5a, Methods "Personalized models").

The paper builds personalised models on the private Stanford EHR cohort (patients with > 50 visits) and holds
out each patient's last observation. Here the idea is reproduced on BIG IDEAs: every visit that has at least two
earlier visits of the same participant is predicted from
  (i)  population RF: 153 wVS features, trained on the *other* participants only (no personal history);
  (ii) personal mean: mean of the participant's earlier values of the target;
  (iii) personal mean + wVS linear: the personal mean plus a pooled linear model of wRHR and wRTemp for the
        deviation from each person's mean (paper: "cVS + personal mean");
  (iv) personal RF: RF on the 153 features plus the participant identifier as a categorical feature
        (paper: "we included the personal identifier as a categorical feature");
  (v)  mixed-effects model: wRHR + wRTemp with a random intercept and random wRHR slope per participant
        (paper: lme4 "personal mean + personal slope").
Models (ii)-(v) are trained on all other participants plus the participant's own *earlier* visits only, so no
future information is used. R uses the training-set mean as the null model, as everywhere else.
Confidence intervals: 1000 bootstrap resamples of the held-out predictions (models are not refit here).

Usage: python -m src.experiments.e4_personalized
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression

from .. import plotstyle
from ..bigideas_dataset import build_table
from ..config import FIGURES, N_BOOTSTRAP, SEED, TABLES
from ..evaluation import make_model, r_statistic
from ..features import FEATURES_153

TARGETS_P = ["GLU", "MEAN24", "SD24"]  # A1C is a single value per person, so it cannot be personalised
MIN_OWN_HISTORY = 2
MODELS = ["Population RF", "Personal mean", "Personal mean + wVS linear", "Personal RF (ID feature)",
          "Mixed effects (wRHR + wRTemp)"]


def _loo_personal_mean(d: pd.DataFrame, target: str) -> pd.Series:
    s = d.groupby("subject")[target]
    tot, cnt = s.transform("sum"), s.transform("count")
    return (tot - d[target]) / (cnt - 1)


def predict_one(d: pd.DataFrame, i: int, target: str) -> dict:
    row = d.loc[i]
    p, v = row["subject"], row["visit"]
    others = d[d["subject"] != p]
    own_prior = d[(d["subject"] == p) & (d["visit"] < v)]
    train = pd.concat([others, own_prior])
    out = {"subject": p, "visit": v, "y": row[target], "null": train[target].mean()}

    # (i) population RF: other participants only
    rf = make_model("rf", seed=SEED, n_jobs=-1).fit(others[FEATURES_153], others[target])
    out["Population RF"] = rf.predict(row[FEATURES_153].to_frame().T.astype(float))[0]
    # (ii) personal mean
    pm = own_prior[target].mean()
    out["Personal mean"] = pm
    # (iii) personal mean + pooled linear model of the deviation from the personal mean
    tr = train.copy()
    tr["pm"] = np.where(tr["subject"] == p, pm, _loo_personal_mean(others, target).reindex(tr.index))
    cols = ["rhr_mean", "wRTemp_mean"]
    ok = tr[cols + ["pm"]].notna().all(axis=1)
    lin = LinearRegression().fit(tr.loc[ok, cols], (tr[target] - tr["pm"])[ok])
    x = row[cols].astype(float).to_frame().T
    out["Personal mean + wVS linear"] = pm + (lin.predict(x)[0] if x.notna().all(axis=None) else 0.0)
    # (iv) personal RF with one-hot participant ID
    ids = sorted(d["subject"].unique())
    def with_id(frame):
        oh = pd.get_dummies(frame["subject"]).reindex(columns=ids, fill_value=0).astype(float)
        return pd.concat([frame[FEATURES_153].astype(float), oh.add_prefix("id_")], axis=1)
    prf = make_model("rf", seed=SEED, n_jobs=-1).fit(with_id(train), train[target])
    out["Personal RF (ID feature)"] = prf.predict(with_id(row.to_frame().T))[0]
    # (v) mixed effects: random intercept + random wRHR slope per participant
    md = train[["subject", target] + cols].dropna().rename(columns={target: "y"})
    md[cols] = (md[cols] - md[cols].mean()) / md[cols].std()
    xs = (row[cols].astype(float) - train[cols].mean()) / train[cols].std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("y ~ rhr_mean + wRTemp_mean", md, groups=md["subject"],
                              re_formula="~rhr_mean").fit(method="lbfgs")
            fe = fit.fe_params
            re = fit.random_effects.get(p, pd.Series({"Group": 0.0, "rhr_mean": 0.0}))
            pred = fe["Intercept"] + fe["rhr_mean"] * xs["rhr_mean"] + fe["wRTemp_mean"] * xs["wRTemp_mean"]
            pred += re.iloc[0] + (re.get("rhr_mean", 0.0) * xs["rhr_mean"])
            out["Mixed effects (wRHR + wRTemp)"] = pred if np.isfinite(pred) else pm
        except Exception:
            out["Mixed effects (wRHR + wRTemp)"] = pm
    return out


def run() -> None:
    table = build_table(hours=24)
    preds = []
    for target in TARGETS_P:
        d = table.dropna(subset=[target]).sort_values(["subject", "visit"]).reset_index(drop=True)
        d["k"] = d.groupby("subject").cumcount()
        test_idx = d.index[d["k"] >= MIN_OWN_HISTORY]
        print(f"{target}: {len(test_idx)} test visits from {d.loc[test_idx, 'subject'].nunique()} participants",
              flush=True)
        for i in test_idx:
            preds.append({"target": target, **predict_one(d, i, target)})
    pr = pd.DataFrame(preds)
    pr.to_csv(TABLES / "e4_predictions.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows, tests = [], []
    for target, d in pr.groupby("target"):
        idx = np.arange(len(d))
        boots = [rng.integers(0, len(d), len(d)) for _ in range(N_BOOTSTRAP)]
        for m in MODELS:
            r = r_statistic(d["y"], d[m], d["null"])
            rb = np.array([r_statistic(d["y"].to_numpy()[b], d[m].to_numpy()[b], d["null"].to_numpy()[b])
                           for b in boots])
            rows.append({"target": target, "model": m, "R": r, "boot_mean": rb.mean(), "boot_sd": rb.std(ddof=1),
                         "ci_low": np.percentile(rb, 2.5), "ci_high": np.percentile(rb, 97.5),
                         "pct_var_explained": r ** 2 * 100, "n_test": len(idx),
                         "n_people": d["subject"].nunique()})
        # personalised vs population, paired on per-person MSE
        se = d.assign(**{m: (d["y"] - d[m]) ** 2 for m in MODELS}).groupby("subject")[MODELS].mean()
        for m in MODELS[1:]:
            stat, p = wilcoxon(se[m], se["Population RF"])
            tests.append({"target": target, "comparison": f"{m} vs Population RF", "n_people": len(se),
                          "better_in": int((se[m] < se["Population RF"]).sum()), "W": stat, "p_value": p})
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e4_personalized.csv", index=False)
    pd.DataFrame(tests).to_csv(TABLES / "e4_wilcoxon.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    plot(res)


def plot(res: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    titles = {"GLU": "Fasting glucose", "MEAN24": "Mean glucose 24 h", "SD24": "Glucose SD 24 h"}
    fig, axes = plt.subplots(1, len(TARGETS_P), figsize=(7.4, 2.6), sharey=True)
    for ax, t in zip(axes, TARGETS_P):
        d = res[res["target"] == t].set_index("model").loc[MODELS]
        y = np.arange(len(MODELS))[::-1]
        for yy, (m, r) in zip(y, d.iterrows()):
            c = plotstyle.SERIES[1] if m == "Population RF" else plotstyle.SERIES[0]
            ax.errorbar(r["R"], yy, xerr=[[max(r["R"] - r["ci_low"], 0)], [max(r["ci_high"] - r["R"], 0)]],
                        fmt="o", color=c, ms=5, elinewidth=1.2)
        ax.set_title(titles[t])
        ax.set_xlim(-0.02, 1)
        ax.set_xlabel("R (95% bootstrap CI)")
    axes[0].set_yticks(np.arange(len(MODELS))[::-1])
    axes[0].set_yticklabels(MODELS, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "e4_personalized.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
