"""E2 - Predicting lab-like measurements from wearable vital signs (paper Fig. 3a-c, Supplementary Table 2b).

Substitute data: BIG IDEAs (see src/bigideas_dataset.py). Features: the 153 wVS features over the 24 h before
each 07:00 visit. Evaluation: leave-one-person-out CV, R statistic, bootstrap (B configurable; the paper uses
1000), Bonferroni over the four targets.

Models (paper -> here)
* wVS random forest / Lasso (lambda.min, lambda.1se, OLS refit) on 153 features  -> same
* wVS univariate (mean wRHR or mean wRTemp), bivariate, multivariate linear      -> same
* cVS bivariate linear and random forest on clinic HR + oral temperature        -> same models on *snapshot*
  vitals (5-min HR and skin temperature right before the visit), because no clinic vitals exist here.

Usage: python -m src.experiments.e2_lab_prediction --n-boot 200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .. import plotstyle
from ..bigideas_dataset import TARGETS, build_table
from ..config import FIGURES, PAPER_REPORTED, SEED, TABLES
from ..evaluation import evaluate, lopocv, r_statistic
from ..features import FEATURES_153

MODELS = {
    # name: (kind, columns)
    "wVS RF (153 features)": ("rf", FEATURES_153),
    "wVS Lasso lambda.min + OLS": ("lasso_min", FEATURES_153),
    "wVS Lasso lambda.1se + OLS": ("lasso_1se", FEATURES_153),
    "wVS univariate: mean wRHR": ("linear", ["rhr_mean"]),
    "wVS univariate: mean wRTemp": ("linear", ["wRTemp_mean"]),
    "wVS bivariate: wRHR + wRTemp": ("linear", ["rhr_mean", "wRTemp_mean"]),
    "wVS multivariate: means + SDs": ("linear", ["rhr_mean", "rhr_sd", "wRTemp_mean", "wRTemp_sd"]),
    "Snapshot vitals linear (cVS analogue)": ("linear", ["snap_hr", "snap_temp"]),
    "Snapshot vitals RF (cVS analogue)": ("rf", ["snap_hr", "snap_temp"]),
}
PAPER_NAME = {"GLU": "GLU", "A1C": "A1C"}


def paper_fig3a() -> pd.DataFrame:
    raw = pd.read_excel(PAPER_REPORTED / "source_data_fig3.xlsx", sheet_name="Fig. 3a", header=None)
    df = raw.iloc[2:, :].copy()
    df.columns = ["lab", "wVS_RF_R", "wVS_RF_SD", "wVS_RF_P", "cVS_RF_R", "cVS_RF_SD", "cVS_RF_P",
                  "cVS_LM_R", "cVS_LM_SD", "cVS_LM_P"]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c])
    return df.reset_index(drop=True)


def run(n_boot: int) -> None:
    table = build_table(hours=24)
    n_tests = len(TARGETS)
    results, preds, importances, lasso_sel = [], [], [], []
    for target in TARGETS:
        data = table.dropna(subset=[target]).reset_index(drop=True)
        y, groups = data[target].to_numpy(), data["subject"].to_numpy()
        print(f"\n== {target}: {len(data)} visits, {data['subject'].nunique()} participants", flush=True)
        for name, (kind, cols) in MODELS.items():
            t0 = time.time()
            X = data[cols].to_numpy(float)
            res, cv = evaluate(kind, X, y, groups, n_boot=n_boot, seed=SEED)
            results.append({"target": target, "model": name, **res.__dict__,
                            "p_bonferroni": min(1.0, res.p_raw * n_tests)})
            cv = cv.assign(target=target, model=name, subject=groups[cv["idx"]])
            preds.append(cv)
            print(f"  {name:42s} R={res.r_point:.3f}  boot mean={res.r_mean:.3f}+/-{res.r_sd:.3f} "
                  f"p_bonf={min(1, res.p_raw*n_tests):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        # Feature importance (RF) and Lasso selection frequency over the LOPOCV folds.
        X = data[FEATURES_153].to_numpy(float)
        _, rf_models = lopocv("rf", X, y, groups, seed=SEED, n_jobs=-1, return_models=True)
        imp = np.mean([m[-1].feature_importances_ for _, m in rf_models], axis=0)
        importances.append(pd.DataFrame({"target": target, "feature": FEATURES_153, "importance": imp}))
        for rule in ("lasso_min", "lasso_1se"):
            _, lm = lopocv(rule, X, y, groups, seed=SEED, return_models=True)
            counts = np.zeros(len(FEATURES_153))
            for _, m in lm:
                counts[m.selected_] += 1
            lasso_sel.append(pd.DataFrame({"target": target, "rule": rule, "feature": FEATURES_153,
                                           "selected_in_folds": counts, "n_folds": len(lm)}))

    res = pd.DataFrame(results)
    res.to_csv(TABLES / "e2_results.csv", index=False)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_csv(TABLES / "e2_predictions.csv", index=False)
    imp = pd.concat(importances, ignore_index=True)
    imp.to_csv(TABLES / "e2_rf_importance.csv", index=False)
    pd.concat(lasso_sel, ignore_index=True).to_csv(TABLES / "e2_lasso_selection.csv", index=False)
    statistical_tests(pr)
    compare_with_paper(res)
    pipeline_controls(table)
    plot_results(res)
    plot_scatter(pr)
    plot_importance(imp)


def pipeline_controls(table: pd.DataFrame) -> None:
    """Positive and negative controls run through the identical LOPOCV pipeline.

    Positive: targets the wearable features must be able to predict -- each participant's mean heart rate over the
    whole study (a between-person target like A1C) and the 5-min heart rate right before the visit.
    Negative: A1C shuffled between participants (no true relation; R must be ~0).
    """
    from ..bigideas_dataset import load_minutes
    t = table.copy()
    t["person_mean_hr"] = t["subject"].map({p: load_minutes(p)["hr"].mean() for p in t["subject"].unique()})
    rng = np.random.default_rng(SEED)
    subs = t["subject"].unique()
    shuffled = dict(zip(subs, rng.permutation(t.groupby("subject")["A1C"].first().reindex(subs).to_numpy())))
    t["A1C_shuffled"] = t["subject"].map(shuffled)
    rows = []
    for target, kind_of in [("person_mean_hr", "positive"), ("snap_hr", "positive"), ("A1C_shuffled", "negative")]:
        d = t.dropna(subset=[target])
        X, y, g = d[FEATURES_153].to_numpy(float), d[target].to_numpy(), d["subject"].to_numpy()
        for kind in ("rf", "lasso_1se"):
            res = lopocv(kind, X, y, g, seed=SEED, n_jobs=-1)
            rows.append({"control": kind_of, "target": target, "model": kind, "n_obs": len(d),
                         "R": r_statistic(res["y"], res["pred"], res["null"]),
                         "pearson_r": float(np.corrcoef(res["y"], res["pred"])[0, 1])})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "e2_controls.csv", index=False)
    print("\n", out.round(3).to_string(index=False))


def per_person_mse(pr: pd.DataFrame, model: str) -> pd.Series:
    d = pr[pr["model"] == model]
    return d.assign(se=(d["y"] - d["pred"]) ** 2).groupby(["target", "subject"])["se"].mean()


def statistical_tests(pr: pd.DataFrame) -> None:
    """Paired two-sided Wilcoxon signed-rank tests on per-person MSE pooled over targets (paper: RF vs Lasso,
    wVS vs cVS models)."""
    rf = per_person_mse(pr, "wVS RF (153 features)")
    rows = []
    for other in ["wVS Lasso lambda.min + OLS", "wVS Lasso lambda.1se + OLS",
                  "Snapshot vitals linear (cVS analogue)", "Snapshot vitals RF (cVS analogue)",
                  "wVS bivariate: wRHR + wRTemp"]:
        o = per_person_mse(pr, other)
        a, b = rf.align(o, join="inner")
        stat, p = wilcoxon(a, b)
        rows.append({"comparison": f"wVS RF vs {other}", "n_pairs": len(a),
                     "rf_better_in": int((a < b).sum()), "median_mse_rf": a.median(), "median_mse_other": b.median(),
                     "wilcoxon_W": stat, "p_value": p})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "e2_wilcoxon.csv", index=False)
    print("\n", tab.to_string(index=False))


def compare_with_paper(res: pd.DataFrame) -> None:
    p = paper_fig3a().set_index("lab")
    rows = []
    for t, lab in PAPER_NAME.items():
        ours = res[res["target"] == t].set_index("model")
        for ours_model, paper_col in [("wVS RF (153 features)", "wVS_RF"),
                                      ("Snapshot vitals RF (cVS analogue)", "cVS_RF"),
                                      ("Snapshot vitals linear (cVS analogue)", "cVS_LM")]:
            rows.append({"target": t, "model": ours_model,
                         "paper_R": p.loc[lab, f"{paper_col}_R"], "paper_SD": p.loc[lab, f"{paper_col}_SD"],
                         "paper_P": p.loc[lab, f"{paper_col}_P"],
                         "ours_R_mean": ours.loc[ours_model, "r_mean"], "ours_SD": ours.loc[ours_model, "r_sd"],
                         "ours_R_point": ours.loc[ours_model, "r_point"],
                         "ours_P_bonf": ours.loc[ours_model, "p_bonferroni"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "e2_vs_paper.csv", index=False)
    print("\n", tab.round(3).to_string(index=False))
    # Context: how the paper's wVS RF R values are distributed over its 44 labs.
    p[["wVS_RF_R", "cVS_RF_R", "cVS_LM_R"]].describe().to_csv(TABLES / "paper_fig3a_summary.csv")


SHORT = {"wVS RF (153 features)": "wVS RF", "wVS Lasso lambda.min + OLS": "wVS Lasso (λmin)",
         "wVS Lasso lambda.1se + OLS": "wVS Lasso (λ1se)", "wVS univariate: mean wRHR": "wRHR only",
         "wVS univariate: mean wRTemp": "wRTemp only", "wVS bivariate: wRHR + wRTemp": "wRHR + wRTemp",
         "wVS multivariate: means + SDs": "wRHR, wRTemp ± SD",
         "Snapshot vitals linear (cVS analogue)": "snapshot linear", "Snapshot vitals RF (cVS analogue)": "snapshot RF"}
TITLES = {"GLU": "Fasting glucose (GLU)", "MEAN24": "Mean glucose, 24 h", "SD24": "Glucose SD, 24 h",
          "A1C": "HbA1c (A1C)"}


def plot_results(res: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    paper = paper_fig3a().set_index("lab")
    models = list(MODELS)
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(7.4, 3.3), sharey=True)
    for ax, t in zip(axes, TARGETS):
        d = res[res["target"] == t].set_index("model").loc[models]
        ypos = np.arange(len(models))[::-1]
        colors = [plotstyle.SERIES[0] if m.startswith("wVS RF") or m.startswith("wVS Lasso") else
                  plotstyle.SERIES[2] if m.startswith("wVS") else plotstyle.SERIES[1] for m in models]
        lo = (d["r_mean"] - d["ci_low"]).clip(lower=0)
        hi = (d["ci_high"] - d["r_mean"]).clip(lower=0)
        for yp, x, l, h, c in zip(ypos, d["r_mean"], lo, hi, colors):
            ax.errorbar(x, yp, xerr=[[l], [h]], fmt="o", color=c, ms=5, elinewidth=1.2, capsize=0)
        if t in PAPER_NAME:
            ax.plot(paper.loc[PAPER_NAME[t], "wVS_RF_R"], ypos[0], marker="D", mfc="none", mec=plotstyle.TEXT,
                    ms=6, ls="none", label="paper wVS RF")
            ax.plot(paper.loc[PAPER_NAME[t], "cVS_LM_R"], ypos[7], marker="D", mfc="none", mec=plotstyle.TEXT_2,
                    ms=6, ls="none", label="paper cVS")
            ax.plot(paper.loc[PAPER_NAME[t], "cVS_RF_R"], ypos[8], marker="D", mfc="none", mec=plotstyle.TEXT_2,
                    ms=6, ls="none")
        ax.set_title(TITLES[t], fontsize=9)
        ax.set_xlim(-0.02, 1.0)
        ax.set_xticks([0, 0.5, 1])
    axes[0].set_yticks(np.arange(len(models))[::-1])
    axes[0].set_yticklabels([SHORT[m] for m in models])
    handles, labels = axes[[i for i, t in enumerate(TARGETS) if t in PAPER_NAME][0]].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    y0 = axes[0].get_position().y0
    fig.text((x0 + x1) / 2, y0 - 0.1, "R, leave-one-person-out (bootstrap mean and 95% CI)", ha="center",
             va="top", fontsize=8)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=((x0 + x1) / 2, y0 - 0.15))
    fig.savefig(FIGURES / "e2_model_comparison.png")
    plt.close(fig)


def plot_scatter(pr: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(7.4, 2.2))
    for ax, t in zip(axes, TARGETS):
        d = pr[(pr["target"] == t) & (pr["model"] == "wVS RF (153 features)")]
        ax.scatter(d["y"], d["pred"], s=10, color=plotstyle.SERIES[0], alpha=0.7, edgecolor="white", lw=0.4)
        lo, hi = np.nanmin([d["y"].min(), d["pred"].min()]), np.nanmax([d["y"].max(), d["pred"].max()])
        ax.plot([lo, hi], [lo, hi], color=plotstyle.TEXT_2, lw=1, ls="--")
        ax.set_title(f"{TITLES[t]}\nR = {r_statistic(d['y'], d['pred'], d['null']):.2f}", fontsize=8)
        ax.set_xlabel("observed")
    axes[0].set_ylabel("predicted (LOPOCV)")
    fig.tight_layout()
    fig.savefig(FIGURES / "e2_observed_vs_predicted.png")
    plt.close(fig)


def plot_importance(imp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, t in zip(axes, ["GLU", "A1C"]):
        d = imp[imp["target"] == t].nlargest(10, "importance")[::-1]
        sig = d["feature"].str.extract(r"(hr|rhr|st|gsr|sk)_[a-z]+$", expand=False)
        cmap = {"hr": plotstyle.SERIES[0], "rhr": plotstyle.SERIES[6], "st": plotstyle.SERIES[3],
                "gsr": plotstyle.SERIES[2], "sk": plotstyle.SERIES[1]}
        ax.barh(d["feature"], d["importance"], color=[cmap[s] for s in sig], height=0.7)
        ax.set_title(f"{TITLES[t]}: top-10 RF features")
        ax.set_xlabel("mean impurity importance")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in [plotstyle.SERIES[i] for i in (0, 6, 3, 2, 1)]],
               ["heart rate", "resting HR", "steps", "EDA (gsr)", "skin temp"], loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "e2_rf_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--plots-only", action="store_true", help="redraw figures from the saved result tables")
    a = ap.parse_args()
    if a.plots_only:
        plot_results(pd.read_csv(TABLES / "e2_results.csv"))
        plot_scatter(pd.read_csv(TABLES / "e2_predictions.csv"))
        plot_importance(pd.read_csv(TABLES / "e2_rf_importance.csv"))
    else:
        run(a.n_boot)
