"""Figures (results/figures) and LaTeX tables (paper/tables) for the Phase 2 paper, from the saved CSV results.

Usage (from the phase2 folder):  python -m p2.figures
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from . import FIGURES, PAPER, TABLES
from src import plotstyle  # noqa: E402  (phase1 package)

TITLES = {"GLU": "Fasting glucose", "MEAN24": "24-h mean glucose", "SD24": "24-h glucose SD"}
TARGETS = ["GLU", "MEAN24", "SD24"]
CURVES = [("Personal mean", 0), ("Shrunk mean", 1), ("Shrunk mean + W", 2), ("Mixed effects", 3)]
PT = PAPER / "tables"
PF = PAPER / "figures"


def learning_curve(res: pd.DataFrame, pr: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    for ax, t in zip(axes, TARGETS):
        d = res[res["target"] == t]
        pop_rf = d.loc[d["model"] == "Population RF", "RMSE"].iloc[0]
        p = pr[(pr["target"] == t) & (pr["k"] == 1)]
        pop_mean = float(np.sqrt(np.mean((p["y"] - p["null"]) ** 2)))
        ax.axhline(pop_rf, color=plotstyle.TEXT_2, lw=1.2, ls="--")
        ax.axhline(pop_mean, color=plotstyle.TEXT_2, lw=1.0, ls=":")
        for m, c in CURVES:
            s = d[d["model"] == m].sort_values("k")
            ax.plot(s["k"], s["RMSE"], marker="o", ms=4, lw=1.6, color=plotstyle.SERIES[c], label=m)
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.7, 3.3)
        ax.set_title(f"{TITLES[t]} ({d['n_test'].iloc[0]} test days)", fontsize=9)
        ax.set_xlabel("calibration days $k$")
        lo = min(d["RMSE"].min(), pop_mean, pop_rf)
        ax.set_ylim(lo * 0.85, max(pop_mean, pop_rf, d["RMSE"].max()) * 1.08)
    axes[0].set_ylabel("RMSE (mg/dL)")
    from matplotlib.lines import Line2D
    h, lab = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], color=plotstyle.TEXT_2, lw=1.2, ls="--"), Line2D([], [], color=plotstyle.TEXT_2, lw=1.0, ls=":")]
    lab += ["Population RF (base paper, no calibration)", "Population mean"]
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGURES / "p2_learning_curve.png")
    plt.close(fig)


def comparisons(cmp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    qs = ["RQ1 calibration vs population", "RQ2 shrinkage", "RQ3 wearables on personal mean",
          "RQ3 wearables on shrunk mean"]
    labels = ["Personal mean\nvs population RF", "Shrunk vs\npersonal mean", "+W on\npersonal mean",
              "+W on\nshrunk mean"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True)
    for ax, t in zip(axes, TARGETS):
        d = cmp[cmp["target"] == t]
        ax.axvline(0, color=plotstyle.TEXT_2, lw=0.8)
        for j, k in enumerate([1, 2, 3]):
            for i, q in enumerate(qs):
                r = d[(d["question"] == q) & (d["k"] == k)].iloc[0]
                y = len(qs) - 1 - i + (1 - j) * 0.22
                ax.errorbar(r["delta_RMSE"], y, xerr=[[r["delta_RMSE"] - r["delta_ci_low"]],
                                                      [r["delta_ci_high"] - r["delta_RMSE"]]],
                            fmt="o", ms=3.5, lw=1.1, color=plotstyle.SERIES[j], label=f"k = {k}" if i == 0 else None)
        ax.set_title(TITLES[t], fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(qs))[::-1])
    axes[0].set_yticklabels(labels, fontsize=7)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.1, r"$\Delta$RMSE in mg/dL (first model minus second); below 0 means the first model is better",
             ha="center", va="top", fontsize=7.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=((x0 + x1) / 2, -0.03), fontsize=7.5)
    fig.savefig(FIGURES / "p2_comparisons.png")
    plt.close(fig)


def importance(imp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    sig = ["EDA", "Skin temperature", "Steps", "Heart rate", "Resting HR"]
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    y = np.arange(len(sig))[::-1]
    for j, t in enumerate(TARGETS):
        d = imp[imp["target"] == t].set_index("signal").loc[sig]
        ax.barh(y + (1 - j) * 0.26, d["rmse_increase_mean"], height=0.24, xerr=d["rmse_increase_sd"],
                color=plotstyle.SERIES[j], error_kw={"lw": 0.7, "ecolor": plotstyle.TEXT_2}, label=TITLES[t])
    ax.axvline(0, color=plotstyle.TEXT_2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(sig, fontsize=7.5)
    ax.set_xlabel("RMSE increase when shuffled (mg/dL)", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_importance.png")
    plt.close(fig)


def rmse_table(res: pd.DataFrame, pr: pd.DataFrame) -> None:
    models = ["Population RF", "Population RF + offset", "Mixed effects", "Personal mean", "Personal mean + W",
              "Shrunk mean", "Shrunk mean + W"]
    short = {"Population RF": "Population RF$^{\\dagger}$", "Population RF + offset": "Pop.\\ RF + offset",
             "Mixed effects": "Mixed effects", "Personal mean": "Personal mean", "Personal mean + W": "Personal mean + W",
             "Shrunk mean": "Shrunk mean", "Shrunk mean + W": "Shrunk mean + W"}
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\caption{RMSE (mg/dL) on the same test days for every number of calibration days $k$. Lower is better; "
             r"the best value in each column is in bold. $^{\dagger}$Base-paper model, which does not use calibration "
             r"days. The last row is the error of always predicting the population mean.}",
             r"\label{tab:rmse}", r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TITLES[t]}}}" for t in TARGETS) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             "Model & " + " & ".join(["$k=1$ & $k=2$ & $k=3$"] * 3) + r" \\", r"\midrule"]
    best = {(t, k): res[(res["target"] == t) & (res["k"] == k)]["RMSE"].min() for t in TARGETS for k in (1, 2, 3)}
    for m in models:
        cells = []
        for t in TARGETS:
            for k in (1, 2, 3):
                v = res[(res["target"] == t) & (res["k"] == k) & (res["model"] == m)]["RMSE"].iloc[0]
                cells.append(rf"\textbf{{{v:.1f}}}" if np.isclose(v, best[(t, k)]) else f"{v:.1f}")
        lines.append(f"{short[m]} & " + " & ".join(cells) + r" \\")
    null = []
    for t in TARGETS:
        for k in (1, 2, 3):
            p = pr[(pr["target"] == t) & (pr["k"] == k)]
            null.append(f"{np.sqrt(np.mean((p['y'] - p['null']) ** 2)):.1f}")
    lines += [r"\midrule", r"Population mean (no model) & " + " & ".join(null) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PT / "rmse.tex").write_text("\n".join(lines), encoding="utf-8")


def data_table(res: pd.DataFrame, pr: pd.DataFrame) -> None:
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}",
             r"\caption{Test data, and the average shrinkage weight given to the personal mean after one ($w_1$) "
             r"and three ($w_3$) calibration days.}",
             r"\label{tab:data}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Target & People & Test days & $w_1$ & $w_3$ \\", r"\midrule"]
    for t in TARGETS:
        d = res[res["target"] == t].iloc[0]
        w = pr[pr["target"] == t].groupby("k")["shrink_weight"].mean()
        lines.append(f"{TITLES[t]} & {int(d['n_people'])} & {int(d['n_test'])} & {w[1]:.2f} & {w[3]:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PT / "data.tex").write_text("\n".join(lines), encoding="utf-8")


def per_person(pr: pd.DataFrame) -> None:
    """Per-person test RMSE of the base paper's population forest vs. the 3-day personal mean."""
    import matplotlib.pyplot as plt
    plotstyle.apply()
    d = pr[pr["k"] == 3].assign(e_rf=lambda x: (x["y"] - x["Population RF"]) ** 2,
                                e_pm=lambda x: (x["y"] - x["Personal mean"]) ** 2)
    pp = d.groupby(["target", "subject"])[["e_rf", "e_pm"]].mean().pow(0.5).reset_index()
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    hi = float(pp[["e_rf", "e_pm"]].max().max()) * 1.05
    ax.plot([0, hi], [0, hi], color=plotstyle.TEXT_2, lw=0.8, ls="--")
    for j, t in enumerate(TARGETS):
        s = pp[pp["target"] == t]
        better = int((s["e_pm"] < s["e_rf"]).sum())
        ax.scatter(s["e_rf"], s["e_pm"], s=22, color=plotstyle.SERIES[j], edgecolor="white", linewidth=0.6,
                   label=f"{TITLES[t]} ({better}/{len(s)} below line)", zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("population RF, per-person RMSE (mg/dL)", fontsize=7.5)
    ax.set_ylabel("3-day personal mean, RMSE (mg/dL)", fontsize=7.5)
    ax.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_per_person.png")
    plt.close(fig)


def sensitivity_table(rs: pd.DataFrame) -> None:
    models = ["Population RF", "Personal mean", "Shrunk mean", "Shrunk mean + W", "Mixed effects"]
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Robustness check: RMSE (mg/dL) when every day after the $k$ calibration days is used for "
             r"testing, so the test sets are larger but differ between $k=1$ and $k=3$.}",
             r"\label{tab:sens}", r"\begin{tabular}{lcccccc}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TITLES[t].replace('24-h ', '')}}}" for t in TARGETS)
             + r" \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             "Model & " + " & ".join(["$k=1$ & $k=3$"] * 3) + r" \\",
             "Test days & " + " & ".join(str(int(rs[(rs['target'] == t) & (rs['k'] == k)]['n_test'].iloc[0]))
                                         for t in TARGETS for k in (1, 3)) + r" \\", r"\midrule"]
    for m in models:
        cells = []
        for t in TARGETS:
            for k in (1, 3):
                sub = rs[(rs["target"] == t) & (rs["k"] == k) & rs["model"].isin(models)]
                v = sub[sub["model"] == m]["RMSE"].iloc[0]
                cells.append(rf"\textbf{{{v:.1f}}}" if np.isclose(v, sub["RMSE"].min()) else f"{v:.1f}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PT / "sensitivity.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PT.mkdir(parents=True, exist_ok=True)
    PF.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(TABLES / "p2_results.csv")
    pr = pd.read_csv(TABLES / "p2_predictions.csv", dtype={"subject": str})
    cmp = pd.read_csv(TABLES / "p2_comparisons.csv")
    imp = pd.read_csv(TABLES / "p2_importance.csv")
    learning_curve(res, pr)
    comparisons(cmp)
    importance(imp)
    per_person(pr)
    rmse_table(res, pr)
    data_table(res, pr)
    sensitivity_table(pd.read_csv(TABLES / "p2_sensitivity_results.csv"))
    for p in FIGURES.glob("p2_*.png"):
        shutil.copy2(p, PF / p.name)
    print("figures:", sorted(p.name for p in FIGURES.glob("p2_*.png")))
    print("tables:", sorted(p.name for p in PT.glob("*.tex")))


if __name__ == "__main__":
    main()
