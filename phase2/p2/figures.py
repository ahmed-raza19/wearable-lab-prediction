"""Figures (results/figures) and LaTeX tables (paper/tables) for Phase 2, built from the saved CSV results.

Usage (from the phase2 folder):  python -m p2.figures
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from . import FIGURES, PAPER, TABLES
from .personalise import MODELS, balanced_people
from src import plotstyle  # noqa: E402  (phase1 package)

DATASETS = [("bigideas", "BIG IDEAs"), ("cgmacros", "CGMacros")]
TARGETS = ["GLU", "MEAN24", "SD24"]
TITLES = {"GLU": "Fasting glucose", "MEAN24": "24-h mean glucose", "SD24": "24-h glucose SD"}
CURVES = [("Personal mean", 0), ("Shrunk mean", 1), ("Shrunk to HbA1c", 2), ("Shrunk mean + W+D", 4),
          ("MERF", 3), ("Mixed effects", 6)]
K_COLOR = {1: 0, 2: 1, 3: 2, 4: 3, 5: 6}          # one colour per number of calibration days, in every figure
PT, PF = PAPER / "tables", PAPER / "figures"


def load(name: str, kind: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}_{kind}.csv", dtype={"subject": str})


def available() -> list[tuple[str, str]]:
    return [(n, lab) for n, lab in DATASETS if (TABLES / f"{n}_results.csv").exists()]


# ------------------------------------------------------------------------------------------------ theory
def reliability(name: str) -> pd.DataFrame:
    """Between-person variance tau2, day-to-day variance sigma2 and reliability per target (all people)."""
    from .datasets import LOADERS
    from .models import covariate_prior, variance_components
    ds = LOADERS[name]()
    t = ds.table
    rows = []
    for tg in TARGETS:
        d = t.dropna(subset=[tg])
        mu, tau2, sigma2 = variance_components(d, tg)
        _, slope, tau2_a, _ = covariate_prior(d, tg, ds.a1c)
        rows.append({"dataset": name, "target": tg, "tau2": tau2, "sigma2": sigma2,
                     "rho": tau2 / (tau2 + sigma2), "break_even_days": sigma2 / tau2 if tau2 > 0 else np.inf,
                     "a1c_slope": slope, "tau2_given_a1c": tau2_a,
                     "a1c_share_of_tau2": 1 - tau2_a / tau2 if tau2 > 0 else np.nan})
    return pd.DataFrame(rows)


def theory_rmse(rho_row: pd.Series, k: int) -> tuple[float, float]:
    t2, s2 = rho_row["tau2"], rho_row["sigma2"]
    return np.sqrt(s2 + s2 / k), np.sqrt(s2 + t2 * s2 / (k * t2 + s2))


# ----------------------------------------------------------------------------------------------- figures
def learning_curves(rel: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plotstyle.apply()
    ds = available()
    fig, axes = plt.subplots(len(ds), 3, figsize=(7.1, 2.25 * len(ds) + 0.5), squeeze=False)
    for row, (name, label) in enumerate(ds):
        res, pr = load(name, "results"), load(name, "predictions")
        for col, t in enumerate(TARGETS):
            ax = axes[row, col]
            d = res[res["target"] == t]
            ks = sorted(d["k"].unique())
            pop_rf = d.loc[d["model"] == "Population RF", "RMSE"].iloc[0]
            p = pr[(pr["target"] == t) & (pr["k"] == ks[0])]
            pop_mean = float(np.sqrt(np.mean((p["y"] - p["null"]) ** 2)))
            a1c = d.loc[d["model"] == "HbA1c regression", "RMSE"].iloc[0]
            ax.axhline(pop_rf, color=plotstyle.TEXT_2, lw=1.2, ls="--")
            ax.axhline(pop_mean, color=plotstyle.TEXT_2, lw=1.0, ls=":")
            ax.axhline(a1c, color=plotstyle.SERIES[2], lw=1.0, ls="-.")
            r = rel[(rel["dataset"] == name) & (rel["target"] == t)].iloc[0]
            ax.plot(ks, [theory_rmse(r, k)[0] for k in ks], color="#b9b7b0", lw=3.5, alpha=0.6, zorder=1)
            for m, c in CURVES:
                s = d[d["model"] == m].sort_values("k")
                ax.plot(s["k"], s["RMSE"], marker="o", ms=3.5, lw=1.4, color=plotstyle.SERIES[c], label=m)
            ax.set_xticks(ks)
            ax.set_title(f"{label}: {TITLES[t]}", fontsize=8.5)
            if row == len(ds) - 1:
                ax.set_xlabel("calibration days $k$")
        axes[row, 0].set_ylabel("RMSE (mg/dL)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color=plotstyle.TEXT_2, lw=1.2, ls="--"), Line2D([], [], color=plotstyle.TEXT_2, ls=":"),
          Line2D([], [], color=plotstyle.SERIES[2], lw=1.0, ls="-."), Line2D([], [], color="#b9b7b0", lw=3.5, alpha=0.6)]
    lab += ["Population RF (base paper)", "Population mean", "HbA1c regression (no CGM)", "Theory: personal mean"]
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=6.8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIGURES / "p2_learning_curve.png")
    plt.close(fig)


def comparisons() -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    qs = [("RQ1 calibration vs population", "Personal mean\nvs population RF"),
          ("RQ2 shrinkage", "Shrunk vs\npersonal mean"),
          ("RQ3 wearables on shrunk mean", "+W on\nshrunk mean"),
          ("RQ4 diet on shrunk mean", "+D on\nshrunk mean"),
          ("RQ4 wearables on top of diet", "+W on\nshrunk + D"),
          ("RQ5 calibration vs HbA1c", "Shrunk mean\nvs HbA1c"),
          ("RQ5 HbA1c prior", "HbA1c prior on\nshrunk mean")]
    ds = available()
    fig, axes = plt.subplots(len(ds), 3, figsize=(7.1, 3.0 * len(ds) + 0.4), squeeze=False, sharey=True)
    for row, (name, label) in enumerate(ds):
        cmp = load(name, "comparisons")
        show = _shown_k(cmp)
        for col, t in enumerate(TARGETS):
            ax = axes[row, col]
            d = cmp[cmp["target"] == t]
            ax.axvline(0, color=plotstyle.TEXT_2, lw=0.8)
            for j, k in enumerate(show):
                c = plotstyle.SERIES[K_COLOR[k]]
                for i, (q, _) in enumerate(qs):
                    r = d[(d["question"] == q) & (d["k"] == k)].iloc[0]
                    y = len(qs) - 1 - i + (1 - j) * 0.22
                    ax.errorbar(r["delta_RMSE"], y, xerr=[[r["delta_RMSE"] - r["delta_ci_low"]],
                                                          [r["delta_ci_high"] - r["delta_RMSE"]]],
                                fmt="o", ms=3.5, lw=1.0, color=c, mec=c,
                                mfc=c if r["p_holm"] < 0.05 else "white")
            ax.set_title(f"{label}: {TITLES[t]}", fontsize=8.5)
            ax.grid(axis="y", visible=False)
        axes[row, 0].set_yticks(range(len(qs))[::-1])
        axes[row, 0].set_yticklabels([lab for _, lab in qs], fontsize=6.5)
    from matplotlib.lines import Line2D
    ks_all = sorted({k for name, _ in ds for k in _shown_k(load(name, "comparisons"))})
    h = [Line2D([], [], color=plotstyle.SERIES[K_COLOR[k]], marker="o", ms=3.5, lw=1.0) for k in ks_all]
    h.append(Line2D([], [], color=plotstyle.TEXT_2, marker="o", ms=3.5, lw=0, mfc="white"))
    fig.legend(h, [f"$k$ = {k}" for k in ks_all] + ["open: not significant after Holm"], loc="lower center",
               ncol=len(h), fontsize=7, bbox_to_anchor=(0.5, 0.025))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, r"$\Delta$RMSE in mg/dL (first model minus second); below 0 means the first model is better",
             ha="center", fontsize=7.5)
    fig.savefig(FIGURES / "p2_comparisons.png")
    plt.close(fig)


def _shown_k(cmp: pd.DataFrame) -> list[int]:
    ks = sorted(cmp["k"].unique())
    return [ks[0], ks[len(ks) // 2], ks[-1]] if len(ks) > 3 else ks


def importance() -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    ds = available()
    fig, axes = plt.subplots(1, len(ds), figsize=(3.6 * len(ds), 2.4), squeeze=False)
    for col, (name, label) in enumerate(ds):
        imp = load(name, "importance")
        imp = imp[imp["model"] == "Shrunk mean + W+D"]
        sig = (imp.groupby("signal")["rmse_increase_mean"].max().sort_values(ascending=False).index.tolist())
        ax = axes[0, col]
        y = np.arange(len(sig))[::-1]
        for j, t in enumerate(TARGETS):
            d = imp[imp["target"] == t].set_index("signal").reindex(sig)
            ax.barh(y + (1 - j) * 0.26, d["rmse_increase_mean"], height=0.24, xerr=d["rmse_increase_sd"],
                    color=plotstyle.SERIES[j], error_kw={"lw": 0.6, "ecolor": plotstyle.TEXT_2}, label=TITLES[t])
        ax.axvline(0, color=plotstyle.TEXT_2, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sig, fontsize=7.5)
        ax.set_title(label, fontsize=8.5)
        ax.set_xlabel("RMSE increase when shuffled (mg/dL)", fontsize=7.5)
        ax.grid(axis="y", visible=False)
    axes[0, -1].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_importance.png")
    plt.close(fig)


def drift_figure() -> None:
    """RMSE 1-2, 3-4 and 5+ days after one calibration day, in the people with test days early and late."""
    import matplotlib.pyplot as plt
    plotstyle.apply()
    ds = available()
    lines = [("Personal mean", plotstyle.SERIES[0], "-"), ("Shrunk mean", plotstyle.SERIES[1], "-"),
             ("Shrunk to HbA1c", plotstyle.SERIES[2], "-"), ("Population RF", plotstyle.TEXT_2, "--")]
    bins = ["1-2 days", "3-4 days", "5+ days"]
    fig, axes = plt.subplots(len(ds), 3, figsize=(7.1, 2.0 * len(ds) + 0.4), squeeze=False)
    for row, (name, label) in enumerate(ds):
        dr = load(name, "drift")
        for col, t in enumerate(TARGETS):
            ax = axes[row, col]
            d = dr[(dr["target"] == t) & (dr["k"] == 1)].set_index("model")
            for m, c, ls in lines:
                ax.plot(range(3), [d.loc[m, f"RMSE {b}"] for b in bins], marker="o", ms=3.5, lw=1.3, color=c,
                        ls=ls, label=m)
            ax.set_xticks(range(3))
            ax.set_xticklabels(["1-2", "3-4", "5+"])
            ax.set_xlim(-0.3, 2.3)
            ax.set_title(f"{TITLES[t]} ({int(d['n_people'].iloc[0])} people)", fontsize=8)
            if row == len(ds) - 1:
                ax.set_xlabel("days since the calibration day", fontsize=7.5)
        axes[row, 0].set_ylabel(f"{label}\nRMSE (mg/dL)", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "p2_drift.png")
    plt.close(fig)


def simulation_figure() -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    sim = pd.read_csv(TABLES / "simulation.csv")
    sim = sim[sim["n_train"] == 15]
    rhos = [0.2, 0.4, 0.8]
    fig, axes = plt.subplots(1, len(rhos), figsize=(7.1, 2.2), sharey=True)
    colors = {"population mean": plotstyle.TEXT_2, "personal mean": plotstyle.SERIES[0],
              "shrunk mean": plotstyle.SERIES[1]}
    for ax, rho in zip(axes, rhos):
        d = sim[np.isclose(sim["rho"], rho)]
        for m, c in colors.items():
            s = d[d["model"] == m].sort_values("k")
            ax.plot(s["k"], s["rmse_theory"], color=c, lw=3, alpha=0.3)
            ax.plot(s["k"], s["rmse_simulated"], marker="o", ms=3.5, lw=1.2, color=c, label=m,
                    ls=":" if m == "population mean" else "-")
        ax.set_title(rf"$\rho$ = {rho}, break-even $k$ = {(1 - rho) / rho:.2g}", fontsize=8)
        ax.set_xlabel("calibration days $k$")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("RMSE (units of total SD)")
    from matplotlib.lines import Line2D
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color="#b9b7b0", lw=3, alpha=0.6))
    lab.append("theory (thick line)")
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGURES / "p2_simulation.png")
    plt.close(fig)


def per_person() -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    ds = available()
    fig, axes = plt.subplots(1, len(ds), figsize=(3.5 * len(ds), 2.9), squeeze=False)
    for col, (name, label) in enumerate(ds):
        pr = load(name, "predictions")
        k = pr["k"].max()
        d = pr[pr["k"] == k].assign(e_rf=lambda x: (x["y"] - x["Population RF"]) ** 2,
                                    e_pm=lambda x: (x["y"] - x["Personal mean"]) ** 2)
        pp = d.groupby(["target", "subject"])[["e_rf", "e_pm"]].mean().pow(0.5).reset_index()
        ax = axes[0, col]
        hi = float(pp[["e_rf", "e_pm"]].max().max()) * 1.05
        ax.plot([0, hi], [0, hi], color=plotstyle.TEXT_2, lw=0.8, ls="--")
        for j, t in enumerate(TARGETS):
            s = pp[pp["target"] == t]
            ax.scatter(s["e_rf"], s["e_pm"], s=16, color=plotstyle.SERIES[j], edgecolor="white", linewidth=0.5,
                       label=f"{TITLES[t]} ({int((s['e_pm'] < s['e_rf']).sum())}/{len(s)})", zorder=3)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_title(f"{label} ($k$ = {k})", fontsize=8.5)
        ax.set_xlabel("population RF, per-person RMSE", fontsize=7.5)
        ax.set_ylabel("personal mean, per-person RMSE", fontsize=7.5)
        ax.legend(loc="upper left", fontsize=6, title="personal mean better in", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_per_person.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ tables
def rmse_tables() -> None:
    models = MODELS
    for name, label in available():
        res, pr = load(name, "results"), load(name, "predictions")
        ks = sorted(res["k"].unique())
        show = ks if len(ks) <= 3 else [ks[0], ks[2], ks[-1]]
        ncol = len(show) * 3
        lines = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4.5pt}",
                 rf"\caption{{{label}: test RMSE (mg/dL) on the same test days for each number of calibration days "
                 r"$k$. Bold: best in the column. $^{\dagger}$Base-paper model (no calibration). HbA1c regression uses "
                 r"one lab value and no CGM. Last row: always predicting the population mean.}", rf"\label{{tab:rmse_{name}}}",
                 r"\begin{tabular}{l" + "c" * ncol + "}", r"\toprule",
                 " & " + " & ".join(rf"\multicolumn{{{len(show)}}}{{c}}{{{TITLES[t]}}}" for t in TARGETS) + r" \\",
                 "".join(rf"\cmidrule(lr){{{2 + i * len(show)}-{1 + (i + 1) * len(show)}}}" for i in range(3)),
                 "Model & " + " & ".join([" & ".join(f"$k={k}$" for k in show)] * 3) + r" \\", r"\midrule"]
        best = {(t, k): res[(res["target"] == t) & (res["k"] == k)]["RMSE"].min() for t in TARGETS for k in show}
        for m in models:
            cells = []
            for t in TARGETS:
                for k in show:
                    v = res[(res["target"] == t) & (res["k"] == k) & (res["model"] == m)]["RMSE"].iloc[0]
                    cells.append(rf"\textbf{{{v:.1f}}}" if np.isclose(v, best[(t, k)]) else f"{v:.1f}")
            lab = m.replace("Population RF", r"Population RF$^{\dagger}$") if m == "Population RF" else m
            lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        null = []
        for t in TARGETS:
            for k in show:
                p = pr[(pr["target"] == t) & (pr["k"] == k)]
                null.append(f"{np.sqrt(np.mean((p['y'] - p['null']) ** 2)):.1f}")
        lines += [r"\midrule", "Population mean & " + " & ".join(null) + r" \\",
                  r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
        (PT / f"rmse_{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def data_table(rel: pd.DataFrame) -> None:
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Test data, reliability $\rho=\tau^2/(\tau^2+\sigma^2)$ (share of variance between people) "
             r"the break-even number of calibration days $\sigma^2/\tau^2$ predicted by theory, the shrinkage "
             r"weight of one day $w_1$, and the share of $\tau^2$ explained by HbA1c.}",
             r"\label{tab:data}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Data & Target & People & Test days & $\rho$ & Break-even $k$ & $w_1$ & HbA1c \\", r"\midrule"]
    for name, label in available():
        res, pr = load(name, "results"), load(name, "predictions")
        for t in TARGETS:
            d = res[res["target"] == t].iloc[0]
            r = rel[(rel["dataset"] == name) & (rel["target"] == t)].iloc[0]
            w1 = pr[(pr["target"] == t) & (pr["k"] == pr["k"].min())]["shrink_weight"].mean()
            lines.append(f"{label} & {TITLES[t]} & {int(d['n_people'])} & {int(d['n_test'])} & {r['rho']:.2f} & "
                         f"{r['break_even_days']:.2f} & {w1:.2f} & {max(r['a1c_share_of_tau2'], 0):.0%} \\\\"
                         .replace("%", r"\%"))
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PT / "data.tex").write_text("\n".join(lines), encoding="utf-8")


def comparison_table() -> None:
    qs = ["RQ1 calibration vs population", "RQ2 shrinkage", "RQ3 wearables on shrunk mean", "RQ4 diet on shrunk mean",
          "RQ4 wearables on top of diet", "RQ5 calibration vs HbA1c", "RQ5 HbA1c prior", "vs MERF"]
    lab = {"RQ1 calibration vs population": "RQ1 personal mean $-$ population RF",
           "RQ2 shrinkage": "RQ2 shrunk $-$ personal mean", "RQ3 wearables on shrunk mean": "RQ3 shrunk+W $-$ shrunk",
           "RQ4 diet on shrunk mean": "RQ4 shrunk+D $-$ shrunk", "RQ4 wearables on top of diet": "RQ4 shrunk+W+D $-$ shrunk+D",
           "RQ5 calibration vs HbA1c": "RQ5 shrunk $-$ HbA1c regression",
           "RQ5 HbA1c prior": "RQ5 shrunk to HbA1c $-$ shrunk", "vs MERF": "shrunk $-$ MERF"}
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Planned comparisons at the smallest and largest $k$: difference in RMSE (mg/dL) with 95\% "
             r"person-level bootstrap interval; negative means the first model is better. $^{*}$Holm-adjusted "
             r"Wilcoxon $P<0.05$.}", r"\label{tab:comparisons}", r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule"]
    for name, label in available():
        cmp = load(name, "comparisons")
        ks = sorted(cmp["k"].unique())
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{label}}}}} \\")
        lines.append("Comparison & " + " & ".join(f"{TITLES[t]} $k={k}$" for t in TARGETS for k in (ks[0], ks[-1]))
                     + r" \\")
        lines.append(r"\midrule")
        for q in qs:
            cells = []
            for t in TARGETS:
                for k in (ks[0], ks[-1]):
                    r = cmp[(cmp["question"] == q) & (cmp["target"] == t) & (cmp["k"] == k)].iloc[0]
                    star = "$^{*}$" if r["p_holm"] < 0.05 else ""
                    cells.append(f"{r['delta_RMSE']:+.1f} [{r['delta_ci_low']:+.1f}, {r['delta_ci_high']:+.1f}]{star}")
            lines.append(f"{lab[q]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PT / "comparisons.tex").write_text("\n".join(lines), encoding="utf-8")


def drift_table() -> None:
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Drift after one calibration day, within person: RMSE (mg/dL) of the shrunk mean 1--2 and 5 or "
             r"more days after calibration in the people with test days in both, and the change with a 95\% "
             r"person-level bootstrap interval and a paired Wilcoxon $P$.}",
             r"\label{tab:drift}", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Data & Target & People & 1--2 d & 5+ d & Change [95\% CI], $P$ \\", r"\midrule"]
    for name, label in available():
        dr = load(name, "drift")
        for t in TARGETS:
            r = dr[(dr["target"] == t) & (dr["k"] == 1) & (dr["model"] == "Shrunk mean")].iloc[0]
            lines.append(f"{label} & {TITLES[t]} & {int(r['n_people'])} & {r['RMSE 1-2 days']:.1f} & "
                         f"{r['RMSE 5+ days']:.1f} & {r['late_minus_early']:+.1f} [{r['ci_low']:+.1f}, "
                         f"{r['ci_high']:+.1f}], {r['p_value']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PT / "drift.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PT.mkdir(parents=True, exist_ok=True)
    PF.mkdir(parents=True, exist_ok=True)
    rel = pd.concat([reliability(n) for n, _ in available()], ignore_index=True)
    rel.to_csv(TABLES / "reliability.csv", index=False)
    learning_curves(rel)
    comparisons()
    importance()
    drift_figure()
    simulation_figure()
    per_person()
    rmse_tables()
    data_table(rel)
    comparison_table()
    drift_table()
    for p in FIGURES.glob("p2_*.png"):
        shutil.copy2(p, PF / p.name)
    print("figures:", sorted(p.name for p in FIGURES.glob("p2_*.png")))
    print("tables:", sorted(p.name for p in PT.glob("*.tex")))


if __name__ == "__main__":
    main()
