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
                ax.plot(s["k"], s["RMSE"], marker="o", ms=3.5, lw=1.4, color=plotstyle.SERIES[c],
                        label="Linear mixed model" if m == "Mixed effects" else m)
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
    fig, axes = plt.subplots(len(ds), 3, figsize=(7.1, 2.55 * len(ds) + 0.5), squeeze=False, sharey=True)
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
    panels = []
    for name, label in ds:
        imp = load(name, "importance")
        imp = imp[imp["model"] == "Shrunk mean + W+D"]
        sig = imp.groupby("signal")["rmse_increase_mean"].max().sort_values(ascending=False).index.tolist()
        panels.append((label, imp, sig))
    # single column, printed at true size: one panel per dataset, stacked, height in proportion to the signals
    n_sig = [len(sig) for _, _, sig in panels]
    fig, axes = plt.subplots(len(ds), 1, figsize=(3.5, 0.24 * sum(n_sig) + 0.95), squeeze=False,
                             gridspec_kw={"height_ratios": n_sig})
    for row, (label, imp, sig) in enumerate(panels):
        ax = axes[row, 0]
        y = np.arange(len(sig))[::-1]
        for j, t in enumerate(TARGETS):
            d = imp[imp["target"] == t].set_index("signal").reindex(sig)
            ax.barh(y + (1 - j) * 0.26, d["rmse_increase_mean"], height=0.24, xerr=d["rmse_increase_sd"],
                    color=plotstyle.SERIES[j], error_kw={"lw": 0.6, "ecolor": plotstyle.TEXT_2}, label=TITLES[t])
        ax.axvline(0, color=plotstyle.TEXT_2, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sig, fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(label, fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[-1, 0].set_xlabel("RMSE increase when shuffled (mg/dL)", fontsize=7.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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
    fig, axes = plt.subplots(1, len(rhos), figsize=(3.5, 2.0), sharey=True)       # single column, true size
    colors = {"population mean": plotstyle.TEXT_2, "personal mean": plotstyle.SERIES[0],
              "shrunk mean": plotstyle.SERIES[1]}
    for ax, rho in zip(axes, rhos):
        d = sim[np.isclose(sim["rho"], rho)]
        for m, c in colors.items():
            s = d[d["model"] == m].sort_values("k")
            ax.plot(s["k"], s["rmse_theory"], color=c, lw=3, alpha=0.3)
            ax.plot(s["k"], s["rmse_simulated"], marker="o", ms=3.5, lw=1.2, color=c, label=m,
                    ls=":" if m == "population mean" else "-")
        ax.set_title(rf"$\rho$ = {rho}" + "\n" + rf"$k^*$ = {(1 - rho) / rho:.2g}", fontsize=7.5)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.tick_params(labelsize=7)
    axes[1].set_xlabel("calibration days $k$", fontsize=7.5)
    axes[0].set_ylabel("RMSE (total SD)", fontsize=7.5)
    from matplotlib.lines import Line2D
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color="#b9b7b0", lw=3, alpha=0.6))
    lab.append("theory")
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.5, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.4)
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
SHORT = {"GLU": "GLU", "MEAN24": "MEAN24", "SD24": "SD24"}
TABLE_ROWS = [  # (group heading, [(model, label)])
    ("No CGM calibration", [("_null", "Population mean"), ("Population RF", r"Population RF$^{\dagger}$"),
                            ("HbA1c regression", "HbA1c regression")]),
    ("$k$ CGM days, no wearable", [("Personal mean", "Personal mean"), ("Shrunk mean", "Shrunk mean (proposed)"),
                                   ("Shrunk to HbA1c", "Shrunk to HbA1c (proposed)")]),
    ("$k$ CGM days with wearable (W) or diet (D) features",
     [("Population RF + offset", "Population RF + offset"), ("Mixed effects", "Linear mixed model"),
      ("MERF", "MERF"), ("Personal mean + W", "Personal mean + W"), ("Shrunk mean + W", "Shrunk mean + W"),
      ("Shrunk mean + D", "Shrunk mean + D"), ("Shrunk mean + W+D", "Shrunk mean + W+D")]),
]


def _table_k(ks: list[int]) -> list[int]:
    return [ks[0], ks[-1]]


def rmse_table() -> None:
    """One table with both datasets: RMSE at the smallest and largest k (all k are in the learning-curve figure)."""
    ds = available()
    blocks = []
    for name, label in ds:
        res, pr = load(name, "results"), load(name, "predictions")
        ks = _table_k(sorted(res["k"].unique()))
        vals = {}
        for t in TARGETS:
            for k in ks:
                d = res[(res["target"] == t) & (res["k"] == k)].set_index("model")["RMSE"]
                p = pr[(pr["target"] == t) & (pr["k"] == k)]
                d.loc["_null"] = float(np.sqrt(np.mean((p["y"] - p["null"]) ** 2)))
                vals[(t, k)] = d
        blocks.append((label, ks, vals))
    ncol = sum(len(TARGETS) * len(ks) for _, ks, _ in blocks)
    spec = "l" + "@{\\hspace{8pt}}".join("c" * (len(TARGETS) * len(ks)) for _, ks, _ in blocks)
    head1, head2, head3, rules1, rules2 = [], [], [], [], []
    col = 2
    for label, ks, _ in blocks:
        w = len(TARGETS) * len(ks)
        head1.append(rf"\multicolumn{{{w}}}{{c}}{{{label}}}")
        rules1.append(rf"\cmidrule(lr){{{col}-{col + w - 1}}}")
        for t in TARGETS:
            head2.append(rf"\multicolumn{{{len(ks)}}}{{c}}{{{SHORT[t]}}}")
            rules2.append(rf"\cmidrule(lr){{{col}-{col + len(ks) - 1}}}")
            head3 += [f"$k{{=}}{k}$" for k in ks]
            col += len(ks)
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Test RMSE (mg/dL) on the same test days for every number of calibration days $k$, at the "
             r"smallest and largest $k$ of each dataset (every $k$ is shown in Fig.~\ref{fig:curve}). Bold: best in the "
             r"column. $^{\dagger}$The base paper's model.}", r"\label{tab:rmse}",
             r"\begin{tabular}{" + spec + "}", r"\toprule",
             " & " + " & ".join(head1) + r" \\", "".join(rules1),
             " & " + " & ".join(head2) + r" \\", "".join(rules2),
             "Model & " + " & ".join(head3) + r" \\", r"\midrule"]
    best = {(b, t, k): v[(t, k)].min() for b, (_, ks, v) in enumerate(blocks) for t in TARGETS for k in ks}
    for g, (heading, rows) in enumerate(TABLE_ROWS):
        if g:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{ncol + 1}}}{{l}}{{\textit{{{heading}}}}} \\")
        for m, lab in rows:
            cells = []
            for b, (_, ks, v) in enumerate(blocks):
                for t in TARGETS:
                    for k in ks:
                        x = v[(t, k)][m]
                        cells.append(rf"\textbf{{{x:.1f}}}" if np.isclose(x, best[(b, t, k)]) else f"{x:.1f}")
            lines.append(rf"\quad {lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PT / "rmse.tex").write_text("\n".join(lines), encoding="utf-8")


def data_table(rel: pd.DataFrame) -> None:
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.6pt}",
             r"\caption{Test people and days, reliability $\rho=\tau^2/(\tau^2+\sigma^2)$, break-even number of "
             r"calibration days $k^{*}=\sigma^2/\tau^2$, mean shrinkage weight of one day $w_1$, and the share of "
             r"$\tau^2$ explained by HbA1c. Variance components use all people.}",
             r"\label{tab:data}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Data & Target & People & Days & $\rho$ & $k^{*}$ & $w_1$ & HbA1c \\", r"\midrule"]
    for i, (name, label) in enumerate(available()):
        res, pr = load(name, "results"), load(name, "predictions")
        if i:
            lines.append(r"\addlinespace")
        for j, t in enumerate(TARGETS):
            d = res[res["target"] == t].iloc[0]
            r = rel[(rel["dataset"] == name) & (rel["target"] == t)].iloc[0]
            w1 = pr[(pr["target"] == t) & (pr["k"] == pr["k"].min())]["shrink_weight"].mean()
            share = max(r["a1c_share_of_tau2"], 0) * 100
            lines.append(f"{label if j == 0 else ''} & {SHORT[t]} & {int(d['n_people'])} & {int(d['n_test'])} & "
                         f"{r['rho']:.2f} & {r['break_even_days']:.2f} & {w1:.2f} & {share:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PT / "data.tex").write_text("\n".join(lines), encoding="utf-8")


def drift_table() -> None:
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.4pt}",
             r"\caption{Drift after one calibration day, within person: RMSE (mg/dL) 1--2 and 5 or more days after "
             r"calibration in the $n$ people with test days in both, the number whose error grew, and a paired "
             r"Wilcoxon $P$ on per-person squared error (not corrected for multiplicity).}",
             r"\label{tab:drift}", r"\begin{tabular}{l@{\hspace{6pt}}cccc@{\hspace{6pt}}ccc}", r"\toprule",
             r" & \multicolumn{4}{c}{Personal mean} & \multicolumn{3}{c}{Shrunk mean} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
             r"Target ($n$) & 1--2\,d & 5+\,d & Worse & $P$ & 1--2\,d & 5+\,d & $P$ \\", r"\midrule"]
    for i, (name, label) in enumerate(available()):
        dr = load(name, "drift")
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{label}}}}} \\")
        for t in TARGETS:
            d = dr[(dr["target"] == t) & (dr["k"] == 1)].set_index("model")
            a, b = d.loc["Personal mean"], d.loc["Shrunk mean"]
            lines.append(f"\\quad {SHORT[t]} ({int(a['n_people'])}) & "
                         f"{a['RMSE 1-2 days']:.1f} & {a['RMSE 5+ days']:.1f} & {int(a['people_worse_late'])} & "
                         f"{a['p_value']:.2f} & {b['RMSE 1-2 days']:.1f} & {b['RMSE 5+ days']:.1f} & "
                         f"{b['p_value']:.2f} \\\\")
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
    rmse_table()
    data_table(rel)
    drift_table()
    for p in FIGURES.glob("p2_*.png"):
        shutil.copy2(p, PF / p.name)
    print("figures:", sorted(p.name for p in FIGURES.glob("p2_*.png")))
    print("tables:", sorted(p.name for p in PT.glob("*.tex")))


if __name__ == "__main__":
    main()
