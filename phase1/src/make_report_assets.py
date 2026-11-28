"""Turn results/tables/*.csv into LaTeX tables in report/tables and copy figures to report/figures.

Keeps every number in the report identical to what the code produced.
Usage: python -m src.make_report_assets
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from .config import FIGURES, PAPER_REPORTED, ROOT, TABLES

REPORT = ROOT / "report"
RT = REPORT / "tables"
RF = REPORT / "figures"
RT.mkdir(parents=True, exist_ok=True)
RF.mkdir(parents=True, exist_ok=True)

# Supplementary Table 2b of the paper (top-5 random-forest features), transcribed from the supplement PDF.
PAPER_TOP5 = {
    "GLU": ["hr_kurtosis", "night_highAct_hr_median", "lowAct_st_sd", "lowAct_sk_mean", "day_highAct_hr_median"],
    "A1C": ["sk_mean", "lowAct_st_kurtosis", "hr_kurtosis", "rhr_kurtosis", "sk_sd"],
}
TARGET_LABEL = {"GLU": "Fasting glucose (GLU)", "MEAN24": "Mean glucose, 24 h", "SD24": "Glucose SD, 24 h",
                "A1C": "HbA1c (A1C)"}


def tex(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")
            .replace("&", "\\&").replace("#", "\\#").replace("λ", "$\\lambda$").replace("±", "$\\pm$"))


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pval(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name: str, body: str) -> None:
    (RT / f"{name}.tex").write_text(body, encoding="utf-8")


# --------------------------------------------------------------------------------------------- tables
def bigideas_targets():
    per = pd.read_csv(TABLES / "e0_bigideas_participants.csv")
    tg = pd.read_csv(TABLES / "e0_bigideas_targets.csv", index_col=0)
    rows_p = [("Days recorded", per["days_recorded"], 1), ("Minutes with HR (\\%)", per["hr_coverage"] * 100, 0),
              ("Heart rate (bpm)", per["hr_mean"], 1), ("Resting HR (bpm)", per["rhr_mean"], 1),
              ("EDA ($\\mu$S)", per["eda_mean"], 2), ("Skin temperature (\\textdegree C)", per["temp_mean"], 1),
              ("Steps per day (proxy)", per["steps_per_day"], 0), ("CGM glucose (mg/dL)", per["glucose_mean"], 1),
              ("HbA1c (\\%)", per["HbA1c"], 2)]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{BIG IDEAs substitute dataset after preprocessing. Left: per-participant averages "
             r"(mean, SD and range over the 16 participants). Right: visit-level targets (07:00 visits).}",
             r"\label{tab:bigideas}",
             r"\begin{tabular}{lrrr@{\hspace{1.2em}}lrrrr}", r"\toprule",
             r"Participant level & Mean & SD & Range & Target & Visits & People & Mean & SD \\", r"\midrule"]
    trows = [(TARGET_LABEL[k], tg.loc[k]) for k in ["GLU", "A1C", "MEAN24", "SD24"]]
    for i, (lab, s, d) in enumerate(rows_p):
        left = f"{lab} & {s.mean():.{d}f} & {s.std():.{d}f} & {s.min():.{d}f}--{s.max():.{d}f}"
        if i < len(trows):
            n, r = trows[i]
            right = f"{n} & {int(r['visits'])} & {int(r['participants'])} & {r['mean']:.2f} & {r['sd']:.2f}"
        else:
            right = " & & & & "
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("bigideas_targets", "\n".join(lines))


def e1_tables():
    c = pd.read_csv(TABLES / "e1_cohort_summary.csv")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E1 -- Stanford public Basis data after preprocessing, next to the paper's iPOP wearable "
             r"cohort (paper Suppl.\ Table~1c). Steps are our calibrated proxy (\cref{sec:prep}).}",
             r"\label{tab:e1cohort}", r"\begin{tabular}{lll}", r"\toprule",
             r"Quantity & This study (public data) & Paper (iPOP) \\", r"\midrule"]
    for _, r in c.iterrows():
        lines.append(f"{tex(r['quantity'])} & {tex(r['this_study_public_basis'])} & {tex(r['paper_SuppTable1c'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e1_cohort", "\n".join(lines))

    v = pd.read_csv(TABLES / "e1_visit_table.csv")
    lines = [r"\begin{table}[t]", r"\centering\footnotesize",
             r"\caption{E1 -- Resting heart rate (wRHR, bpm) and resting skin temperature (wRTemp, \textdegree F) "
             r"measured 07:00--09:00 over the 7, 14 or 30 days before a visit, by resting definition (no steps for $w$ "
             r"minutes). \emph{Ours}: pseudo-visits every 30 days in the public Basis data, with the pooled SD split into "
             r"the average within-person SD and the SD of person means (between). \emph{Paper}: Fig.~1 source data from real "
             r"clinic visits, with the clinic heart-rate (cHR) SD for reference. $n$ = visits.}",
             r"\label{tab:e1visits}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{rr r rrrr rrr rr rr}", r"\toprule",
             r" & & & \multicolumn{4}{c}{wRHR, ours} & \multicolumn{3}{c}{paper} & \multicolumn{2}{c}{wRTemp, ours} & "
             r"\multicolumn{2}{c}{wRTemp, paper} \\",
             r"\cmidrule(lr){4-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}",
             r"$w$ & days & $n$ & median & SD & within & between & wRHR med. & wRHR SD & cHR SD & median & SD & median & SD \\",
             r"\midrule"]
    for _, r in v.iterrows():
        lines.append(f"{int(r['rest_window'])} & {int(r['days_prior'])} & {int(r['n_obs'])} & {r['wRHR_median']:.1f} & "
                     f"{r['wRHR_sd']:.2f} & {r['wRHR_within_sd']:.2f} & {r['wRHR_between_sd']:.2f} & "
                     f"{r['p_wRHR_median']:.1f} & {r['p_wRHR_sd']:.2f} & {r['p_cHR_sd']:.2f} & "
                     f"{r['wRTemp_median']:.1f} & {r['wRTemp_sd']:.2f} & {r['p_wRTemp_median']:.1f} & {r['p_wRTemp_sd']:.2f} \\\\")
    lines += [r"\midrule",
              f"\\multicolumn{{4}}{{l}}{{mean variance over the 9 rows (bpm$^2$)}} & {np.mean(v['wRHR_sd']**2):.1f} & "
              f"{np.mean(v['wRHR_within_sd']**2):.1f} & {np.mean(v['wRHR_between_sd']**2):.1f} & & "
              f"{np.mean(v['p_wRHR_sd']**2):.1f} & {np.mean(v['p_cHR_sd']**2):.1f} & & & & \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e1_visits", "\n".join(lines))


SHORT = {"wVS RF (153 features)": "wVS random forest (153)", "wVS Lasso lambda.min + OLS": "wVS Lasso $\\lambda_{\\min}$ + OLS",
         "wVS Lasso lambda.1se + OLS": "wVS Lasso $\\lambda_{1se}$ + OLS", "wVS univariate: mean wRHR": "wVS univariate: wRHR",
         "wVS univariate: mean wRTemp": "wVS univariate: wRTemp", "wVS bivariate: wRHR + wRTemp": "wVS bivariate: wRHR + wRTemp",
         "wVS multivariate: means + SDs": "wVS multivariate: means + SDs",
         "Snapshot vitals linear (cVS analogue)": "Snapshot vitals, linear (cVS analogue)",
         "Snapshot vitals RF (cVS analogue)": "Snapshot vitals, RF (cVS analogue)"}


def e2_tables():
    r = pd.read_csv(TABLES / "e2_results.csv")
    nb = int(r["n_boot"].max())
    lines = [r"\begin{table}[p]", r"\centering\small",
             r"\caption{E2 -- Leave-one-person-out accuracy on BIG IDEAs (24-h window). $R$: point estimate of "
             r"\cref{eq:R} on the original data. Boot.: mean $\pm$ SD of $R$ over " + str(nb) +
             r" bootstrap replicates (the quantity the paper reports) and 95\% interval. $P$: share of replicates with "
             r"$R=0$, Bonferroni-corrected over four targets. Best $R$ per target in bold.}",
             r"\label{tab:e2}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & $R$ & Boot.\ mean $\pm$ SD & 95\% interval & $P$ \\", r"\midrule"]
    for t in ["GLU", "A1C", "MEAN24", "SD24"]:
        d = r[r["target"] == t]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{TARGET_LABEL[t]}}} "
                     f"($n$ = {int(d['n_obs'].iloc[0])} visits, {int(d['n_people'].iloc[0])} people)}} \\\\")
        best = d["r_point"].max()
        for _, x in d.iterrows():
            rp = f"\\textbf{{{x['r_point']:.3f}}}" if x["r_point"] == best and best > 0 else f"{x['r_point']:.3f}"
            lines.append(f"\\quad {SHORT[x['model']]} & {rp} & {x['r_mean']:.3f} $\\pm$ {x['r_sd']:.3f} & "
                         f"[{x['ci_low']:.2f}, {x['ci_high']:.2f}] & {pval(x['p_bonferroni'])} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e2_results", "\n".join(lines))

    w = pd.read_csv(TABLES / "e2_wilcoxon.csv")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E2 -- Paired two-sided Wilcoxon signed-rank tests on per-participant MSE, pooled over the four "
             r"targets (16 participants $\times$ 4 targets). ``RF better'' counts pairs where the random forest has the "
             r"lower error.}", r"\label{tab:e2wilcoxon}", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Random forest (153 features) vs. & Pairs & RF better & $P$ \\", r"\midrule"]
    for _, x in w.iterrows():
        other = x["comparison"].replace("wVS RF vs ", "")
        lines.append(f"{SHORT.get(other, tex(other))} & {int(x['n_pairs'])} & {int(x['rf_better_in'])} & {pval(x['p_value'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e2_wilcoxon", "\n".join(lines))

    imp = pd.read_csv(TABLES / "e2_rf_importance.csv")
    sel = pd.read_csv(TABLES / "e2_lasso_selection.csv")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E2 -- Top-5 random-forest features (mean impurity importance over LOPOCV folds) for the two targets "
             r"shared with the paper, next to the paper's top-5 (Suppl.\ Table~2b). The last column shows the features "
             r"the Lasso ($\lambda_{1se}$) selected most often across the 16 folds.}",
             r"\label{tab:e2features}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{rlll}", r"\toprule",
             r"Rank & Ours: random forest & Paper: random forest & Ours: Lasso (folds selected) \\", r"\midrule"]
    for t in ["GLU", "A1C"]:
        top = imp[imp["target"] == t].nlargest(5, "importance")["feature"].tolist()
        ls = sel[(sel["target"] == t) & (sel["rule"] == "lasso_1se")].nlargest(5, "selected_in_folds")
        ls = [f"{tex(a)} ({int(b)})" if b > 0 else "--" for a, b in zip(ls["feature"], ls["selected_in_folds"])]
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{TARGET_LABEL[t]}}}}} \\\\")
        for k in range(5):
            mark = r"$^\ast$" if top[k] in PAPER_TOP5[t] else ""
            lines.append(f"{k+1} & \\texttt{{{tex(top[k])}}}{mark} & \\texttt{{{tex(PAPER_TOP5[t][k])}}} & {ls[k]} \\\\")
    lines += [r"\bottomrule", r"\multicolumn{4}{l}{\footnotesize $^\ast$ also in the paper's top 5 for the same lab.}",
              r"\end{tabular}", r"\end{table}"]
    write("e2_features", "\n".join(lines))

    vp = pd.read_csv(TABLES / "e2_vs_paper.csv")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Comparison with the paper for the two labs present in both studies. Paper: Fig.~3a source data "
             r"(bootstrap mean $R$ $\pm$ SD and Bonferroni $P$ over 44 labs, iPOP cohort, clinic vitals for cVS). Ours: "
             r"BIG IDEAs, snapshot vitals in place of clinic vitals, Bonferroni over 4 targets. Different data -- compare "
             r"direction and size, not exact values.}",
             r"\label{tab:vspaper}", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Lab & Model & Paper $R$ & Paper $P$ & Ours $R$ (boot.) & Ours $P$ \\", r"\midrule"]
    names = {"wVS RF (153 features)": "wVS random forest", "Snapshot vitals RF (cVS analogue)": "cVS random forest",
             "Snapshot vitals linear (cVS analogue)": "cVS bivariate linear"}
    for _, x in vp.iterrows():
        lines.append(f"{x['target']} & {names[x['model']]} & {x['paper_R']:.3f} $\\pm$ {x['paper_SD']:.3f} & "
                     f"{pval(x['paper_P'])} & {x['ours_R_mean']:.3f} $\\pm$ {x['ours_SD']:.3f} & {pval(x['ours_P_bonf'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e2_vs_paper", "\n".join(lines))

    c = pd.read_csv(TABLES / "e2_controls.csv")
    what = {"person_mean_hr": "Person's mean heart rate (all their data)", "snap_hr": "Snapshot HR before the visit",
            "A1C_shuffled": "HbA1c, shuffled across visits"}
    mlab = {"rf": "Random forest (153)", "lasso_1se": "Lasso $\\lambda_{1se}$ + OLS"}
    expect = {"positive": "$R>0$", "negative": "$R=0$"}
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E2 -- Pipeline controls: the same LOPOCV code and 153 features, applied to targets whose answer "
             r"is known. Positive controls are functions of the wearable signal, so a working pipeline must find them. The "
             r"negative control has no link to the features. Pearson $r$ is shown to illustrate why the paper uses "
             r"\cref{eq:R}: with leave-one-person-out, a target with no signal gives a strongly \emph{negative} $r$.}",
             r"\label{tab:e2controls}", r"\begin{tabular}{lllrrr}", r"\toprule",
             r"Control & Target & Model & Visits & $R$ & Pearson $r$ \\", r"\midrule"]
    for _, x in c.iterrows():
        lines.append(f"{x['control']} ({expect[x['control']]}) & {what[x['target']]} & {mlab[x['model']]} & "
                     f"{int(x['n_obs'])} & {x['R']:.3f} & {x['pearson_r']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e2_controls", "\n".join(lines))


def e2_compact_table():
    """One-glance E2 table for the short report: models x targets, point R and bootstrap mean, plus paper values."""
    r = pd.read_csv(TABLES / "e2_results.csv")
    vp = pd.read_csv(TABLES / "e2_vs_paper.csv")
    order = [("wVS RF (153 features)", "Random forest, 153 features"),
             ("wVS Lasso lambda.min + OLS", r"Lasso $\lambda_{\min}$ + OLS"),
             ("wVS Lasso lambda.1se + OLS", r"Lasso $\lambda_{1se}$ + OLS"),
             ("wVS univariate: mean wRHR", "Linear: wRHR"),
             ("wVS univariate: mean wRTemp", "Linear: wRTemp"),
             ("wVS bivariate: wRHR + wRTemp", "Linear: wRHR + wRTemp"),
             ("wVS multivariate: means + SDs", "Linear: means + SDs"),
             ("Snapshot vitals linear (cVS analogue)", "Snapshot vitals, linear (cVS)"),
             ("Snapshot vitals RF (cVS analogue)", "Snapshot vitals, RF (cVS)")]
    targets = ["GLU", "A1C", "MEAN24", "SD24"]
    nb = int(r["n_boot"].max())
    n = {t: int(r.loc[r["target"] == t, "n_obs"].iloc[0]) for t in targets}
    pmax = r["p_bonferroni"].min()
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E2 -- Leave-one-person-out $R$ on BIG IDEAs (16 people, 24-hour window). Each cell: point $R$ "
             r"on the original data, with the bootstrap mean over " + str(nb) + r" replicates in brackets. Every "
             r"Bonferroni-corrected $P$ is " + ("1" if pmax == 1 else f"$\\geq${pmax:.2f}") + r". Grey rows: the "
             r"paper's values for the same lab (iPOP, Fig.~3a source data, mean over 1,000 replicates).}",
             r"\label{tab:e2}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & GLU & A1C & MEAN24 & SD24 \\",
             " & ".join([r"\footnotesize visits"] + [rf"\footnotesize {n[t]}" for t in targets]) + r" \\", r"\midrule"]
    for key, lab in order:
        cells = []
        for t in targets:
            x = r[(r["target"] == t) & (r["model"] == key)].iloc[0]
            pt = f"{x['r_point']:.2f}"
            cells.append((rf"\textbf{{{pt}}}" if x["r_point"] > 0 else pt) + f" ({x['r_mean']:.2f})")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for key, lab in [("wVS RF (153 features)", "Paper: random forest (wVS)"),
                     ("Snapshot vitals linear (cVS analogue)", "Paper: clinic vitals, linear (cVS)")]:
        cells = []
        for t in targets:
            p = vp[(vp["target"] == t) & (vp["model"] == key)]
            cells.append(f"{p['paper_R'].iloc[0]:.2f}" if len(p) else "--")
        lines.append(r"\rowcolor{black!6}" + f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e2_compact", "\n".join(lines))


def e3_table():
    r = pd.read_csv(TABLES / "e3_time_windows.csv")
    wins = ["1 day", "3 days", "5 days", "all prior"]
    nb = int(r["n_boot"].max())
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E3 -- $R$ (bootstrap mean over " + str(nb) + r" replicates) when the 153 features are computed on "
             r"windows of different length. Same visits for every window (visits with $\geq$5 days of earlier data, "
             f"{int(r['n_people'].max())} people). Bold: highest value in the row. Differences between windows are at "
             f"most {r.groupby(['target', 'model'])['r_mean'].agg(lambda v: v.max() - v.min()).max():.2f}, smaller "
             f"than the bootstrap SD of the windows compared ({r['r_sd'].min():.2f}--{r['r_sd'].max():.2f}). No $R$ "
             f"is significant (smallest raw $P$ = {r['p_raw'].min():.2f}, before correction).}}",
             r"\label{tab:e3}", r"\begin{tabular}{ll" + "r" * len(wins) + "r}", r"\toprule",
             r"Target & Model & " + " & ".join(wins) + r" & $n$ \\", r"\midrule"]
    for t in ["GLU", "A1C", "MEAN24", "SD24"]:
        for m in ["Random forest", "Lasso (lambda.1se) + OLS"]:
            d = r[(r["target"] == t) & (r["model"] == m)].set_index("window")
            vals = [d.loc[w, "r_mean"] for w in wins]
            best = max(vals)
            cells = [f"\\textbf{{{v:.3f}}}" if v == best and best > 0 else f"{v:.3f}" for v in vals]
            mlab = "Random forest" if m == "Random forest" else "Lasso $\\lambda_{1se}$ + OLS"
            lines.append(f"{t} & {mlab} & " + " & ".join(cells) + f" & {int(d['n_obs'].iloc[0])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e3_windows", "\n".join(lines))


def e4_table():
    r = pd.read_csv(TABLES / "e4_personalized.csv")
    w = pd.read_csv(TABLES / "e4_wilcoxon.csv")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E4 -- Personalised vs.\ population models. Each visit with $\geq$2 earlier visits of the same "
             r"person is predicted using only earlier data of that person. $R$ with 95\% bootstrap interval (1,000 "
             r"resamples of held-out predictions) and variance explained ($R^2$). $P$: paired Wilcoxon test on "
             r"per-person MSE against the population random forest.}",
             r"\label{tab:e4}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & $R$ & 95\% interval & $R^2$ (\%) & $P$ vs.\ population \\", r"\midrule"]
    for t in ["GLU", "MEAN24", "SD24"]:
        d = r[r["target"] == t]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{TARGET_LABEL[t]}}} ($n$ = {int(d['n_test'].iloc[0])} visits, "
                     f"{int(d['n_people'].iloc[0])} people)}} \\\\")
        for _, x in d.iterrows():
            p = w[(w["target"] == t) & (w["comparison"] == f"{x['model']} vs Population RF")]["p_value"]
            lines.append(f"\\quad {tex(x['model'])} & {x['R']:.3f} & [{x['ci_low']:.2f}, {x['ci_high']:.2f}] & "
                         f"{x['pct_var_explained']:.1f} & {pval(p.iloc[0]) if len(p) else '--'} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("e4_personalized", "\n".join(lines))


def e5_table():
    r = pd.read_csv(TABLES / "e5_cca.csv").iloc[0]
    ly = pd.read_csv(TABLES / "e5_cca_target_loadings.csv")
    lx = pd.read_csv(TABLES / "e5_cca_feature_loadings.csv").head(5)
    p3d = pd.read_excel(PAPER_REPORTED / "source_data_fig3.xlsx", sheet_name="Fig. 3d", header=None, skiprows=1,
                        names=["group", "R", "SD", "P"])
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{E5 -- Penalised CCA between the 153 wearable features and the four glycaemic targets "
             r"(LOPOCV, penalties by inner LOPOCV), next to the paper's six lab groups (Fig.~3d source data, iPOP labs). "
             r"$R$ = correlation of the held-out canonical variates; ours is the mean $\pm$ SD over "
             + str(int(r["n_boot"])) + r" bootstrap replicates, and our $P$ is the share of replicates with $R\leq0$ "
             r"(a single test, so no correction). Loadings are from a full-data fit with the most "
             r"often chosen penalties (" + tex(r["penalties_most_chosen"]) + r").}",
             r"\label{tab:e5}", r"\begin{tabular}{lrr@{\hspace{2em}}lr}", r"\toprule",
             r"Lab group & $R$ (mean $\pm$ SD) & $P$ & Ours: loadings & \\", r"\midrule"]
    left = [(f"Ours: glycaemic ($n$ = {int(r['n_obs'])}, {int(r['n_people'])} people)",
             f"{r['boot_mean']:.3f} $\\pm$ {r['boot_sd']:.3f}", pval(r["p_raw"]))]
    left += [(f"Paper: {g}", f"{x:.3f} $\\pm$ {s:.3f}", pval(p)) for g, x, s, p in p3d.itertuples(index=False)]
    right = [(tex(t), f"{v:+.2f}") for t, v in ly.itertuples(index=False)]
    right += [(r"\texttt{" + tex(t) + "}", f"{v:+.2f}") for t, v in lx.itertuples(index=False)]
    for i in range(max(len(left), len(right))):
        a = " & ".join(left[i]) if i < len(left) else " & & "
        b = " & ".join(right[i]) if i < len(right) else " & "
        lines.append(f"{a} & {b} \\\\")
    lines += [r"\bottomrule", r"\multicolumn{5}{l}{\footnotesize Loadings: first four rows are the targets, then "
              r"the five largest feature loadings (" + str(int(r["n_nonzero_x"])) + r" non-zero).}",
              r"\end{tabular}", r"\end{table}"]
    write("e5_cca", "\n".join(lines))


def copy_figures():
    for p in FIGURES.glob("*.png"):
        shutil.copy2(p, RF / p.name)


def main():
    steps = [("bigideas", bigideas_targets), ("e1", e1_tables), ("e2", e2_tables), ("e2 compact", e2_compact_table),
             ("e3", e3_table),
             ("e4", e4_table), ("e5", e5_table), ("figures", copy_figures)]
    for name, fn in steps:
        try:
            fn()
            print(f"{name}: ok")
        except FileNotFoundError as e:
            print(f"{name}: skipped (missing {e.filename})")


if __name__ == "__main__":
    main()
