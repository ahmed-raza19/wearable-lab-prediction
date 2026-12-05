"""Secondary analyses added after the main results; they use only saved outputs and refit no model.

1. Pooled two-cohort test of the planned comparisons. For each person, x = log(MSE_a / MSE_b) on the fixed-design
   test days; the log ratio has no units, so the two cohorts can be combined. The statistic is the sum of the two
   cohort means (each cohort weighted equally, so BIG IDEAs is not swamped by the larger CGMacros). Its null
   distribution comes from flipping the sign of x at random within each cohort (Monte Carlo, two-sided). The test is
   run for the k shared by both cohorts (1, 2, 3), and Holm's correction is applied within each planned comparison over
   the three targets and three values of k (9 tests per family), as in the main analysis. The per-cohort effect is the
   typical change in a person's RMSE, exp(mean(x) / 2) - 1.

2. Theory check of the HbA1c prior. Under eq. (3) of the paper, the expected squared error of the shrunk mean after k
   days is sigma2 + t2 sigma2 / (k t2 + sigma2), where t2 is the between-person variance the prior leaves unexplained:
   tau2 for the population mean, tau2_given_a1c for the HbA1c line. The predicted RMSE gain of the HbA1c prior is the
   difference of the two square roots; it is compared with the observed gain on the test days.

Usage (from the phase2 folder, after p2.personalise and p2.figures, which writes reliability.csv):
  python -m p2.pooled        -> results/tables/pooled_comparisons.csv, a1c_prior_theory.csv, paper/tables/pooled.tex
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import PAPER, TABLES
from .models import SEED
from .personalise import COMPARISONS, holm

COHORTS = ["bigideas", "cgmacros"]
TARGETS = ["GLU", "MEAN24", "SD24"]
N_DRAWS = 100_000


def log_mse_ratio(pr: pd.DataFrame, a: str, b: str) -> np.ndarray:
    """Per-person log(MSE_a / MSE_b) over the rows of ``pr`` (one target, one k, one cohort)."""
    mse = pr.assign(a=(pr[a] - pr["y"]) ** 2, b=(pr[b] - pr["y"]) ** 2).groupby("subject")[["a", "b"]].mean()
    return np.log(mse["a"] / mse["b"]).to_numpy()


def sign_flip_p(xs: list[np.ndarray], n_draws: int = N_DRAWS, seed: int = SEED, chunk: int = 10_000) -> float:
    """Two-sided P of sum(mean(x) over groups) under random sign flips within each group (Monte Carlo)."""
    rng = np.random.default_rng(seed)
    observed = abs(sum(float(np.mean(x)) for x in xs))
    hits, done = 0, 0
    while done < n_draws:
        n = min(chunk, n_draws - done)
        stat = np.zeros(n)
        for x in xs:
            stat += (rng.choice([-1.0, 1.0], size=(n, len(x))) * x).mean(axis=1)
        hits += int(np.sum(np.abs(stat) >= observed - 1e-12))
        done += n
    return (1 + hits) / (1 + n_draws)


def rmse_change(x: np.ndarray) -> float:
    """Typical relative change in a person's RMSE (geometric mean of RMSE_a / RMSE_b, minus 1)."""
    return float(np.exp(np.mean(x) / 2) - 1)


def pooled_comparisons(n_draws: int = N_DRAWS, seed: int = SEED) -> pd.DataFrame:
    preds = {c: pd.read_csv(TABLES / f"{c}_predictions.csv", dtype={"subject": str}) for c in COHORTS}
    shared = sorted(set.intersection(*(set(p["k"].unique()) for p in preds.values())))
    rows = []
    for question, a, b in COMPARISONS:
        for t in TARGETS:
            for k in shared:
                xs = {c: log_mse_ratio(p[(p["target"] == t) & (p["k"] == k)], a, b) for c, p in preds.items()}
                row = {"question": question, "model_a": a, "model_b": b, "target": t, "k": int(k)}
                for c, x in xs.items():
                    row[f"n_{c}"] = len(x)
                    row[f"rmse_change_{c}"] = rmse_change(x)
                row["p_value"] = sign_flip_p(list(xs.values()), n_draws, seed)
                rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("question", group_keys=False)["p_value"].apply(holm)
    return out


def a1c_prior_theory() -> pd.DataFrame:
    rel = pd.read_csv(TABLES / "reliability.csv")
    rows = []
    for r in rel.itertuples():
        res = pd.read_csv(TABLES / f"{r.dataset}_results.csv")
        res = res[res["target"] == r.target].set_index(["model", "k"])["RMSE"]
        for k in sorted(res.index.get_level_values("k").unique()):
            def rmse(t2: float) -> float:
                return float(np.sqrt(r.sigma2 + t2 * r.sigma2 / (k * t2 + r.sigma2)))
            rows.append({"dataset": r.dataset, "target": r.target, "k": int(k),
                         "predicted_gain": rmse(r.tau2) - rmse(r.tau2_given_a1c),
                         "observed_gain": res[("Shrunk mean", k)] - res[("Shrunk to HbA1c", k)]})
    return pd.DataFrame(rows)


TABLE_ROWS = [("RQ1 calibration vs population", "Personal mean vs.\\ population RF (RQ1)"),
              ("RQ5 calibration vs HbA1c", "Shrunk mean vs.\\ HbA1c regression (RQ5)")]


def _p(p: float) -> str:
    s = "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")
    return rf"\textbf{{{s}}}" if p < 0.05 else s


def pooled_table(pooled: pd.DataFrame, k_effect: int = 3) -> None:
    """LaTeX table for the paper: per-cohort effect at ``k_effect`` and the pooled Holm P at every shared k."""
    ks = sorted(pooled["k"].unique())
    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Pooled secondary analysis (added after the main results): typical change in a person's RMSE "
             rf"at $k={k_effect}$, and Holm-adjusted $P$ of a cohort-stratified sign-flip test.}}",
             r"\label{tab:pooled}",
             r"\begin{tabular}{l" + "r" * 2 + "c" * len(ks) + "}", r"\toprule",
             rf" & \multicolumn{{2}}{{c}}{{Change at $k={k_effect}$}} & \multicolumn{{{len(ks)}}}{{c}}{{Pooled "
             r"$P_{\text{Holm}}$} \\",
             rf"\cmidrule(lr){{2-3}}\cmidrule(lr){{4-{3 + len(ks)}}}",
             "Target & BIG IDEAs & CGMacros & " + " & ".join(f"$k={k}$" for k in ks) + r" \\", r"\midrule"]
    for i, (q, label) in enumerate(TABLE_ROWS):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{3 + len(ks)}}}{{l}}{{\textit{{{label}}}}} \\")
        for t in TARGETS:
            d = pooled[(pooled["question"] == q) & (pooled["target"] == t)].set_index("k")
            eff = [f"${100 * d.loc[k_effect, f'rmse_change_{c}']:+.0f}$\\%" for c in COHORTS]
            lines.append(rf"\quad {t} & " + " & ".join(eff) + " & " + " & ".join(_p(d.loc[k, "p_holm"]) for k in ks)
                         + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tables" / "pooled.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    pooled = pooled_comparisons()
    pooled.to_csv(TABLES / "pooled_comparisons.csv", index=False)
    pooled_table(pooled)
    theory = a1c_prior_theory()
    theory.to_csv(TABLES / "a1c_prior_theory.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(pooled.round(4).to_string(index=False))
        print(theory.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
