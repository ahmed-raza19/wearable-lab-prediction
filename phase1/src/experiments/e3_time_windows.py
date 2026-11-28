"""E3 - Does the length of the monitoring window matter? (paper Fig. 4a and Extended Data Fig. 2a)

The paper recomputes the wVS features on 1 day, 3 days, 1 week, 1 month and all data before each clinic visit.
BIG IDEAs participants wore the devices for only 8-10 days, so the windows here are 1 day, 3 days, 5 days and
all prior data. To compare windows fairly, every window is evaluated on the same visits: those with at least
5 days of earlier recording.

Usage: python -m src.experiments.e3_time_windows --n-boot 100   (add --plots-only to redraw the figure)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .. import plotstyle
from ..bigideas_dataset import TARGETS, build_table
from ..config import FIGURES, SEED, TABLES
from ..evaluation import evaluate
from ..features import FEATURES_153

WINDOWS = {"1 day": 24, "3 days": 72, "5 days": 120, "all prior": None}
MIN_PRIOR_H = 120


def run(n_boot: int) -> None:
    tables = {name: build_table(hours=h, min_prior_hours=MIN_PRIOR_H) for name, h in WINDOWS.items()}
    keys = None
    for t in tables.values():
        k = set(zip(t["subject"], t["visit"]))
        keys = k if keys is None else keys & k
    rows = []
    for target in TARGETS:
        for wname, t in tables.items():
            d = t[[(s, v) in keys for s, v in zip(t["subject"], t["visit"])]].dropna(subset=[target])
            d = d.sort_values(["subject", "visit"]).reset_index(drop=True)
            X, y, g = d[FEATURES_153].to_numpy(float), d[target].to_numpy(), d["subject"].to_numpy()
            for kind, label in [("rf", "Random forest"), ("lasso_1se", "Lasso (lambda.1se) + OLS")]:
                res, _ = evaluate(kind, X, y, g, n_boot=n_boot, seed=SEED)
                rows.append({"target": target, "window": wname, "model": label, **res.__dict__})
                print(f"{target:6s} {wname:9s} {label:20s} R={res.r_point:.3f} boot={res.r_mean:.3f}+/-{res.r_sd:.3f}"
                      f" n={res.n_obs}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e3_time_windows.csv", index=False)
    plot(res)


def plot(res: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    titles = {"GLU": "Fasting glucose", "MEAN24": "Mean glucose 24 h", "SD24": "Glucose SD 24 h", "A1C": "HbA1c"}
    models = {"Random forest": "Random forest", "Lasso (lambda.1se) + OLS": r"Lasso ($\lambda_{1se}$) + OLS"}
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(7.4, 2.7), sharey=True)
    x = np.arange(len(WINDOWS))
    for ax, t in zip(axes, TARGETS):
        for i, (m, mlab) in enumerate(models.items()):
            d = res[(res["target"] == t) & (res["model"] == m)].set_index("window").loc[list(WINDOWS)]
            off = (i - 0.5) * 0.14
            ax.errorbar(x + off, d["r_mean"], yerr=[(d["r_mean"] - d["ci_low"]).clip(lower=0),
                                                    (d["ci_high"] - d["r_mean"]).clip(lower=0)],
                        marker="o", ms=4, lw=1.6, elinewidth=1, capsize=0, color=plotstyle.SERIES[i], label=mlab)
        ax.set_xticks(x)
        ax.set_xticklabels(list(WINDOWS), rotation=30)
        ax.set_title(titles[t])
    axes[0].set_ylabel("R (bootstrap mean, 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=((x0 + x1) / 2, 0.0))
    fig.savefig(FIGURES / "e3_time_windows.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--plots-only", action="store_true", help="redraw the figure from the saved CSV")
    a = ap.parse_args()
    if a.plots_only:
        plot(pd.read_csv(TABLES / "e3_time_windows.csv"))
    else:
        run(a.n_boot)
