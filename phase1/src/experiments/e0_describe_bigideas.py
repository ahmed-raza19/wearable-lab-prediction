"""E0 - Describe the BIG IDEAs substitute dataset (report Section "Dataset") and plot one example day.

Outputs: results/tables/e0_bigideas_summary.csv, e0_bigideas_targets.csv, e0_step_proxy.csv,
         results/figures/e0_example_day.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import plotstyle
from ..bigideas_dataset import TARGETS, build_table, demographics, load_glucose, load_minutes, participants
from ..config import FIGURES, TABLES


def main() -> None:
    pids = participants()
    demo = demographics()
    rows = []
    for p in pids:
        m = load_minutes(p)
        g = load_glucose(p)
        rows.append({"subject": p, "sex": demo.loc[p, "Gender"], "HbA1c": demo.loc[p, "HbA1c"],
                     "days_recorded": (m.index.max() - m.index.min()).total_seconds() / 86400,
                     "hr_coverage": m["hr"].notna().mean(), "hr_mean": m["hr"].mean(), "eda_mean": m["gsr"].mean(),
                     "temp_mean": m["sk"].mean(), "steps_per_day": m["st"].mean() * 1440,
                     "rhr_mean": m["rhr"].mean(), "glucose_mean": g.mean(), "glucose_sd": g.std(),
                     "glucose_readings": len(g)})
    per = pd.DataFrame(rows)
    per.to_csv(TABLES / "e0_bigideas_participants.csv", index=False)
    summ = per.drop(columns=["subject", "sex"]).describe().T[["mean", "std", "min", "max"]]
    summ.loc["female (n)"] = [(per["sex"].str.upper() == "FEMALE").sum(), np.nan, np.nan, np.nan]
    summ.to_csv(TABLES / "e0_bigideas_summary.csv")
    print(summ.round(2).to_string())

    # Step-proxy distribution: share of minutes at each cadence (for the high-activity threshold).
    st = pd.concat([load_minutes(p)["st"] for p in pids]).dropna()
    bins = [-0.5, 0.5, 10, 30, 60, 100, 1e9]
    lab = ["0", "1-10", "11-30", "31-60", "61-100", ">100"]
    dist = pd.cut(st, bins=bins, labels=lab).value_counts(normalize=True).reindex(lab)
    dist.rename("share_of_minutes").to_csv(TABLES / "e0_step_proxy.csv")
    print(dist.round(4).to_string())

    t = build_table(hours=24)
    tgt = pd.DataFrame({k: {"visits": t[k].notna().sum(), "participants": t.dropna(subset=[k])["subject"].nunique(),
                            "mean": t[k].mean(), "sd": t[k].std(), "min": t[k].min(), "max": t[k].max()}
                        for k in TARGETS}).T
    tgt.to_csv(TABLES / "e0_bigideas_targets.csv")
    print(tgt.round(2).to_string())
    print(f"visits with food logged within 3 h before 07:00: {int(t['ate_before_visit'].sum())}")
    plot_example(pids[0])


def plot_example(pid: str) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    m = load_minutes(pid)
    g = load_glucose(pid)
    day = m.index.min().normalize() + pd.Timedelta(days=2)
    lo, hi = day + pd.Timedelta(hours=7), day + pd.Timedelta(hours=31)
    w = m.loc[lo:hi]
    gg = g.loc[lo:hi]
    fig, axes = plt.subplots(5, 1, figsize=(7.2, 5.6), sharex=True)
    axes[0].plot(w.index, w["hr"], lw=0.8, color=plotstyle.SERIES[0], label="all minutes")
    axes[0].plot(w.index, w["rhr"], lw=0, marker=".", ms=1.5, color=plotstyle.SERIES[6], label="resting minutes")
    axes[0].set_ylabel("HR (bpm)", fontsize=7)
    axes[0].legend(loc="upper right", fontsize=6, ncol=2)
    for ax, (c, lab, ci) in zip(axes[1:3], [("gsr", "EDA (µS)", 2), ("sk", "skin temp (°C)", 1)]):
        ax.plot(w.index, w[c], lw=0.8, color=plotstyle.SERIES[ci])
        ax.set_ylabel(lab, fontsize=7)
    axes[3].bar(w.index, w["st"], width=1 / 1440, color=plotstyle.SERIES[3])
    axes[3].set_ylabel("steps/min (proxy)", fontsize=7)
    axes[4].plot(gg.index, gg.values, lw=1.2, color=plotstyle.TEXT)
    axes[4].set_ylabel("CGM glucose (mg/dL)", fontsize=7)
    for ax in axes:
        ax.axvline(hi, color=plotstyle.TEXT_2, ls="--", lw=1)
    axes[0].set_title(f"Participant {pid}: the 24 h of watch data used for the visit at 07:00 (dashed line)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURES / "e0_example_day.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
