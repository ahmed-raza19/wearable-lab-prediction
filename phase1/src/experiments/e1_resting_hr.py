"""E1 - Resting heart rate and skin temperature from the watch (paper Fig. 1c-e, Extended Data Fig. 1a).

Data: the public Stanford Basis watch files (per-minute summaries from ``src.data.stanford_basis``).
The release has no step counts and no clinic visits, so two substitutions are made (both documented in the report):

1. Step proxy. A second is "active" when the Basis accelerometer magnitude exceeds a threshold T; one active
   second is counted as 100/60 steps (a walking cadence of 100 steps/min). T is chosen from the stored
   thresholds so that the cohort's mean steps/min matches the paper's Supplementary Table 1c value (4.05).
2. Pseudo clinic visits. Clinic dates are not public, so a visit is placed every 30 days of each participant's
   wear period. As in the paper, wRHR/wRTemp for a visit are averaged over 07:00-09:00 on the 7, 14 or 30 days
   before it.

Outputs: results/tables/e1_*.csv and results/figures/e1_*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import plotstyle
from ..config import FIGURES, PAPER_REPORTED, STANFORD_DIR, TABLES

PAPER_MEAN_STEPS_PER_MIN = 4.05  # Supplementary Table 1c
STEPS_PER_ACTIVE_SECOND = 100 / 60
THRESHOLDS = (100, 300, 1000, 3000, 10000)
VISIT_EVERY_DAYS = 30
MIN_RESTING_MINUTES_PER_VISIT = 10


# ------------------------------------------------------------------------------------------------ loading
def remove_outliers(s: pd.Series, k: float = 3.0) -> pd.Series:
    """Paper: values more than three standard deviations from the mean are removed."""
    mu, sd = s.mean(), s.std()
    return s.where((s - mu).abs() <= k * sd)


def load_subjects() -> dict[str, pd.DataFrame]:
    files = sorted(STANFORD_DIR.glob("basis_*.parquet"))
    if not files:
        raise SystemExit("no Stanford files yet - run: python -m src.data.stanford_basis")
    frames = pd.concat([pd.read_parquet(f) for f in files])
    subjects = {}
    for sid, d in frames.groupby("subject"):
        # Some participants have two device files ("b"); average any overlapping minutes.
        num = d.drop(columns=["subject", "device_file"])
        num = num.groupby(level=0).mean()
        full = pd.date_range(num.index.min(), num.index.max(), freq="1min")
        num = num.reindex(full)
        num.index.name = "minute"
        num.loc[(num["hr_mean"] < 30) | (num["hr_mean"] > 220), "hr_mean"] = np.nan
        num["hr_mean"] = remove_outliers(num["hr_mean"])
        num["temp_mean"] = remove_outliers(num["temp_mean"])
        subjects[sid] = num
    return subjects


def choose_threshold(subjects: dict[str, pd.DataFrame]) -> tuple[int, float, pd.DataFrame]:
    """Pick the accelerometer threshold whose step proxy is closest (in log scale) to the paper's 4.05
    steps/min, then rescale steps-per-active-second so the cohort mean matches 4.05 exactly."""
    rows = []
    tot_min = sum(d["acc_n"].gt(0).sum() for d in subjects.values())
    for t in THRESHOLDS:
        active = sum(d[f"acc_gt{t}"].sum() for d in subjects.values())
        rows.append({"threshold": t, "active_sec_per_min": active / tot_min,
                     "mean_steps_per_min_at_100spm": active / tot_min * STEPS_PER_ACTIVE_SECOND})
    tab = pd.DataFrame(rows)
    dist = (np.log(tab["mean_steps_per_min_at_100spm"].clip(lower=1e-6)) - np.log(PAPER_MEAN_STEPS_PER_MIN)).abs()
    i = int(dist.argmin())
    best = int(tab.loc[i, "threshold"])
    scale = PAPER_MEAN_STEPS_PER_MIN / tab.loc[i, "active_sec_per_min"]
    tab["chosen"] = tab["threshold"] == best
    tab["steps_per_active_second_used"] = np.where(tab["chosen"], scale, np.nan)
    return best, scale, tab


def add_rest_flags(d: pd.DataFrame, t: int, scale: float) -> pd.DataFrame:
    """Steps proxy and the paper's resting definitions (no steps / < 50 steps over 5, 10 or 60 minutes)."""
    d = d.copy()
    steps = (d[f"acc_gt{t}"] * scale).where(d["acc_n"] > 0)
    d["steps"] = steps
    for w in (5, 10, 60):
        roll = steps.rolling(w, min_periods=w).sum()  # current + previous w-1 minutes (rollapplyr)
        d[f"rest_nostep_{w}"] = roll == 0
        d[f"rest_lt50_{w}"] = roll < 50
    return d


# ---------------------------------------------------------------------------------------------- analyses
def cohort_summary(subjects: dict[str, pd.DataFrame]) -> pd.DataFrame:
    hr = pd.concat([d["hr_mean"] for d in subjects.values()]).dropna()
    tp = pd.concat([d["temp_mean"] for d in subjects.values()]).dropna()
    st = pd.concat([d["steps"] for d in subjects.values()]).dropna()
    days = pd.Series({s: d.index.normalize()[d["hr_mean"].notna().to_numpy()].nunique() for s, d in subjects.items()})
    rows = [
        ("participants", len(subjects), "54"),
        ("days with HR data per participant, mean (SD)", f"{days.mean():.0f} ({days.std():.0f})", "343 (241) days worn"),
        ("wHR minutes", f"{len(hr):,}", "25,989,809"),
        ("wHR mean / SD / median (bpm)", f"{hr.mean():.2f} / {hr.std():.2f} / {hr.median():.0f}", "75.69 / 17.36 / 73"),
        ("wTemp mean / SD / median (F)", f"{tp.mean():.2f} / {tp.std():.2f} / {tp.median():.1f}", "88.43 / 4.02 / 88.7"),
        ("Steps/min mean / SD / median", f"{st.mean():.2f} / {st.std():.2f} / {st.median():.0f}", "4.05 / 19.37 / 0"),
    ]
    return pd.DataFrame(rows, columns=["quantity", "this_study_public_basis", "paper_SuppTable1c"])


def circadian(subjects: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Median across participants of each participant's mean resting HR/temp by hour of day (Fig. 1d)."""
    defs = ["rest_nostep_10", "rest_lt50_10", "rest_nostep_60", "rest_lt50_60"]
    rows = []
    for sid, d in subjects.items():
        hour = d.index.hour
        for df in defs:
            m = d[df].to_numpy()
            hr = d["hr_mean"].where(m).groupby(hour).mean()
            tp = d["temp_mean"].where(m).groupby(hour).mean()
            for h in range(24):
                rows.append({"subject": sid, "definition": df, "hour": h,
                             "wRHR": hr.get(h, np.nan), "wRTemp": tp.get(h, np.nan)})
    per = pd.DataFrame(rows)
    return per.groupby(["definition", "hour"])[["wRHR", "wRTemp"]].median().reset_index()


AWAKE_MIN_ACTIVE_MINUTES = 10


def pseudo_visits(subjects: dict[str, pd.DataFrame], awake_only: bool = False) -> pd.DataFrame:
    """wRHR / wRTemp at 07:00-09:00 over 7, 14, 30 days before pseudo clinic visits (Fig. 1e, source data).

    awake_only: keep only mornings with >= 10 minutes containing steps between 07:00 and 09:00, i.e. days when the
    participant was up and moving, as on a clinic-visit morning (sensitivity analysis).
    """
    rows = []
    for sid, d in subjects.items():
        morning = (d.index.hour >= 7) & (d.index.hour < 9)
        if awake_only:
            active = pd.Series((d["steps"] > 0).to_numpy() & morning, index=d.index)
            per_day = active.groupby(d.index.normalize()).sum()
            awake_days = per_day.index[per_day >= AWAKE_MIN_ACTIVE_MINUTES]
            morning = morning & d.index.normalize().isin(awake_days)
        start = d.index.min().normalize() + pd.Timedelta(days=30)
        visits = pd.date_range(start, d.index.max().normalize(), freq=f"{VISIT_EVERY_DAYS}D")
        for v in visits:
            for days in (7, 14, 30):
                win = (d.index >= v - pd.Timedelta(days=days)) & (d.index < v) & morning
                for w in (60, 10, 5):
                    m = win & d[f"rest_nostep_{w}"].to_numpy()
                    hr = d["hr_mean"].to_numpy()[m]
                    tp = d["temp_mean"].to_numpy()[m]
                    hr = hr[~np.isnan(hr)]
                    tp = tp[~np.isnan(tp)]
                    if hr.size < MIN_RESTING_MINUTES_PER_VISIT:
                        continue
                    rows.append({"subject": sid, "visit": v, "days_prior": days, "rest_window": w,
                                 "wRHR": hr.mean(), "wRTemp": tp.mean() if tp.size else np.nan,
                                 "n_min": hr.size})
    return pd.DataFrame(rows)


def visit_table(v: pd.DataFrame) -> pd.DataFrame:
    paper = pd.read_excel(PAPER_REPORTED / "source_data_fig1.xlsx")
    paper = paper.apply(lambda c: pd.to_numeric(c.astype(str).str.replace("\xa0", "").str.strip(), errors="coerce"))
    paper.columns = ["rest_window", "days_prior", "p_cHR_median", "p_wRHR_median", "p_cHR_sd", "p_wRHR_sd",
                     "p_cTemp_median", "p_wRTemp_median", "p_cTemp_sd", "p_wRTemp_sd", "p_n_obs"]
    ours = (v.groupby(["rest_window", "days_prior"])
              .agg(wRHR_median=("wRHR", "median"), wRHR_sd=("wRHR", "std"),
                   wRTemp_median=("wRTemp", "median"), wRTemp_sd=("wRTemp", "std"),
                   n_obs=("wRHR", "size"), n_people=("subject", "nunique"))
              .reset_index())
    # Within-person SD (how much a participant's wRHR moves between visits), averaged over participants.
    within = (v.groupby(["rest_window", "days_prior", "subject"])["wRHR"].std()
                .groupby(["rest_window", "days_prior"]).mean().rename("wRHR_within_sd").reset_index())
    between = (v.groupby(["rest_window", "days_prior", "subject"])["wRHR"].mean()
                 .groupby(["rest_window", "days_prior"]).std().rename("wRHR_between_sd").reset_index())
    ours = ours.merge(within, on=["rest_window", "days_prior"]).merge(between, on=["rest_window", "days_prior"])
    tab = ours.merge(paper, on=["rest_window", "days_prior"], how="left")
    order = {60: 0, 10: 1, 5: 2}
    return tab.sort_values(["rest_window", "days_prior"], key=lambda c: c.map(order) if c.name == "rest_window" else c)


# ------------------------------------------------------------------------------------------------- figures
def plot_circadian(c: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    labels = {"rest_nostep_10": "no steps, 10 min", "rest_lt50_10": "<50 steps, 10 min",
              "rest_nostep_60": "no steps, 60 min", "rest_lt50_60": "<50 steps, 60 min"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, col, ylab in [(axes[0], "wRHR", "median wRHR (bpm)"), (axes[1], "wRTemp", "median wRTemp (°F)")]:
        for i, (k, lab) in enumerate(labels.items()):
            s = c[c["definition"] == k]
            ax.plot(s["hour"], s[col], color=plotstyle.SERIES[i], label=lab, marker="o", markersize=3)
        ax.axvspan(7, 9, color=plotstyle.GRID, alpha=0.6, lw=0)
        ax.set_xlabel("hour of day")
        ax.set_ylabel(ylab)
        ax.set_xticks(range(0, 24, 3))
    axes[0].legend(loc="upper left", ncol=1)
    axes[0].set_title("Resting heart rate by hour")
    axes[1].set_title("Resting skin temperature by hour")
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_circadian.png")
    plt.close(fig)


def plot_variance(tab: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    plotstyle.apply()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, w in enumerate((60, 10, 5)):
        s = tab[tab["rest_window"] == w].sort_values("days_prior")
        ax.plot(s["days_prior"], s["wRHR_sd"] ** 2, marker="o", color=plotstyle.SERIES[i],
                label=f"ours, no steps {w} min")
        ax.plot(s["days_prior"], s["p_wRHR_sd"] ** 2, marker="s", ls="--", lw=1.2, color=plotstyle.SERIES[i],
                alpha=0.8, label=f"paper, no steps {w} min")
        ax2.plot(s["days_prior"], s["wRHR_within_sd"] ** 2, marker="o", color=plotstyle.SERIES[i],
                 label=f"no steps {w} min")
    cvar = (tab["p_cHR_sd"] ** 2).mean()
    ax.axhline(cvar, color=plotstyle.TEXT_2, lw=1.2, ls=":")
    ax.text(30, cvar, f"paper cHR variance ({cvar:.0f})", ha="right", va="bottom", fontsize=7, color=plotstyle.TEXT_2)
    for a in (ax, ax2):
        a.set_xticks([7, 14, 30])
        a.set_xlabel("days of watch data before visit")
    ax.set_ylabel("variance of wRHR (bpm²)")
    ax.set_title("(a) Pooled variance across visits", fontsize=9)
    ax2.set_ylabel("within-person variance (bpm²)")
    ax2.set_title("(b) Within-person variance (ours)", fontsize=9)
    ax2.set_ylim(bottom=0)
    ax2.legend(fontsize=7, loc="lower left")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIGURES / "e1_variance.png")
    plt.close(fig)


def main() -> None:
    subjects = load_subjects()
    t, scale, thr_tab = choose_threshold(subjects)
    thr_tab.to_csv(TABLES / "e1_step_proxy_calibration.csv", index=False)
    print(thr_tab.to_string(index=False))
    subjects = {s: add_rest_flags(d, t, scale) for s, d in subjects.items()}

    summ = cohort_summary(subjects)
    summ.to_csv(TABLES / "e1_cohort_summary.csv", index=False)
    print(summ.to_string(index=False))

    c = circadian(subjects)
    c.to_csv(TABLES / "e1_circadian.csv", index=False)
    plot_circadian(c)

    for awake, suffix in [(False, ""), (True, "_awake")]:
        v = pseudo_visits(subjects, awake_only=awake)
        if v.empty:
            raise SystemExit("not enough wear time for any pseudo-visit yet")
        v.to_csv(TABLES / f"e1_pseudo_visits{suffix}.csv", index=False)
        tab = visit_table(v)
        tab.to_csv(TABLES / f"e1_visit_table{suffix}.csv", index=False)
        print(f"\n--- pseudo-visits, {'awake mornings only' if awake else 'all mornings'} ---")
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(tab.round(2).to_string(index=False))
        print(f"mean wRHR variance over the 9 definitions: ours {np.mean(tab['wRHR_sd']**2):.1f}, "
              f"paper {np.mean(tab['p_wRHR_sd']**2):.1f}; paper cHR variance {np.mean(tab['p_cHR_sd']**2):.1f}")
        if not awake:
            plot_variance(tab)


if __name__ == "__main__":
    main()
