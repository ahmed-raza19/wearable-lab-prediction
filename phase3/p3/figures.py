"""Phase 3 figures from results CSVs only. Run from phase3/: python -m p3.figures"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(BASE, "figures")
SCHED = {  # CGMacros visit numbers, PLAN section 2
    (1, "early"): [1], (1, "mid"): [3], (1, "late"): [5],
    (2, "early"): [1, 2], (2, "spaced"): [1, 5], (2, "late"): [4, 5],
    (3, "early"): [1, 2, 3], (3, "spaced"): [1, 3, 5], (3, "late"): [3, 4, 5],
}
COLORS = {"early": "#4C72B0", "mid": "#DD8452", "spaced": "#55A868", "late": "#C44E52"}


def schedule_diagram():
    rows = [(k, s) for k in (1, 2, 3) for s in ("early", "mid" if k == 1 else "spaced", "late")]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (k, s) in enumerate(rows):
        y = len(rows) - 1 - i
        for v in range(1, 8):
            cal = v in SCHED[(k, s)]
            test = v > 5
            ax.scatter(v, y, s=220, marker="s",
                       color=COLORS[s] if cal else ("#BBBBBB" if test else "white"),
                       edgecolors="black", linewidths=0.7)
        ax.text(0.2, y, f"k={k} {s}", va="center", ha="right", fontsize=9)
    ax.set_xlim(0, 7.8); ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xticks(range(1, 8)); ax.set_xticklabels([f"visit {v}" if v <= 5 else "test" for v in range(1, 8)])
    ax.set_yticks([]); ax.set_title("CGMacros calibration schedules (window W=5; test = visits after 5)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "schedule_diagram.png"), dpi=200); plt.close(fig)


def rmse_by_schedule(res):
    cg = res[(res.dataset == "cgmacros") & (res.k <= 3)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=False)
    for ax, target in zip(axes, ["GLU", "MEAN24", "SD24"]):
        d = cg[cg.target == target]
        for s in ["early", "mid", "spaced", "late"]:
            dd = d[d.schedule == s].sort_values("k")
            if dd.empty:
                continue
            ax.errorbar(dd.k, dd.RMSE, yerr=[dd.RMSE - dd.RMSE_ci_low, dd.RMSE_ci_high - dd.RMSE],
                        marker="o", capsize=3, label=s, color=COLORS[s])
        ax.set_title(target); ax.set_xlabel("k calibration days"); ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RMSE (mg/dL), 95% bootstrap CI")
    axes[0].legend(fontsize=8)
    fig.suptitle("CGMacros RMSE by schedule and k (same test days for every schedule)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "rmse_by_schedule.png"), dpi=200); plt.close(fig)


def hypothesis_differences(comp):
    d = comp[comp.hypothesis.isin(["H1", "H2"])].copy()
    d["label"] = d.hypothesis + " " + d.target + " k=" + d.k.astype(str)
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = range(len(d))
    ax.errorbar(d.diff_RMSE, y, xerr=[d.diff_RMSE - d.ci_low, d.ci_high - d.diff_RMSE],
                fmt="o", capsize=3, color="#333333")
    ax.axvline(0, color="red", linewidth=1)
    ax.set_yticks(list(y)); ax.set_yticklabels(d.label, fontsize=9)
    ax.set_xlabel("RMSE difference (mg/dL), 95% CI; negative favours spaced")
    ax.set_title("H1 spaced-early and H2 spaced-late (CGMacros)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "h1_h2_differences.png"), dpi=200); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = pd.read_csv(os.path.join(BASE, "results.csv"))
    comp = pd.read_csv(os.path.join(BASE, "comparisons.csv"))
    schedule_diagram(); rmse_by_schedule(res); hypothesis_differences(comp)
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
