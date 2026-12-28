"""Calibration-day schedules (PLAN.md section 2). Run from phase3/."""
from __future__ import annotations

import pandas as pd

from p2.models import shrink_weight, variance_components

WINDOW = {"cgmacros": 5, "bigideas": 3}
TARGETS = ["GLU", "MEAN24", "SD24"]

# visit numbers (1-based) per dataset, k, schedule
SCHEDULES = {
    "cgmacros": {
        1: {"early": (1,), "mid": (3,), "late": (5,)},
        2: {"early": (1, 2), "spaced": (1, 5), "late": (4, 5)},
        3: {"early": (1, 2, 3), "spaced": (1, 3, 5), "late": (3, 4, 5)},
        5: {"unweighted": (1, 2, 3, 4, 5)},
    },
    "bigideas": {
        1: {"early": (1,), "late": (3,)},
        2: {"early": (1, 2), "spaced": (1, 3), "late": (2, 3)},
    },
}


def numbered(table: pd.DataFrame, target: str) -> pd.DataFrame:
    """Drop missing target, sort by visit date, number visits from 1 per person."""
    d = table.dropna(subset=[target]).sort_values(["subject", "visit"]).reset_index(drop=True)
    d["vnum"] = d.groupby("subject").cumcount() + 1
    return d


def eligible_people(d: pd.DataFrame, window: int) -> list:
    counts = d.groupby("subject").size()
    return sorted(counts[counts >= window + 1].index)


def predict_person(d: pd.DataFrame, target: str, person, cal_visits, window: int,
                   mean_cal: float | None = None, k_eff: float | None = None) -> list[dict]:
    """Leave-one-person-out prediction for one person's test days (visits after window)."""
    own, others = d[d["subject"] == person], d[d["subject"] != person]
    mu, tau2, sigma2 = variance_components(others, target)
    cal = own[own["vnum"].isin(cal_visits)]
    if mean_cal is None:
        mean_cal = float(cal[target].mean())
    k = len(cal_visits) if k_eff is None else k_eff
    pred = mu + shrink_weight(k, tau2, sigma2) * (mean_cal - mu)
    test = own[own["vnum"] > window]
    return [{"subject": person, "visit": r["visit"], "y": float(r[target]), "pred": float(pred)}
            for _, r in test.iterrows()]


def run_schedules(dataset: str, table: pd.DataFrame, schedules: set[str] | None = None) -> pd.DataFrame:
    """Predictions for all targets/k/schedules (optionally only named schedules)."""
    window = WINDOW[dataset]
    rows = []
    for target in TARGETS:
        d = numbered(table, target)
        for person in eligible_people(d, window):
            for k, by_name in SCHEDULES[dataset].items():
                for name, visits in by_name.items():
                    if schedules is not None and name not in schedules:
                        continue
                    for r in predict_person(d, target, person, visits, window):
                        rows.append({"dataset": dataset, "target": target, "k": k,
                                     "schedule": name, **r})
    return pd.DataFrame(rows, columns=["dataset", "target", "k", "schedule",
                                       "subject", "visit", "y", "pred"])


if __name__ == "__main__":
    from p2 import datasets
    for name in ("cgmacros", "bigideas"):
        out = run_schedules(name, getattr(datasets, name)().table, schedules={"early"})
        print(name, "early rows", len(out))
        print(out.groupby(["target", "k"]).size().to_string())
