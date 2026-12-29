"""Recency weighting, CGMacros only (PLAN.md section 2). Calibration = visits 1 to 5."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from p2.models import shrink_weight, variance_components

from .schedules import eligible_people, numbered

H_GRID = [1.0, 2.0, 4.0, 8.0, math.inf]
WINDOW = 5


def weights(days_before: np.ndarray, h: float) -> np.ndarray:
    if math.isinf(h):
        return np.ones(len(days_before))
    return 2.0 ** (-np.asarray(days_before, float) / h)


def weighted_mean(y: np.ndarray, days_before: np.ndarray, h: float) -> tuple[float, float]:
    """Return (weighted mean, effective days n_eff)."""
    w = weights(days_before, h)
    return float(np.sum(w * y) / np.sum(w)), float(np.sum(w) ** 2 / np.sum(w ** 2))


def _cal(d: pd.DataFrame, person, target: str):
    own = d[d["subject"] == person].sort_values("vnum")
    cal = own[own["vnum"] <= WINDOW]
    days = (cal["visit"].max() - cal["visit"]).dt.total_seconds().to_numpy() / 86400.0
    return own, cal[target].to_numpy(float), days


def _predict(d, target, person, h, train_people=None):
    own, y, days = _cal(d, person, target)
    others = d[d["subject"] != person]
    if train_people is not None:
        others = others[others["subject"].isin(train_people)]
    mu, tau2, sigma2 = variance_components(others, target)
    mean_cal, n_eff = weighted_mean(y, days, h)
    pred = mu + shrink_weight(n_eff, tau2, sigma2) * (mean_cal - mu)
    test = own[own["vnum"] > WINDOW]
    return pred, test


def choose_h(d: pd.DataFrame, target: str, person) -> float:
    """Choose h from training people only (never reads the held-out person)."""
    train = [q for q in eligible_people(d, WINDOW) if q != person]
    scores = {}
    for h in H_GRID:
        mses = []
        for q in train:
            pred, test = _predict(d, target, q, h,
                                  train_people=[x for x in d["subject"].unique()
                                                if x not in (person, q)])
            mses.append(float(np.mean((test[target].to_numpy(float) - pred) ** 2)))
        scores[h] = float(np.mean(mses))
    best = min(scores.values())
    return max(h for h, s in scores.items() if s <= best + 1e-9)


def run_weighted(table: pd.DataFrame, targets=("GLU", "MEAN24", "SD24")):
    rows, half = [], []
    for target in targets:
        d = numbered(table, target)
        for person in eligible_people(d, WINDOW):
            h = choose_h(d, target, person)
            pred, test = _predict(d, target, person, h)
            half.append({"dataset": "cgmacros", "target": target, "subject": person, "h": h})
            for _, r in test.iterrows():
                rows.append({"dataset": "cgmacros", "target": target, "k": 5,
                             "schedule": "weighted", "subject": person, "visit": r["visit"],
                             "y": float(r[target]), "pred": float(pred)})
    return pd.DataFrame(rows), pd.DataFrame(half)
