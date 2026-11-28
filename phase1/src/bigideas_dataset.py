"""Build the modelling table for the BIG IDEAs substitute dataset.

Each row is a "visit": a morning time point at which a lab-like glucose value is known and the wearable
features are computed from the watch data recorded *before* it, mirroring how Dunn et al. pair the 24 h of
watch data before a clinic visit with that visit's blood tests.

Visit = 07:00 local time on each study day (clinic visits in the paper were 07:00-09:00, fasting).
Targets per visit
* GLU   - fasting glucose: mean CGM glucose 06:30-07:00 (>= 4 readings); visits with any food logged
          in the 3 h before 07:00 are dropped. Closest analogue of the paper's serum glucose (GLU).
* MEAN24 - mean CGM glucose over the 24 h feature window (>= 70 % of readings present).
* SD24  - SD of CGM glucose over the same 24 h (glycaemic variability).
* A1C   - the participant's HbA1c (one measurement per person, repeated on every visit), the paper's A1C.
Snapshot vitals (stand-in for the paper's clinic vitals, cHR/cTemp; there were no clinic measurements):
* snap_hr / snap_temp - mean HR and skin temperature over the 5 minutes before the visit, i.e. a single
  "seated" reading as a nurse would take it, instead of 24 h of continuous data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import features as F
from .config import BIGIDEAS_DIR, PROCESSED

VISIT_HOUR = 7
FAST_MINUTES = 30
FOOD_EXCLUSION_HOURS = 3
MIN_COVERAGE = 0.5  # at least half of the window must have heart-rate data
TARGETS = ["GLU", "MEAN24", "SD24", "A1C"]
CACHE = PROCESSED / "big_ideas_tables"
CACHE.mkdir(parents=True, exist_ok=True)


def participants() -> list[str]:
    return sorted(p.stem.split("_")[1] for p in BIGIDEAS_DIR.glob("minute_*.parquet"))


def remove_outliers(s: pd.Series, k: float = 3.0) -> pd.Series:
    mu, sd = s.mean(), s.std()
    return s.where((s - mu).abs() <= k * sd)


@lru_cache(maxsize=None)
def load_minutes(pid: str) -> pd.DataFrame:
    m = pd.read_parquet(BIGIDEAS_DIR / f"minute_{pid}.parquet")
    full = pd.date_range(m.index.min(), m.index.max(), freq="1min")
    m = m.reindex(full)
    d = pd.DataFrame(index=full)
    d["hr"] = m["hr_mean"].where(m["hr_mean"].between(30, 220))
    d["gsr"] = m["eda_mean"]
    d["sk"] = m["temp_mean"]
    # Step proxy needs most of the minute's accelerometer samples (32 Hz * 60 s = 1920).
    d["st"] = m["steps"].where(m["acc_n"] >= 0.5 * 1920)
    # Off-wrist minutes: the E4 skin-temperature reading drops towards room temperature.
    off = d["sk"] < 25
    d.loc[off, ["hr", "gsr", "sk", "st"]] = np.nan
    for c in ("hr", "gsr", "sk"):  # paper: remove values > 3 SD from the mean
        d[c] = remove_outliers(d[c])
    d.index.name = "minute"
    return F.add_minute_flags(d)


@lru_cache(maxsize=None)
def load_glucose(pid: str) -> pd.Series:
    g = pd.read_parquet(BIGIDEAS_DIR / f"glucose_{pid}.parquet")
    return g.set_index("time")["glucose"].sort_index()


@lru_cache(maxsize=None)
def load_food_times(pid: str) -> pd.Series:
    path = BIGIDEAS_DIR / f"food_{pid}.csv"
    if not path.exists():
        return pd.Series([], dtype="datetime64[ns]")
    # Read without assuming a header: one raw food log (participant 003) has none, and the time column is
    # called "time" or "time_of_day" depending on the file. Use the column that holds full timestamps.
    f = pd.read_csv(path, header=None, dtype=str)
    pat = r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}"
    share = {c: f[c].astype(str).str.match(pat).mean() for c in f.columns}
    col = max(share, key=share.get)
    ts = pd.to_datetime(f[col].where(f[col].astype(str).str.match(pat)), errors="coerce", format="mixed")
    return ts.dropna().sort_values().reset_index(drop=True)


def demographics() -> pd.DataFrame:
    d = pd.read_csv(BIGIDEAS_DIR / "demographics.csv")
    d["subject"] = d["ID"].astype(int).map(lambda x: f"{x:03d}")
    return d.set_index("subject")


def visit_targets(pid: str) -> pd.DataFrame:
    m = load_minutes(pid)
    glu = load_glucose(pid)
    food = load_food_times(pid)
    a1c = demographics().loc[pid, "HbA1c"]
    days = pd.date_range(m.index.min().normalize() + pd.Timedelta(days=1), m.index.max().normalize(), freq="D")
    rows = []
    for day in days:
        v = day + pd.Timedelta(hours=VISIT_HOUR)
        fast = glu[(glu.index >= v - pd.Timedelta(minutes=FAST_MINUTES)) & (glu.index < v)]
        g24 = glu[(glu.index >= v - pd.Timedelta(hours=24)) & (glu.index < v)]
        ate = ((food >= v - pd.Timedelta(hours=FOOD_EXCLUSION_HOURS)) & (food < v)).any()
        snap = m.loc[v - pd.Timedelta(minutes=5): v - pd.Timedelta(minutes=1)]
        rows.append({
            "subject": pid, "visit": v,
            "GLU": fast.mean() if len(fast) >= 4 and not ate else np.nan,
            "MEAN24": g24.mean() if len(g24) >= 0.7 * 288 else np.nan,
            "SD24": g24.std() if len(g24) >= 0.7 * 288 else np.nan,
            "A1C": a1c,
            "snap_hr": snap["hr"].mean(), "snap_temp": snap["sk"].mean(),
            "ate_before_visit": ate,
        })
    return pd.DataFrame(rows)


def window_features_for_visits(visits: pd.DataFrame, hours: float | None, min_prior_hours: float = 24) -> pd.DataFrame:
    """153 features over [visit - hours, visit); hours=None means all data recorded before the visit."""
    rows = []
    for pid, vv in visits.groupby("subject"):
        m = load_minutes(pid)
        start_all = m.index.min()
        for _, r in vv.iterrows():
            v = r["visit"]
            if v - start_all < pd.Timedelta(hours=min_prior_hours):
                rows.append({"subject": pid, "visit": v, "coverage": 0.0})
                continue
            lo = start_all if hours is None else v - pd.Timedelta(hours=hours)
            w = m.loc[lo: v - pd.Timedelta(minutes=1)]
            feats = F.window_features(w)
            # Resting skin temperature (wRTemp) for the paper's uni/bi/multivariate baselines.
            rtemp = w["sk"].where(w["rhr"].notna())
            feats.update({"subject": pid, "visit": v, "coverage": F.coverage(w),
                          "wRTemp_mean": rtemp.mean(), "wRTemp_sd": rtemp.std()})
            rows.append(feats)
    return pd.DataFrame(rows)


def build_table(hours: float | None = 24, min_prior_hours: float = 24, refresh: bool = False) -> pd.DataFrame:
    """Visit table with targets, snapshot vitals and 153 features; cached as Parquet."""
    tag = "all" if hours is None else f"{hours:g}h"
    path = CACHE / f"visits_{tag}_min{min_prior_hours:g}h.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    visits = pd.concat([visit_targets(p) for p in participants()], ignore_index=True)
    feats = window_features_for_visits(visits, hours, min_prior_hours)
    table = visits.merge(feats, on=["subject", "visit"], how="left")
    table = table[table["coverage"] >= MIN_COVERAGE].reset_index(drop=True)
    table.to_parquet(path)
    return table
