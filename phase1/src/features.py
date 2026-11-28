"""Wearable vital-sign (wVS) feature engineering following Dunn et al. (2021), Fig. 2a and Supplementary Table 2a.

The paper turns minute-level watch data into 153 "digital biomarkers": four statistics (mean, SD, median,
kurtosis) of heart rate (hr), steps (st), electrodermal activity (gsr), skin temperature (sk) and resting heart
rate (rhr), computed on nine subsets of the monitoring window:

    overall, highAct, lowAct, day, day_highAct, day_lowAct, night, night_highAct, night_lowAct

Resting HR is only defined on the overall/day/night subsets, and ``st_median`` is not used on those three
subsets (the median step count is almost always zero), giving 3 x 19 + 6 x 16 = 153 features.

Definitions used here (the paper does not state its activity threshold, see the report):
* day = 06:00-22:00 local time, night = 22:00-06:00 (comment in the authors' PaperCode.R);
* resting minute = no steps in the current and previous 9 minutes (the paper's chosen 10-minute definition);
* high activity = minutes with step count >= ``HIGH_ACTIVITY_STEPS``; low activity = all other minutes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

HIGH_ACTIVITY_STEPS = 60  # steps/min; set from the step-proxy distribution, see report
REST_WINDOW_MIN = 10
DAY_START, DAY_END = 6, 22

SIGNALS_BASE = {"hr": ["mean", "sd", "median", "kurtosis"],
                "st": ["mean", "sd", "kurtosis"],
                "gsr": ["mean", "sd", "median", "kurtosis"],
                "sk": ["mean", "sd", "median", "kurtosis"],
                "rhr": ["mean", "sd", "median", "kurtosis"]}
SIGNALS_ACT = {"hr": ["mean", "sd", "median", "kurtosis"],
               "st": ["mean", "sd", "median", "kurtosis"],
               "gsr": ["mean", "sd", "median", "kurtosis"],
               "sk": ["mean", "sd", "median", "kurtosis"]}
TIME_PREFIX = {"all": "", "day": "day_", "night": "night_"}
ACT_PREFIX = {"all": "", "high": "highAct_", "low": "lowAct_"}


def feature_names() -> list[str]:
    names = []
    for tod in ("all", "day", "night"):
        for act in ("all", "high", "low"):
            sigs = SIGNALS_BASE if act == "all" else SIGNALS_ACT
            for sig, stats in sigs.items():
                names += [f"{TIME_PREFIX[tod]}{ACT_PREFIX[act]}{sig}_{s}" for s in stats]
    assert len(names) == 153, len(names)
    return names


FEATURES_153 = feature_names()


def _stats(x: np.ndarray, which: list[str]) -> list[float]:
    x = x[~np.isnan(x)]
    out = []
    for s in which:
        if s == "mean":
            out.append(x.mean() if x.size else np.nan)
        elif s == "sd":
            out.append(x.std(ddof=1) if x.size > 1 else np.nan)
        elif s == "median":
            out.append(np.median(x) if x.size else np.nan)
        elif s == "kurtosis":
            out.append(float(kurtosis(x, fisher=True, bias=True)) if x.size > 3 and x.std() > 0 else np.nan)
    return out


def add_minute_flags(m: pd.DataFrame) -> pd.DataFrame:
    """Add resting-HR and day/activity flags to a per-minute frame with columns hr, st, gsr, sk.

    The frame must be indexed by a complete, regular 1-minute DatetimeIndex for one person (gaps as NaN).
    """
    m = m.copy()
    st = m["st"]
    # Rolling sum over the current + previous (REST_WINDOW_MIN-1) minutes; a minute with no step data is
    # not considered resting (min_periods = full window).
    roll = st.rolling(REST_WINDOW_MIN, min_periods=REST_WINDOW_MIN).sum()
    m["rhr"] = m["hr"].where(roll == 0)
    hour = m.index.hour
    m["is_day"] = (hour >= DAY_START) & (hour < DAY_END)
    m["is_high"] = st >= HIGH_ACTIVITY_STEPS
    m["is_low"] = st.notna() & (st < HIGH_ACTIVITY_STEPS)
    return m


def window_features(w: pd.DataFrame) -> dict:
    """Compute the 153 features on a window of flagged minutes (output of ``add_minute_flags``)."""
    feats: dict = {}
    tod_masks = {"all": np.ones(len(w), bool), "day": w["is_day"].to_numpy(), "night": ~w["is_day"].to_numpy()}
    act_masks = {"all": np.ones(len(w), bool), "high": w["is_high"].to_numpy(), "low": w["is_low"].to_numpy()}
    arrays = {c: w[c].to_numpy("float64") for c in ("hr", "st", "gsr", "sk", "rhr")}
    for tod, tmask in tod_masks.items():
        for act, amask in act_masks.items():
            mask = tmask & amask
            sigs = SIGNALS_BASE if act == "all" else SIGNALS_ACT
            for sig, stats in sigs.items():
                vals = _stats(arrays[sig][mask], stats)
                for s, v in zip(stats, vals):
                    feats[f"{TIME_PREFIX[tod]}{ACT_PREFIX[act]}{sig}_{s}"] = v
    return feats


def coverage(w: pd.DataFrame) -> float:
    """Fraction of minutes in the window with a heart-rate value."""
    return float(w["hr"].notna().mean()) if len(w) else 0.0
