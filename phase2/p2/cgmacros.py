"""CGMacros (PhysioNet, CC BY-NC-SA 4.0): 45 adults (healthy, pre-diabetic, type 2 diabetes), about 10 days each,
Fitbit Sense heart rate and activity (METs) every minute, Dexcom G6 Pro and FreeStyle Libre Pro glucose, and meals
with macronutrients. Used here as an external dataset for the Phase 2 calibration study.

The visit design copies BIG IDEAs (Phase 1): one visit per study day at 07:00.
  GLU     mean Dexcom glucose 06:30-07:00 (at least 4 readings), no meal in the previous 3 hours
  MEAN24  mean of Dexcom glucose over the 24 hours before the visit (at least 70 % of the 288 readings)
  SD24    SD of the same readings
Glucose is taken at its 5-minute sensor readings (the file fills every minute by interpolation).

Wearable features follow the paper's schema on the signals the Fitbit records: heart rate (hr), activity in METs
(met, taking the place of steps) and resting heart rate (rhr), over the same nine subsets of minutes (all / day /
night x all / high / low activity). Resting = METs <= 1.0 in the current and previous 9 minutes; high activity =
METs >= 3 (moderate intensity). This gives 81 features.

Eleven files have no METs column, only activity calories. For them METs are rebuilt as calories divided by the
person's resting calorie floor (``rebuilt_mets``). On the 33 people whose files have both columns this reproduces
the recorded METs to 0.1 in 97.7 % of minutes (median 100 %) and the share of resting minutes to four decimals in
32 of 33 people (``python -m p2.cgmacros check-mets``).

Usage: python -m p2.cgmacros download      # 657 MB zip from PhysioNet's open S3 mirror, keeps only the CSV files
       python -m p2.cgmacros build         # visit table -> data/processed/cgmacros_table.parquet
       python -m p2.cgmacros check-mets    # validate the METs rebuilt from calories
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import zipfile

import numpy as np
import pandas as pd

from . import ROOT
from .diet import add_diet

URL = "https://physionet-open.s3.amazonaws.com/cgmacros/1.0.0/CGMacros_dateshifted365.zip"
SHA256 = "05c8b0e6f1a2757050aced55ce4bf6ab2ac9b30f2fd8ca193056812d9c621d4d"
DATA = ROOT / "data"
RAW, CSV_DIR, PROCESSED = DATA / "raw", DATA / "cgmacros", DATA / "processed"
TABLE = PROCESSED / "cgmacros_table.parquet"

VISIT_HOUR, FAST_MINUTES, FOOD_EXCLUSION_HOURS = 7, 30, 3
DAY_START, DAY_END = 6, 22
REST_MET, HIGH_MET, REST_WINDOW = 1.0, 3.0, 10
MIN_COVERAGE = 0.5

BASE = {"hr": ["mean", "sd", "median", "kurtosis"], "met": ["mean", "sd", "kurtosis"],
        "rhr": ["mean", "sd", "median", "kurtosis"]}
ACT = {"hr": ["mean", "sd", "median", "kurtosis"], "met": ["mean", "sd", "median", "kurtosis"]}
TOD = {"all": "", "day": "day_", "night": "night_"}
ACTP = {"all": "", "high": "highAct_", "low": "lowAct_"}


def feature_names() -> list[str]:
    names = []
    for tod in TOD:
        for act in ACTP:
            for sig, stats in (BASE if act == "all" else ACT).items():
                names += [f"{TOD[tod]}{ACTP[act]}{sig}_{s}" for s in stats]
    return names


FEATURES = feature_names()
assert len(FEATURES) == 81


# --------------------------------------------------------------------------------------------------- download
def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "CGMacros_dateshifted365.zip"
    subprocess.run(["curl", "-L", "--retry", "5", "-C", "-", "-o", str(zpath), URL], check=True)
    h = hashlib.sha256()
    with open(zpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        raise SystemExit("checksum mismatch: delete the zip and download again")
    with zipfile.ZipFile(zpath) as z:
        for i in z.infolist():
            if i.filename.lower().endswith(".csv"):
                (CSV_DIR / i.filename.rsplit("/", 1)[-1]).write_bytes(z.read(i))
    zpath.unlink()
    print("CSV files in", CSV_DIR)


# ------------------------------------------------------------------------------------------------- one person
def calorie_floor(cal: pd.Series) -> float:
    """A person's resting energy per minute as Fitbit books it: the floor of their minute-level activity calories
    (taken as the 1st percentile of the positive values). Fitbit credits every resting minute with exactly this
    amount, so activity calories divided by it give METs (rest = 1)."""
    return float(cal[cal > 0].quantile(0.01))


def rebuilt_mets(cal: pd.Series) -> pd.Series:
    """METs from activity calories, rounded to 0.1 like the recorded METs (the files store METs x 10).
    Used for the 11 participants whose files have no METs column; ``check_mets`` validates it on the others."""
    return (cal / calorie_floor(cal)).round(1)


def check_mets() -> pd.DataFrame:
    """Validate ``rebuilt_mets`` on the participants whose files have both METs and activity calories."""
    rows = []
    for p in sorted(CSV_DIR.glob("CGMacros-*.csv")):
        raw = pd.read_csv(p, usecols=lambda c: c in ("METs", "Calories (Activity)"))
        if not {"METs", "Calories (Activity)"} <= set(raw.columns):
            continue
        raw = raw[raw["Calories (Activity)"] > 0].dropna()
        rec, new = raw["METs"] / 10.0, rebuilt_mets(raw["Calories (Activity)"])
        rows.append({"subject": p.stem.split("-")[1], "minutes": len(raw),
                     "agree_to_0.1": float((new == rec.round(1)).mean()),
                     "rest_share_recorded": float((rec <= REST_MET).mean()),
                     "rest_share_rebuilt": float((new <= REST_MET).mean())})
    return pd.DataFrame(rows)


def load(pid: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Per-minute wearable frame (hr, met, flags), 5-minute Dexcom glucose, and the meal log.

    The 45 files differ slightly: 34 have METs (x 10), 11 have Fitbit 'Intensity' plus activity calories (METs are
    then rebuilt from the calories, see ``rebuilt_mets``), and the meal 'Amount Consumed' column is named with or
    without a trailing space or missing (then 100 % is assumed)."""
    raw = pd.read_csv(CSV_DIR / f"CGMacros-{pid}.csv")
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"])
    raw = raw.drop_duplicates("Timestamp").set_index("Timestamp").sort_index()
    full = pd.date_range(raw.index.min().floor("min"), raw.index.max().floor("min"), freq="1min")
    m = pd.DataFrame(index=full)
    hr = raw["HR"].reindex(full).where(lambda s: s.between(30, 220))
    worn = hr.notna()                                                  # no heart rate: watch not worn
    m["hr"] = hr.where((hr - hr.mean()).abs() <= 3 * hr.std())         # as in the paper: drop values > 3 SD
    if "METs" in raw:
        met = raw["METs"].reindex(full) / 10.0                         # the file stores METs x 10
    else:
        met = rebuilt_mets(raw["Calories (Activity)"]).reindex(full)
    # Fitbit books resting energy (METs = 1) while the watch is off; keep activity to the minutes it was worn.
    m["met"] = met.where(worn)
    rest = (m["met"] <= REST_MET).astype(float).where(m["met"].notna())
    m["rhr"] = m["hr"].where(rest.rolling(REST_WINDOW, min_periods=REST_WINDOW).sum() == REST_WINDOW)
    m["is_day"] = (m.index.hour >= DAY_START) & (m.index.hour < DAY_END)
    m["is_high"] = m["met"] >= HIGH_MET
    m["is_low"] = m["met"].notna() & (m["met"] < HIGH_MET)
    glu = raw["Dexcom GL"].dropna()
    glu = glu[glu.index.minute % 5 == glu.index.minute.min() % 5] if len(glu) else glu  # 5-minute sensor grid
    meals = raw[raw["Meal Type"].notna()]
    amount_col = next((c for c in raw.columns if c.strip() == "Amount Consumed"), None)
    amount = (pd.to_numeric(meals[amount_col], errors="coerce").fillna(100) if amount_col
              else pd.Series(100.0, index=meals.index)) / 100.0
    food = pd.DataFrame({"time": meals.index,
                         "kcal": meals["Calories"].to_numpy() * amount.to_numpy(),
                         "carb": meals["Carbs"].to_numpy() * amount.to_numpy(),
                         "protein": meals["Protein"].to_numpy() * amount.to_numpy(),
                         "fat": meals["Fat"].to_numpy() * amount.to_numpy(),
                         "fiber": meals["Fiber"].to_numpy() * amount.to_numpy()})
    return m, glu, food


def _stats(x: np.ndarray, which: list[str]) -> list[float]:
    from src.features import _stats as paper_stats  # phase1: same definitions as for BIG IDEAs
    return paper_stats(x, which)


def window_features(w: pd.DataFrame) -> dict:
    feats = {}
    tods = {"all": np.ones(len(w), bool), "day": w["is_day"].to_numpy(), "night": ~w["is_day"].to_numpy()}
    acts = {"all": np.ones(len(w), bool), "high": w["is_high"].to_numpy(), "low": w["is_low"].to_numpy()}
    arr = {c: w[c].to_numpy("float64") for c in ("hr", "met", "rhr")}
    for tod, tm in tods.items():
        for act, am in acts.items():
            for sig, stats in (BASE if act == "all" else ACT).items():
                for s, v in zip(stats, _stats(arr[sig][tm & am], stats)):
                    feats[f"{TOD[tod]}{ACTP[act]}{sig}_{s}"] = v
    return feats


def visits(pid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    m, glu, food = load(pid)
    days = pd.date_range(m.index.min().normalize() + pd.Timedelta(days=1), m.index.max().normalize(), freq="D")
    rows = []
    for day in days:
        v = day + pd.Timedelta(hours=VISIT_HOUR)
        w = m.loc[v - pd.Timedelta(hours=24): v - pd.Timedelta(minutes=1)]
        cov = float(w["hr"].notna().mean()) if len(w) else 0.0
        fast = glu[(glu.index >= v - pd.Timedelta(minutes=FAST_MINUTES)) & (glu.index < v)]
        g24 = glu[(glu.index >= v - pd.Timedelta(hours=24)) & (glu.index < v)]
        ate = bool(((food["time"] >= v - pd.Timedelta(hours=FOOD_EXCLUSION_HOURS)) & (food["time"] < v)).any())
        row = {"subject": pid, "visit": v, "coverage": cov,
               "GLU": fast.mean() if len(fast) >= 4 and not ate else np.nan,
               "MEAN24": g24.mean() if len(g24) >= 0.7 * 288 else np.nan,
               "SD24": g24.std() if len(g24) >= 0.7 * 288 else np.nan}
        if cov >= MIN_COVERAGE:
            row.update(window_features(w))
        rows.append(row)
    return pd.DataFrame(rows), food


def build_table(refresh: bool = False) -> pd.DataFrame:
    if TABLE.exists() and not refresh:
        return pd.read_parquet(TABLE)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    bio = pd.read_csv(CSV_DIR / "bio.csv")
    tables, foods = [], {}
    for pid in sorted(p.stem.split("-")[1] for p in CSV_DIR.glob("CGMacros-*.csv")):
        t, food = visits(pid)
        tables.append(t)
        foods[pid] = food
    t = pd.concat(tables, ignore_index=True)
    t = t[t["coverage"] >= MIN_COVERAGE].reset_index(drop=True)
    t = add_diet(t, foods)
    a1c = bio.assign(subject=bio["subject"].astype(int).map("{:03d}".format)).set_index("subject")["A1c PDL (Lab)"]
    t["A1C"] = t["subject"].map(a1c)
    t.to_parquet(TABLE, index=False)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "build", "check-mets"])
    step = ap.parse_args().step
    if step == "download":
        download()
    elif step == "check-mets":
        c = check_mets()
        print(c.round(4).to_string(index=False))
        print(f"{len(c)} people; agreement to 0.1: mean {c['agree_to_0.1'].mean():.3f}, "
              f"median {c['agree_to_0.1'].median():.3f}; resting share equal to 4 decimals in "
              f"{int((c['rest_share_recorded'] - c['rest_share_rebuilt']).abs().lt(5e-5).sum())} people")
    else:
        t = build_table(refresh=True)
        print(t.shape, t["subject"].nunique(), "people")
        print(t[["GLU", "MEAN24", "SD24"]].describe().round(1))
