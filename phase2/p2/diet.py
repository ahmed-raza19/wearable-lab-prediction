"""Diet features from food logs, computed for each 07:00 visit from the food logged in the 24 hours before it.

The same eight features are built for both datasets (BIG IDEAs and CGMacros), so the models can be compared:

  diet_kcal, diet_carb, diet_protein, diet_fat, diet_fiber   totals over the 24-hour window
  diet_n_events                                             number of distinct eating times in the window
  diet_hours_since_last                                     hours from the last logged food to the visit
  diet_evening_carb                                         carbohydrate logged from 18:00 the evening before

A day with nothing logged gets zero totals; diet_hours_since_last is then capped at 24 hours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DIET_FEATURES = ["diet_kcal", "diet_carb", "diet_protein", "diet_fat", "diet_fiber", "diet_n_events",
                 "diet_hours_since_last", "diet_evening_carb"]
NUTRIENTS = ["kcal", "carb", "protein", "fat", "fiber"]
WINDOW_H = 24
EVENING_HOUR = 18


def window_diet(food: pd.DataFrame, visit: pd.Timestamp) -> dict:
    """food: one row per logged item with a 'time' column and the NUTRIENTS columns."""
    w = food[(food["time"] >= visit - pd.Timedelta(hours=WINDOW_H)) & (food["time"] < visit)]
    out = {f"diet_{n}": float(w[n].sum(min_count=1)) if n in w and w[n].notna().any() else 0.0 for n in NUTRIENTS}
    if not food[NUTRIENTS].notna().any().all():  # a nutrient the person's log never records stays missing
        for n in NUTRIENTS:
            if not food[n].notna().any():
                out[f"diet_{n}"] = np.nan
    out["diet_n_events"] = float(w["time"].nunique())
    out["diet_hours_since_last"] = (float((visit - w["time"].max()) / pd.Timedelta(hours=1)) if len(w)
                                    else float(WINDOW_H))
    evening_start = visit.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=EVENING_HOUR)
    out["diet_evening_carb"] = float(w.loc[w["time"] >= evening_start, "carb"].sum())
    return out


def add_diet(table: pd.DataFrame, food_by_subject: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, r in table[["subject", "visit"]].iterrows():
        food = food_by_subject.get(r["subject"])
        if food is None or food.empty:
            rows.append({k: np.nan for k in DIET_FEATURES})
        else:
            rows.append(window_diet(food, r["visit"]))
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---------------------------------------------------------------------------------------------- BIG IDEAs
def bigideas_food(pid: str, folder) -> pd.DataFrame:
    """Food log of one BIG IDEAs participant as (time, kcal, carb, protein, fat, fiber).

    Most files have a header (time column 'time' or 'time_of_day', plus 'time_begin'); participant 003's file has
    none and holds date, time, time_begin, food, amount, unit, searched food, calorie, carbs, sugar, protein.
    """
    path = folder / f"food_{pid}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["time"] + NUTRIENTS)
    # The processed files start with a numbered row (0, 1, ..., subject); the original header, when the raw log
    # had one, is the next row.
    raw = pd.read_csv(path, header=None, dtype=str, skiprows=1)
    if "calorie" in set(raw.iloc[0].astype(str)):
        raw.columns = raw.iloc[0].astype(str)
        raw = raw.iloc[1:]
        out = pd.DataFrame({"time": pd.to_datetime(raw["time_begin"], errors="coerce", format="mixed"),
                            "kcal": raw["calorie"], "carb": raw["total_carb"], "protein": raw["protein"],
                            "fat": raw["total_fat"], "fiber": raw["dietary_fiber"]})
    else:  # header-less raw log (participant 003): date, time, time_begin, food, amount, unit, searched food,
        # calorie, total_carb, sugar, protein
        out = pd.DataFrame({"time": pd.to_datetime(raw[2], errors="coerce", format="mixed"),
                            "kcal": raw[7], "carb": raw[8], "protein": raw[10], "fat": np.nan, "fiber": np.nan})
    for n in NUTRIENTS:
        out[n] = pd.to_numeric(out[n], errors="coerce")
    return out.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
