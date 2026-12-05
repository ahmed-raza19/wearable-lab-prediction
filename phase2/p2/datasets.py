"""Datasets used in Phase 2, each reduced to one row per person per 07:00 visit.

Every dataset is described by a ``Dataset``: its visit table, the wearable feature columns, the diet columns, the
covariates of the paper-style mixed model, and the calibration design (k values and first test visit).

* BIG IDEAs (main dataset): the Phase 1 table (153 wristband features) plus diet features from the food logs.
* CGMacros (external validation): see ``p2.cgmacros``.
Both tables also carry each person's HbA1c (column ``A1C``, one lab value per person, measured at enrolment), used as
the single clinical test that the calibration days are compared with.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .diet import DIET_FEATURES, add_diet, bigideas_food

SIGNAL_NAMES = {"hr": "Heart rate", "st": "Steps", "gsr": "EDA", "sk": "Skin temperature", "rhr": "Resting HR",
                "met": "Activity (METs)"}


def signal_of(feature: str) -> str:
    """Signal token of a feature name such as 'night_highAct_hr_median' -> 'hr'."""
    return feature.split("_")[-2]


@dataclass
class Dataset:
    name: str
    label: str
    table: pd.DataFrame
    wearable: list[str]
    diet: list[str] = field(default_factory=lambda: list(DIET_FEATURES))
    mixed_covariates: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=lambda: ["GLU", "MEAN24", "SD24"])
    k_values: list[int] = field(default_factory=lambda: [1, 2, 3])
    test_from: int = 3  # 0-based visit index of the first test visit in the main ('fixed') design
    a1c: str = "A1C"    # person-level HbA1c column

    def groups(self, cols: list[str]) -> dict[str, list[int]]:
        """Column indices of each signal (and of the diet block) within ``cols``."""
        out: dict[str, list[int]] = {}
        for i, c in enumerate(cols):
            key = "Diet" if c in self.diet else SIGNAL_NAMES[signal_of(c)]
            out.setdefault(key, []).append(i)
        return out


def bigideas() -> Dataset:
    from src.bigideas_dataset import build_table  # phase1 package
    from src.config import BIGIDEAS_DIR
    from src.features import FEATURES_153
    t = build_table(hours=24)
    food = {pid: bigideas_food(pid, BIGIDEAS_DIR) for pid in t["subject"].unique()}
    t = add_diet(t, food)
    demo = pd.read_csv(BIGIDEAS_DIR / "demographics.csv")
    t["A1C"] = t["subject"].map(dict(zip(demo["ID"].astype(int).map("{:03d}".format), demo["HbA1c"])))
    return Dataset(name="bigideas", label="BIG IDEAs", table=t, wearable=list(FEATURES_153),
                   mixed_covariates=["rhr_mean", "wRTemp_mean"])


def cgmacros() -> Dataset:
    from .cgmacros import FEATURES, build_table
    t = build_table()
    # About 10 visits per person, so the calibration curve can run to 5 days (test visits: 6th onwards).
    return Dataset(name="cgmacros", label="CGMacros", table=t, wearable=list(FEATURES),
                   mixed_covariates=["rhr_mean", "met_mean"], k_values=[1, 2, 3, 4, 5], test_from=5)


LOADERS = {"bigideas": bigideas, "cgmacros": cgmacros}
