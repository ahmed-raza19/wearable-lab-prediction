"""Post-hoc first-day analysis (NOT part of the locked protocol).

Post-hoc question: could first-day effects (sensor insertion, behaviour
change at study start) explain why early calibration days do badly?
Each person's first visit is removed, visits are renumbered, and the
window is W=4, so the test days are exactly the main analysis test days
(original visits after visit 5). Same estimator as the main analysis.
Differences are reported with bootstrap intervals only; no P values.

Run from phase3/:  python -m p3.posthoc_first_day
Writes results/posthoc_first_day.csv and results/posthoc_first_day.log.
"""
from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import p3  # noqa: F401  (puts phase2 on sys.path)
from p2 import datasets
from p2.personalise import _boot_indices

from .evaluate import rmse
from .schedules import TARGETS, eligible_people, numbered, predict_person

WINDOW = 4  # after removing visit 1; test days = original visits > 5
SCHEDULES = {
    1: {"early": (1,), "late": (4,)},
    2: {"early": (1, 2), "spaced": (1, 4), "late": (3, 4)},
    3: {"early": (1, 2, 3), "late": (2, 3, 4)},
}
COMPARISONS = [  # (k, first, second); difference = RMSE first - second
    (1, "late", "early"),
    (2, "spaced", "early"),
    (2, "spaced", "late"),
    (2, "late", "early"),
    (3, "late", "early"),
]
N_BOOT, SEED = 1000, 42


def posthoc_predictions(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        d = numbered(table, target)
        d = d[d["vnum"] > 1].copy()          # remove each person's first visit
        d["vnum"] = d["vnum"] - 1            # renumber from 1
        for person in eligible_people(d, WINDOW):
            for k, by_name in SCHEDULES.items():
                for name, visits in by_name.items():
                    for r in predict_person(d, target, person, visits, WINDOW):
                        rows.append({"target": target, "k": k, "schedule": name, **r})
    return pd.DataFrame(rows)


def check_test_days(pred: pd.DataFrame, main_csv: Path) -> None:
    """Assert post-hoc test (subject, visit) sets equal the main analysis."""
    main = pd.read_csv(main_csv)
    main = main[(main["dataset"] == "cgmacros") & (main["k"] == 2)
                & (main["schedule"] == "early")]
    def keys(df):
        return {(int(s), str(v)[:19]) for s, v in zip(df["subject"], df["visit"])}
    for target in TARGETS:
        a = keys(pred[pred["target"] == target].drop_duplicates(["subject", "visit"]))
        b = keys(main[main["target"] == target])
        assert a == b, f"post-hoc test days differ from main analysis for {target}"


def posthoc_comparisons(pred: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for target, d in pred.groupby("target", sort=True):
        base = d[(d["k"] == 1) & (d["schedule"] == "early")]
        boot = _boot_indices(base["subject"].to_numpy(), N_BOOT, rng)
        aligned = {}
        for (k, sched), g in d.groupby(["k", "schedule"]):
            aligned[(k, sched)] = g.set_index(["subject", "visit"]).loc[
                pd.MultiIndex.from_frame(base[["subject", "visit"]])].reset_index()
        for k, first, second in COMPARISONS:
            a, b = aligned[(k, first)], aligned[(k, second)]
            ea = a["y"].to_numpy(float) - a["pred"].to_numpy(float)
            eb = b["y"].to_numpy(float) - b["pred"].to_numpy(float)
            delta = [rmse(ea[i]) - rmse(eb[i]) for i in boot]
            rows.append({
                "analysis": "post-hoc first-day removed",
                "dataset": "CGMacros", "target": target, "k": k,
                "first": first, "second": second,
                "n_people": a["subject"].nunique(), "n_test": len(a),
                "rmse_first": rmse(ea), "rmse_second": rmse(eb),
                "diff_RMSE": rmse(ea) - rmse(eb),
                "ci_low": float(np.percentile(delta, 2.5)),
                "ci_high": float(np.percentile(delta, 97.5)),
            })  # no P values, by design
    return pd.DataFrame(rows)


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    outdir = here / "results"
    log = io.StringIO()
    logger = logging.getLogger("posthoc")
    logger.handlers = [logging.StreamHandler(log)]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    pred = posthoc_predictions(datasets.cgmacros().table)
    check_test_days(pred, outdir / "predictions.csv")
    logger.info("post-hoc: test days identical to main analysis (asserted)")
    comp = posthoc_comparisons(pred)
    out = outdir / "posthoc_first_day.csv"
    comp.to_csv(out, index=False)
    logger.info("post-hoc: %d prediction rows, %d comparisons", len(pred), len(comp))
    logger.info(comp.to_string(index=False))
    logger.info("sha256 %s  %s", hashlib.sha256(out.read_bytes()).hexdigest(), out.name)
    (outdir / "posthoc_first_day.log").write_text(log.getvalue())
    print(log.getvalue())


if __name__ == "__main__":
    main()
