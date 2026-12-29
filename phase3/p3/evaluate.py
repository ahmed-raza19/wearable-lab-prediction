"""Metrics, bootstrap, Wilcoxon, Holm, win rule (PLAN.md section 2) + the Phase 4 run."""
from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from p2.personalise import _boot_indices, holm

N_BOOT, SEED = 1000, 42

# hypothesis, dataset, ks, first, second  (difference = RMSE first - second)
FAMILIES = [
    ("H1", "cgmacros", [2, 3], "spaced", "early"),
    ("H2", "cgmacros", [2, 3], "spaced", "late"),
    ("H3", "cgmacros", [1, 2, 3], "late", "early"),
    ("H4", "cgmacros", [5], "weighted", "unweighted"),
]
EXPLORATORY = [
    ("exploratory", "cgmacros", [1], "mid", "early"),
    ("exploratory", "cgmacros", [1], "mid", "late"),
    ("exploratory", "bigideas", [2], "spaced", "early"),
    ("exploratory", "bigideas", [2], "spaced", "late"),
    ("exploratory", "bigideas", [1, 2], "late", "early"),
]


def rmse(err: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(err, float) ** 2)))


def verdict(diff: float, p_holm: float) -> str:
    if p_holm < 0.05 and abs(diff) >= 1.0:
        return "win for first" if diff < 0 else "win for second"
    return "no reliable difference"


def evaluate(pred: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED):
    rng = np.random.default_rng(seed)
    results, comparisons = [], []
    for (dataset, target), d in pred.groupby(["dataset", "target"], sort=True):
        # one set of people-resamples per dataset/target, shared by every schedule/comparison
        base = d[(d["k"] == d["k"].min()) & (d["schedule"] == sorted(d[d["k"] == d["k"].min()]["schedule"])[0])]
        boot = _boot_indices(base["subject"].to_numpy(), n_boot, rng)
        # map each schedule's rows onto base row order (same test days for all schedules)
        key = ["subject", "visit"]
        aligned = {}
        for (k, sched), g in d.groupby(["k", "schedule"]):
            g = g.set_index(key).loc[pd.MultiIndex.from_frame(base[key])].reset_index()
            aligned[(k, sched)] = g
            err = g["y"].to_numpy(float) - g["pred"].to_numpy(float)
            eb = [rmse(err[b]) for b in boot]
            results.append({"dataset": dataset, "target": target, "k": k, "schedule": sched,
                            "n_people": g["subject"].nunique(), "n_test": len(g),
                            "RMSE": rmse(err), "RMSE_ci_low": float(np.percentile(eb, 2.5)),
                            "RMSE_ci_high": float(np.percentile(eb, 97.5)),
                            "MAE": float(np.mean(np.abs(err)))})
        for hyp, ds_name, ks, first, second in FAMILIES + EXPLORATORY:
            if ds_name != dataset:
                continue
            for k in ks:
                a, b = aligned[(k, first)], aligned[(k, second)]
                ea = a["y"].to_numpy(float) - a["pred"].to_numpy(float)
                eb_ = b["y"].to_numpy(float) - b["pred"].to_numpy(float)
                delta = [rmse(ea[i]) - rmse(eb_[i]) for i in boot]
                mse_a = pd.Series(ea ** 2).groupby(a["subject"].to_numpy()).mean()
                mse_b = pd.Series(eb_ ** 2).groupby(b["subject"].to_numpy()).mean()
                diff = rmse(ea) - rmse(eb_)
                if hyp == "exploratory":
                    p = np.nan
                else:
                    p = float(wilcoxon(mse_a, mse_b).pvalue) if np.any(mse_a != mse_b) else 1.0
                comparisons.append({"hypothesis": hyp, "dataset": dataset, "target": target,
                                    "k": k, "first": first, "second": second,
                                    "n_people": len(mse_a), "n_test": len(a), "diff_RMSE": diff,
                                    "ci_low": float(np.percentile(delta, 2.5)),
                                    "ci_high": float(np.percentile(delta, 97.5)), "p_value": p})
    comp = pd.DataFrame(comparisons)
    comp["p_holm"] = np.nan
    for hyp, idx in comp[comp["hypothesis"] != "exploratory"].groupby("hypothesis").groups.items():
        comp.loc[idx, "p_holm"] = holm(comp.loc[idx, "p_value"]).to_numpy()
    comp["verdict"] = [verdict(r.diff_RMSE, r.p_holm) if r.hypothesis != "exploratory"
                       else "exploratory" for r in comp.itertuples()]
    return pd.DataFrame(results), comp


def run_all(outdir: Path) -> dict[str, str]:
    import p3  # noqa: F401
    from p2 import datasets

    from .schedules import run_schedules
    from .weighting import run_weighted

    log = io.StringIO()
    handler = logging.StreamHandler(log)
    logger = logging.getLogger("p3run")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    frames = []
    for name in ("cgmacros", "bigideas"):
        frames.append(run_schedules(name, getattr(datasets, name)().table))
        logger.info("%s schedules done: %d rows", name, len(frames[-1]))
    weighted, half = run_weighted(datasets.cgmacros().table)
    frames.append(weighted)
    logger.info("weighted done: %d rows", len(weighted))
    pred = pd.concat(frames, ignore_index=True).sort_values(
        ["dataset", "target", "k", "schedule", "subject", "visit"]).reset_index(drop=True)
    results, comp = evaluate(pred)
    # check: same n_test for all schedules within dataset/target
    assert (results.groupby(["dataset", "target"])["n_test"].nunique() == 1).all()
    logger.info("n_test check passed; predictions %d rows", len(pred))

    outdir.mkdir(parents=True, exist_ok=True)
    files = {"predictions.csv": pred, "results.csv": results,
             "comparisons.csv": comp, "half_life.csv": half}
    hashes = {}
    for fname, df in files.items():
        text = df.to_csv(index=False)
        (outdir / fname).write_text(text)
        hashes[fname] = hashlib.sha256(text.encode()).hexdigest()
        logger.info("%s sha256 %s", fname, hashes[fname])
    (outdir / "run.log").write_text(log.getvalue())
    return hashes


if __name__ == "__main__":
    for f, h in run_all(Path("results")).items():
        print(f, h)
