"""E5 - Regularised canonical correlation analysis on a group of related labs (paper Fig. 3d).

The paper projects each physiological group of labs onto one index with penalised CCA (Witten, Tibshirani &
Hastie 2009; R package PMA) using the 153 wVS features as the other view, chooses the L1 penalties from
{0.1, 0.5, 0.7} by internal cross-validation, and reports the leave-one-person-out canonical correlation R.
Here the "group" is the four glycaemic targets of BIG IDEAs (GLU, A1C, MEAN24, SD24).

Implementation: rank-1 penalised matrix decomposition of X'Y (PMD-CCA) with L1 bounds c*sqrt(p) (at least 1),
solved by alternating soft-thresholding with a binary search for the threshold, as in PMA::CCA.
LOPOCV: fit on the training participants (penalties chosen by inner leave-one-person-out CV), project the
held-out participant, and correlate the held-out canonical variates X u and Y v over all participants.

Usage: python -m src.experiments.e5_cca --n-boot 100
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..bigideas_dataset import build_table
from ..config import SEED, TABLES
from ..features import FEATURES_153

GROUP = ["GLU", "A1C", "MEAN24", "SD24"]
PENALTIES = (0.1, 0.5, 0.7)


def _soft(a, t):
    return np.sign(a) * np.maximum(np.abs(a) - t, 0)


def _l1_project(a, bound):
    """Unit-norm soft-thresholded vector with L1 norm <= bound (binary search on the threshold)."""
    nrm = np.linalg.norm(a)
    if nrm == 0:
        return a
    u = a / nrm
    if np.abs(u).sum() <= bound:
        return u
    lo, hi = 0.0, np.abs(a).max()
    for _ in range(60):
        mid = (lo + hi) / 2
        s = _soft(a, mid)
        n = np.linalg.norm(s)
        if n == 0 or np.abs(s / n).sum() < bound:
            hi = mid
        else:
            lo = mid
    s = _soft(a, lo)
    return s / np.linalg.norm(s)


def pmd_cca(X, Y, c1, c2, n_iter=50):
    p, q = X.shape[1], Y.shape[1]
    b1, b2 = max(c1 * np.sqrt(p), 1.0), max(c2 * np.sqrt(q), 1.0)
    M = X.T @ Y
    # start from the leading right singular vector, as PMA does
    v = np.linalg.svd(M, full_matrices=False)[2][0]
    u = np.zeros(p)
    for _ in range(n_iter):
        u_new = _l1_project(M @ v, b1)
        v_new = _l1_project(M.T @ u_new, b2)
        if np.allclose(u_new, u, atol=1e-6) and np.allclose(v_new, v, atol=1e-6):
            u, v = u_new, v_new
            break
        u, v = u_new, v_new
    if v.sum() < 0:  # fix the sign so that the glycaemic index increases with the targets
        u, v = -u, -v
    return u, v


def _standardise(train, test):
    mu = np.nanmedian(train, axis=0)
    train = np.where(np.isnan(train), mu, train)
    test = np.where(np.isnan(test), mu, test)
    m, s = train.mean(0), train.std(0)
    s[s == 0] = 1
    return (train - m) / s, (test - m) / s


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def lopo_cca(X, Y, groups, c1=None, c2=None):
    """Return held-out canonical variates; choose (c1, c2) by inner LOPOCV when not given."""
    xs, ys = np.zeros(len(Y)), np.zeros(len(Y))
    chosen = []
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if c1 is None:
            best, best_r = (0.5, 0.5), -np.inf
            for a in PENALTIES:
                for b in PENALTIES:
                    r = inner_score(X[tr], Y[tr], groups[tr], a, b)
                    if r > best_r:
                        best, best_r = (a, b), r
            a, b = best
        else:
            a, b = c1, c2
        chosen.append((a, b))
        Xtr, Xte = _standardise(X[tr], X[te])
        Ytr, Yte = _standardise(Y[tr], Y[te])
        u, v = pmd_cca(Xtr, Ytr, a, b)
        xs[te], ys[te] = Xte @ u, Yte @ v
    return xs, ys, chosen


def inner_score(X, Y, groups, a, b):
    xs, ys, _ = lopo_cca(X, Y, groups, a, b)
    return _corr(xs, ys)


def _boot(X, Y, groups, b, seed):
    rng = np.random.default_rng(seed + 7919 * b)
    idx = rng.integers(0, len(Y), len(Y))
    if len(np.unique(groups[idx])) < 4:
        return np.nan
    xs, ys, _ = lopo_cca(X[idx], Y[idx], groups[idx])
    return max(_corr(xs, ys), 0.0)


def run(n_boot: int) -> None:
    t = build_table(hours=24).dropna(subset=GROUP).reset_index(drop=True)
    X, Y, g = t[FEATURES_153].to_numpy(float), t[GROUP].to_numpy(float), t["subject"].to_numpy()
    xs, ys, chosen = lopo_cca(X, Y, g)
    r = max(_corr(xs, ys), 0.0)
    boots = np.array(Parallel(n_jobs=-1)(delayed(_boot)(X, Y, g, b, SEED) for b in range(n_boot)))
    boots = boots[~np.isnan(boots)]
    # Loadings of the full-data fit with the most frequently chosen penalties, for interpretation.
    a, b = pd.Series(chosen).value_counts().index[0]
    Xs, _ = _standardise(X, X)
    Ys, _ = _standardise(Y, Y)
    u, v = pmd_cca(Xs, Ys, a, b)
    out = pd.DataFrame([{"group": "glycaemic (GLU, A1C, MEAN24, SD24)", "R_point": r, "boot_mean": boots.mean(),
                         "boot_sd": boots.std(ddof=1), "ci_low": max(boots.mean() - 1.96 * boots.std(ddof=1), 0),
                         "ci_high": min(boots.mean() + 1.96 * boots.std(ddof=1), 1.0),
                         "p_raw": float((boots <= 0).mean()),
                         "n_boot": len(boots), "n_obs": len(t), "n_people": len(np.unique(g)),
                         "penalties_most_chosen": f"c1={a}, c2={b}", "n_nonzero_x": int((np.abs(u) > 1e-8).sum())}])
    out.to_csv(TABLES / "e5_cca.csv", index=False)
    load_y = pd.DataFrame({"target": GROUP, "loading": v})
    load_x = pd.DataFrame({"feature": FEATURES_153, "loading": u})
    load_x = load_x[load_x["loading"].abs() > 1e-8].sort_values("loading", key=np.abs, ascending=False)
    load_y.to_csv(TABLES / "e5_cca_target_loadings.csv", index=False)
    load_x.to_csv(TABLES / "e5_cca_feature_loadings.csv", index=False)
    print(out.round(3).T.to_string())
    print(load_y.round(3).to_string(index=False))
    print(load_x.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    run(ap.parse_args().n_boot)
