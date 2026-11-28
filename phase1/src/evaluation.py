"""Models, the paper's R statistic, leave-one-person-out cross-validation (LOPOCV) and bootstrap confidence bounds.

Mirrors the authors' PaperCode.R:
* R = sqrt(1 - RSS_model / RSS_null), clamped at 0, where the null model predicts the training-set mean and
  RSS is summed over all held-out predictions of the LOPOCV loop (Methods, eq. 1-2).
* Random forest: R randomForest defaults (500 trees, mtry = p/3, nodesize 5).
* Lasso: cv.glmnet with one inner fold per training participant and 100 lambdas; the features with non-zero
  coefficients at lambda.min (or lambda.1se) are then refit with ordinary least squares, exactly as the authors
  do; if no feature survives, the null model is used.
* Bootstrap: resample observations with replacement, rerun the whole LOPOCV training procedure, record R.
  Reported R = mean of the bootstrap R values; SD gives the confidence bounds; the P-value is the fraction of
  bootstrap runs with R = 0, multiplied by the number of tests (Bonferroni). This reproduces the P-values in the
  paper's Fig. 3a source data, which are all multiples of 44/1000.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, lasso_path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------------------------------- models
class LassoSelectOLS(BaseEstimator, RegressorMixin):
    """glmnet-style Lasso feature selection with grouped (per-person) inner CV, followed by an OLS refit."""

    def __init__(self, rule: str = "min", n_alphas: int = 100, eps: float = 1e-2):
        self.rule = rule
        self.n_alphas = n_alphas
        self.eps = eps  # glmnet's lambda.min.ratio for n < p

    def _prep(self, X, fit=False):
        if fit:
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        return self.imputer_.transform(X)

    def fit(self, X, y, groups=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        Xi = self._prep(X, fit=True)
        sc = StandardScaler().fit(Xi)
        Xs = sc.transform(Xi)
        yc = y - y.mean()
        alpha_max = np.abs(Xs.T @ yc).max() / len(y)
        if not np.isfinite(alpha_max) or alpha_max <= 0:
            self.selected_ = np.array([], int)
            self.mean_ = y.mean()
            return self
        alphas = np.geomspace(alpha_max, alpha_max * self.eps, self.n_alphas)
        # Inner CV, one fold per training participant (authors: nfolds = #persons, foldid = person).
        groups = np.asarray(groups) if groups is not None else np.arange(len(y)) % 10
        fold_mse, fold_n = [], []
        for g in np.unique(groups):
            tr, va = groups != g, groups == g
            if tr.sum() < 3:
                continue
            sc_f = StandardScaler().fit(Xi[tr])
            Xtr, Xva = sc_f.transform(Xi[tr]), sc_f.transform(Xi[va])
            ytr_mean = y[tr].mean()
            _, coefs, _ = lasso_path(Xtr, y[tr] - ytr_mean, alphas=alphas, max_iter=5000, precompute=True)
            pred = Xva @ coefs + ytr_mean  # (n_va, n_alphas)
            fold_mse.append(((pred - y[va, None]) ** 2).mean(axis=0))
            fold_n.append(va.sum())
        fold_mse, w = np.array(fold_mse), np.array(fold_n, float)
        cvm = (w[:, None] * fold_mse).sum(0) / w.sum()
        cvsd = np.sqrt((w[:, None] * (fold_mse - cvm) ** 2).sum(0) / w.sum() / max(len(w) - 1, 1))
        i_min = int(np.argmin(cvm))
        if self.rule == "1se":
            ok = np.where(cvm <= cvm[i_min] + cvsd[i_min])[0]
            i_sel = int(ok.min())  # largest lambda (alphas are decreasing)
        else:
            i_sel = i_min
        _, coef_full, _ = lasso_path(Xs, yc, alphas=alphas[: i_sel + 1], max_iter=5000, precompute=True)
        beta = coef_full[:, -1]
        self.alpha_ = alphas[i_sel]
        self.selected_ = np.flatnonzero(np.abs(beta) > 1e-10)
        self.mean_ = y.mean()
        if self.selected_.size:
            self.ols_ = LinearRegression().fit(Xi[:, self.selected_], y)
        return self

    def predict(self, X):
        Xi = self._prep(np.asarray(X, float))
        if self.selected_.size == 0:
            return np.full(len(Xi), self.mean_)
        return self.ols_.predict(Xi[:, self.selected_])


def make_model(kind: str, seed: int = 0, n_jobs: int = 1):
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestRegressor(n_estimators=500, max_features=1 / 3, min_samples_leaf=5,
                                                   random_state=seed, n_jobs=n_jobs))
    if kind == "lasso_min":
        return LassoSelectOLS(rule="min")
    if kind == "lasso_1se":
        return LassoSelectOLS(rule="1se")
    if kind == "linear":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), LinearRegression())
    raise ValueError(kind)


def _fit(model, X, y, groups):
    if isinstance(model, LassoSelectOLS):
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)


# ------------------------------------------------------------------------------------------------- metrics
def r_statistic(y, pred, null_pred) -> float:
    y, pred, null_pred = map(lambda a: np.asarray(a, float), (y, pred, null_pred))
    rss_m = np.sum((y - pred) ** 2)
    rss_0 = np.sum((y - null_pred) ** 2)
    frac = 1.0 - rss_m / rss_0 if rss_0 > 0 else 0.0
    return float(np.sqrt(max(frac, 0.0)))


# -------------------------------------------------------------------------------------------------- LOPOCV
def lopocv(kind: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0, n_jobs: int = 1,
           return_models: bool = False):
    """Leave-one-person-out CV. Returns a frame of held-out predictions (and fitted models if asked)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    rows, models = [], []
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        model = _fit(make_model(kind, seed=seed, n_jobs=n_jobs), X[tr], y[tr], groups[tr])
        pred = model.predict(X[te])
        rows.append(pd.DataFrame({"group": g, "idx": np.flatnonzero(te), "y": y[te], "pred": pred,
                                  "null": y[tr].mean()}))
        if return_models:
            models.append((g, model))
    out = pd.concat(rows, ignore_index=True)
    return (out, models) if return_models else out


def _boot_once(kind, X, y, groups, b, seed):
    rng = np.random.default_rng(seed + 7919 * b)
    idx = rng.integers(0, len(y), len(y))
    if len(np.unique(groups[idx])) < 3:
        return np.nan
    res = lopocv(kind, X[idx], y[idx], groups[idx], seed=seed + b, n_jobs=1)
    return r_statistic(res["y"], res["pred"], res["null"])


@dataclass
class BootResult:
    r_point: float          # R of the plain LOPOCV run on the original data
    r_mean: float           # mean of bootstrap R (what the paper reports)
    r_sd: float
    ci_low: float
    ci_high: float
    p_raw: float            # fraction of bootstrap runs with R == 0
    n_boot: int
    pearson_r: float
    n_obs: int
    n_people: int


def evaluate(kind: str, X, y, groups, n_boot: int = 1000, seed: int = 42, n_jobs: int = -1) -> tuple[BootResult, pd.DataFrame]:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    res = lopocv(kind, X, y, groups, seed=seed, n_jobs=n_jobs if kind == "rf" else 1)
    r_point = r_statistic(res["y"], res["pred"], res["null"])
    boots = np.array(Parallel(n_jobs=n_jobs)(delayed(_boot_once)(kind, X, y, groups, b, seed)
                                             for b in range(n_boot))) if n_boot else np.array([np.nan])
    boots = boots[~np.isnan(boots)]
    mean, sd = (boots.mean(), boots.std(ddof=1)) if boots.size > 1 else (np.nan, np.nan)
    pr = np.corrcoef(res["y"], res["pred"])[0, 1] if res["pred"].std() > 0 else 0.0
    out = BootResult(r_point=r_point, r_mean=float(mean), r_sd=float(sd),
                     ci_low=float(max(mean - 1.96 * sd, 0)) if boots.size > 1 else np.nan,
                     ci_high=float(min(mean + 1.96 * sd, 1.0)) if boots.size > 1 else np.nan,
                     p_raw=float((boots <= 0).mean()) if boots.size else np.nan, n_boot=int(boots.size),
                     pearson_r=float(pr), n_obs=len(y), n_people=len(np.unique(groups)))
    return out, res
