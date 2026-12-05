"""Building blocks of the personalised predictors used in Phase 2.

Every function takes plain arrays or frames so that it can be tested on synthetic data (see tests/).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

SEED = 42
RF_PARAMS = dict(n_estimators=500, max_features=1 / 3, min_samples_leaf=5)  # as in the base paper


# ------------------------------------------------------------------------------------------------ baselines
def feature_means(cal: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Per-feature mean over a person's calibration days. A feature that is undefined on every calibration day
    stays NaN; the forests' median imputer handles it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice"
        return np.nanmean(cal[cols].to_numpy(float), axis=0)


def variance_components(d: pd.DataFrame, target: str) -> tuple[float, float, float]:
    """One-way random-effects (ANOVA) estimates from the training people: population mean mu (mean of the
    personal means), between-person variance tau2 and within-person, day-to-day variance sigma2."""
    g = d.groupby("subject")[target]
    n, means = g.count(), g.mean()
    keep = n > 0
    n, means = n[keep], means[keep]
    sigma2 = float(((d[target] - g.transform("mean")) ** 2).sum() / max(int(n.sum()) - len(n), 1))
    tau2 = float(max(means.var(ddof=1) - np.mean(sigma2 / n), 0.0))
    return float(means.mean()), tau2, sigma2


def shrink_weight(k: int, tau2: float, sigma2: float) -> float:
    """Weight given to the personal mean of k days: w_k = k tau2 / (k tau2 + sigma2)."""
    den = k * tau2 + sigma2
    return float(k * tau2 / den) if den > 0 else 0.0


def deviation_set(d: pd.DataFrame, target: str, k: int, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Training rows for a within-person deviation model: for every training person, their visits after their
    first k, expressed as differences from the mean of their first k visits (features and target alike)."""
    xs, ys = [], []
    for _, p in d.groupby("subject"):
        if len(p) <= k:
            continue
        cal, rest = p.iloc[:k], p.iloc[k:]
        xs.append(rest[cols].to_numpy(float) - feature_means(cal, cols))
        ys.append(rest[target].to_numpy(float) - cal[target].mean())
    return np.vstack(xs), np.concatenate(ys)


def covariate_prior(d: pd.DataFrame, target: str, cov: str) -> tuple[float, float, float, float]:
    """Prior for a new person's level from one person-level covariate (HbA1c).

    A least-squares line through the training people's mean target against their covariate (one point per person)
    gives the prior mean a + b x for a person with covariate x; the variance components of the residuals give the
    between-person variance the covariate leaves unexplained (tau2) and the day-to-day variance (sigma2).
    Returns (a, b, tau2, sigma2)."""
    per = d.groupby("subject").agg(y=(target, "mean"), x=(cov, "first")).dropna()
    b, a = np.polyfit(per["x"].to_numpy(float), per["y"].to_numpy(float), 1)
    resid = d[["subject"]].assign(r=d[target] - (a + b * d[cov]))
    _, tau2, sigma2 = variance_components(resid.dropna(), "r")
    return float(a), float(b), tau2, sigma2


def mixed_effects_predict(train: pd.DataFrame, cal_p: pd.DataFrame, test_p: pd.DataFrame, target: str,
                          person: str, covariates: list[str], fallback: np.ndarray) -> np.ndarray:
    """Linear mixed model with a random intercept per person (the base paper's personalised model type), fitted
    on the training people plus the person's calibration days; the person's intercept is its BLUP.
    Covariates are standardised and a missing value is set to the training mean (0), on training, calibration and
    test days alike, so that a day with a missing covariate still informs the person's intercept."""
    md = pd.concat([train, cal_p])[["subject", target] + covariates].dropna(subset=[target])
    md = md.rename(columns={target: "y"})
    mu = md[covariates].mean().fillna(0.0)
    sd = md[covariates].std().replace(0, 1.0).fillna(1.0)
    md[covariates] = ((md[covariates] - mu) / sd).fillna(0.0)
    xs = ((test_p[covariates] - mu) / sd).fillna(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("y ~ " + " + ".join(covariates), md, groups=md["subject"]).fit(method="lbfgs")
            fe = fit.fe_params
            re_p = fit.random_effects.get(person, pd.Series([0.0])).iloc[0]
            pred = fe["Intercept"] + sum(fe[c] * xs[c] for c in covariates) + re_p
            pred = np.asarray(pred, float)
            return np.where(np.isfinite(pred), pred, fallback)
        except Exception:
            return fallback


# ---------------------------------------------------------------------------------------------------- MERF
class MERF:
    """Mixed-effects random forest with a random intercept per person (Hajjem, Bellavance and Larocque, 2014).

    y_ij = f(x_ij) + b_i + e_ij,  b_i ~ N(0, tau2),  e_ij ~ N(0, sigma2).
    Fitted by EM: the forest is fitted to y - b, out-of-bag forest predictions give the residuals, the random
    intercepts are their BLUPs, and tau2, sigma2 are updated from the residuals. For a person not in the training
    data, ``predict_new`` estimates their intercept from a few labelled calibration days with the same BLUP formula.
    """

    def __init__(self, n_iter: int = 10, tol: float = 1e-3, seed: int = SEED, n_jobs: int = -1):
        self.n_iter, self.tol, self.seed, self.n_jobs = n_iter, tol, seed, n_jobs

    def _forest(self) -> RandomForestRegressor:
        return RandomForestRegressor(**RF_PARAMS, oob_score=True, random_state=self.seed, n_jobs=self.n_jobs)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "MERF":
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        X = self.imputer_.transform(X)
        y = np.asarray(y, float)
        g = np.asarray(groups)
        labels, gi = np.unique(g, return_inverse=True)
        n_g = np.bincount(gi)
        b = np.zeros(len(labels))
        sigma2, tau2 = float(np.var(y)) / 2, float(np.var(y)) / 2
        self.history_ = []
        for _ in range(self.n_iter):
            rf = self._forest().fit(X, y - b[gi])
            f = rf.oob_prediction_
            resid = y - f
            sums = np.bincount(gi, weights=resid)
            shrink = tau2 / (tau2 + sigma2 / n_g)
            b_new = shrink * sums / n_g
            post_var = shrink * sigma2 / n_g                # posterior variance of each b_i
            e = resid - b_new[gi]
            sigma2_new = float(np.mean(e ** 2) + np.mean(post_var[gi]))
            tau2_new = float(np.mean(b_new ** 2 + post_var))
            change = np.max(np.abs(b_new - b)) / (np.std(y) + 1e-12)
            b, sigma2, tau2 = b_new, sigma2_new, tau2_new
            self.history_.append((sigma2, tau2))
            if change < self.tol:
                break
        self.forest_, self.sigma2_, self.tau2_ = rf, sigma2, tau2
        self.intercepts_ = dict(zip(labels, b))
        return self

    def fixed(self, X: np.ndarray) -> np.ndarray:
        return self.forest_.predict(self.imputer_.transform(X))

    def predict_new(self, X_cal: np.ndarray, y_cal: np.ndarray, X_test: np.ndarray) -> np.ndarray:
        """Predict a new person's test days from k labelled calibration days."""
        resid = np.asarray(y_cal, float) - self.fixed(X_cal)
        k = len(resid)
        b = self.tau2_ / (self.tau2_ + self.sigma2_ / k) * resid.mean() if k else 0.0
        return self.fixed(X_test) + b
