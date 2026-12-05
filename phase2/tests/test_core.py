"""Tests of the Phase 2 building blocks on synthetic data.  Run from the phase2 folder:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

import p2  # noqa: F401  (puts the phase1 package on the path)
from p2.datasets import Dataset
from p2.models import (MERF, covariate_prior, deviation_set, mixed_effects_predict, shrink_weight,
                       variance_components)
from p2.personalise import MODELS, drift, holm, run_target


def one_way(n_people=400, n_days=8, mu=110.0, tau=10.0, sigma=5.0, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.normal(0, tau, n_people)
    rows = [{"subject": f"p{i:03d}", "y": mu + b[i] + rng.normal(0, sigma)} for i in range(n_people)
            for _ in range(n_days)]
    return pd.DataFrame(rows)


def test_variance_components_recover_the_truth():
    mu, tau2, sigma2 = variance_components(one_way(), "y")
    assert mu == pytest.approx(110, abs=1.5)
    assert tau2 == pytest.approx(100, rel=0.2)
    assert sigma2 == pytest.approx(25, rel=0.1)


def test_shrink_weight_is_a_weight_and_grows_with_k():
    w = [shrink_weight(k, tau2=100, sigma2=25) for k in range(1, 6)]
    assert all(0 <= x <= 1 for x in w)
    assert all(a < b for a, b in zip(w, w[1:]))
    assert w[0] == pytest.approx(100 / 125)
    assert shrink_weight(1, tau2=0, sigma2=25) == 0.0


def test_deviation_set_uses_only_days_after_calibration():
    d = pd.DataFrame({"subject": ["a"] * 4 + ["b"] * 3, "x": [1, 3, 10, 20, 5, 7, 9],
                      "y": [100, 102, 110, 120, 90, 92, 99]})
    X, y = deviation_set(d, "y", k=2, cols=["x"])
    # a: calibration mean x = 2, y = 101 -> rows (8, 9), (18, 19); b: mean x = 6, y = 91 -> row (3, 8)
    assert X.ravel().tolist() == [8, 18, 3]
    assert y.tolist() == [9, 19, 8]


def test_shrinkage_beats_the_raw_mean_when_days_are_noisy():
    """With low reliability and one calibration day, the shrunk mean must have lower error than the raw mean."""
    rng = np.random.default_rng(1)
    tau, sigma = 3.0, 10.0
    b = rng.normal(0, tau, 5000)
    day1 = 100 + b + rng.normal(0, sigma, b.size)
    later = 100 + b + rng.normal(0, sigma, b.size)
    w = shrink_weight(1, tau ** 2, sigma ** 2)
    raw = np.sqrt(np.mean((later - day1) ** 2))
    shrunk = np.sqrt(np.mean((later - (100 + w * (day1 - 100))) ** 2))
    assert shrunk < raw


def test_merf_recovers_person_intercepts():
    rng = np.random.default_rng(2)
    n, days = 30, 8
    b = rng.normal(0, 8, n)
    g = np.repeat(np.arange(n), days)
    X = rng.normal(size=(n * days, 3))
    y = 5 * X[:, 0] + b[g] + rng.normal(0, 1, n * days)
    m = MERF(n_iter=6, seed=0, n_jobs=1).fit(X, y, g)
    est = np.array([m.intercepts_[i] for i in range(n)])
    assert np.corrcoef(est, b)[0, 1] > 0.9
    # a new person with a large offset: calibration days must move the prediction towards the truth
    Xn = rng.normal(size=(6, 3))
    yn = 5 * Xn[:, 0] + 20 + rng.normal(0, 1, 6)
    pred = m.predict_new(Xn[:3], yn[:3], Xn[3:])
    assert np.mean(np.abs(pred - yn[3:])) < np.mean(np.abs(m.fixed(Xn[3:]) - yn[3:]))


def test_holm_adjustment():
    p = pd.Series([0.01, 0.04, 0.03, 0.5])
    assert holm(p).round(4).tolist() == [0.04, 0.09, 0.09, 0.5]


def synthetic_dataset(seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(7):
        a1c = rng.normal(5.7, 0.4)
        level = 110 + 15 * (a1c - 5.7) + rng.normal(0, 5)
        for t in range(6):
            x = rng.normal(size=4)
            rows.append({"subject": f"s{i}", "visit": pd.Timestamp("2026-01-01 07:00") + pd.Timedelta(days=t),
                         "MEAN24": level + 3 * x[0] + rng.normal(0, 2), "w_hr_mean": x[0], "w_hr_sd": x[1],
                         "rhr_mean": x[2], "diet_carb": x[3] * 50 + 200, "A1C": a1c})
    t = pd.DataFrame(rows)
    return Dataset(name="synthetic", label="synthetic", table=t, wearable=["w_hr_mean", "w_hr_sd", "rhr_mean"],
                   diet=["diet_carb"], mixed_covariates=["rhr_mean"], targets=["MEAN24"], k_values=[1, 2],
                   test_from=2)


def test_test_day_targets_never_reach_the_predictions():
    """Changing a person's test-day targets must leave every prediction for that person unchanged."""
    ds = synthetic_dataset()
    base = pd.DataFrame(run_target(ds, "MEAN24", "fixed")[0])
    victim = "s0"
    t = ds.table.copy()
    sel = (t["subject"] == victim) & (t["visit"] >= pd.Timestamp("2026-01-03 07:00"))
    t.loc[sel, "MEAN24"] = t.loc[sel, "MEAN24"] * 10
    ds.table = t
    pert = pd.DataFrame(run_target(ds, "MEAN24", "fixed")[0])
    a = base[base["subject"] == victim][MODELS].to_numpy()
    b = pert[pert["subject"] == victim][MODELS].to_numpy()
    assert a.shape == b.shape and a.size > 0
    np.testing.assert_allclose(a, b)


def test_covariate_prior_learns_the_line_and_leaves_less_to_shrink():
    """If a person's level follows HbA1c, the prior recovers the line and the unexplained between-person variance
    is smaller, so one calibration day gets less weight than with the plain population mean as the prior."""
    rng = np.random.default_rng(4)
    n, days = 300, 6
    x = rng.normal(5.7, 0.5, n)
    level = 100 + 20 * (x - 5.7) + rng.normal(0, 3, n)
    d = pd.DataFrame({"subject": np.repeat(np.arange(n), days), "A1C": np.repeat(x, days),
                      "y": np.repeat(level, days) + rng.normal(0, 6, n * days)})
    a, b, tau2_a, sigma2_a = covariate_prior(d, "y", "A1C")
    assert b == pytest.approx(20, rel=0.1)
    assert a + b * 5.7 == pytest.approx(100, abs=1)
    assert tau2_a == pytest.approx(9, rel=0.35)
    _, tau2, sigma2 = variance_components(d, "y")
    assert shrink_weight(1, tau2_a, sigma2_a) < shrink_weight(1, tau2, sigma2)


def test_mixed_model_uses_calibration_days_with_a_missing_covariate():
    """A calibration day whose covariate is missing must still move the person's intercept."""
    rng = np.random.default_rng(5)
    train = pd.DataFrame({"subject": np.repeat([f"t{i}" for i in range(20)], 5),
                          "y": np.repeat(rng.normal(100, 10, 20), 5) + rng.normal(0, 2, 100),
                          "c": rng.normal(size=100)})
    cal = pd.DataFrame({"subject": ["new"] * 3, "y": [160.0, 162.0, 158.0], "c": [np.nan] * 3})
    test = pd.DataFrame({"subject": ["new"] * 2, "y": [161.0, 159.0], "c": [0.1, -0.2]})
    pred = mixed_effects_predict(train, cal, test, "y", "new", ["c"], fallback=np.zeros(2))
    assert np.all(pred > 140)


def test_drift_compares_the_same_people_early_and_late():
    """No one's error changes with time, but the people with long records have small errors. Pooling everyone
    would show a spurious fall in error; the within-person estimate must be about zero."""
    rng = np.random.default_rng(6)
    rows = []
    for i in range(40):
        long_record = i < 20
        scale = 2.0 if long_record else 10.0
        for day in range(1, 9 if long_record else 3):
            rows.append({"dataset": "s", "target": "y", "k": 1, "subject": f"p{i}", "days_after": day, "y": 0.0,
                         **{m: rng.normal(0, scale) for m in ("Population RF", "Personal mean", "Shrunk mean",
                                                              "Shrunk to HbA1c", "Shrunk mean + D", "MERF")}})
    ps = pd.DataFrame(rows)
    e2 = ps["Shrunk mean"] ** 2
    pooled = np.sqrt(e2[ps["days_after"] >= 5].mean()) - np.sqrt(e2[ps["days_after"] <= 2].mean())
    assert pooled < -3                                   # the composition effect the naive estimate would show
    r = drift(ps, n_boot=200, seed=0).query("model == 'Shrunk mean'").iloc[0]
    assert r["n_people"] == 20
    assert abs(r["late_minus_early"]) < 0.6


def test_pooled_sign_flip_test_and_effect_size():
    from p2.pooled import log_mse_ratio, rmse_change, sign_flip_p
    pr = pd.DataFrame({"subject": ["a", "a", "b"], "y": [0.0, 0.0, 0.0], "A": [1.0, 1.0, 2.0], "B": [2.0, 2.0, 2.0]})
    assert log_mse_ratio(pr, "A", "B") == pytest.approx([np.log(0.25), 0.0])   # a: MSE 1 vs 4, b: 4 vs 4
    assert rmse_change(np.full(3, np.log(0.25))) == pytest.approx(-0.5)        # a quarter of the MSE = half the RMSE
    rng = np.random.default_rng(1)
    assert sign_flip_p([rng.normal(-0.5, 0.3, 9), rng.normal(-0.5, 0.3, 36)], n_draws=20_000) < 0.001
    assert sign_flip_p([np.array([0.3, -0.3, 0.1, -0.1]), np.array([0.5, -0.5])], n_draws=2_000) == 1.0
