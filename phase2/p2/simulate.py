"""Simulation and theory for the calibration study.

Model: a person's daily value is y = mu + b + e, with b ~ N(0, tau2) between people and e ~ N(0, sigma2) from day
to day. Reliability rho = tau2 / (tau2 + sigma2) is the share of the variance that lies between people.

Expected squared error on a later day (closed form):
  population mean           tau2 + sigma2
  personal mean of k days   sigma2 + sigma2 / k
  shrunk mean (known tau2)  sigma2 + tau2 sigma2 / (k tau2 + sigma2)
so the personal mean beats the population mean once k > sigma2 / tau2 = (1 - rho) / rho ("break-even days").

The simulation checks these formulas when tau2 and sigma2 are *estimated* from a small training group (15 or 44
people, as in BIG IDEAs and CGMacros), which is what the real predictor has to do.

Usage (from the phase2 folder):  python -m p2.simulate
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import TABLES
from .models import shrink_weight, variance_components

SEED = 42
RHOS = [0.2, 0.4, 0.6, 0.8, 0.9]
TRAIN_SIZES = [15, 44]
K_VALUES = [1, 2, 3, 4, 5]
DAYS_TRAIN, TEST_DAYS = 8, 5
N_TRAIN_SETS, N_TEST_PEOPLE = 300, 40


def theory(rho: float, k: int) -> dict:
    tau2, sigma2 = rho, 1 - rho
    return {"population mean": np.sqrt(tau2 + sigma2), "personal mean": np.sqrt(sigma2 + sigma2 / k),
            "shrunk mean": np.sqrt(sigma2 + tau2 * sigma2 / (k * tau2 + sigma2))}


def simulate(rho: float, n_train: int, rng: np.random.Generator) -> list[dict]:
    tau, sigma = np.sqrt(rho), np.sqrt(1 - rho)
    se = {(k, m): [] for k in K_VALUES for m in ("population mean", "personal mean", "shrunk mean")}
    for _ in range(N_TRAIN_SETS):
        b = rng.normal(0, tau, n_train)
        train = pd.DataFrame({"subject": np.repeat(np.arange(n_train), DAYS_TRAIN),
                              "y": np.repeat(b, DAYS_TRAIN) + rng.normal(0, sigma, n_train * DAYS_TRAIN)})
        mu, tau2_hat, sigma2_hat = variance_components(train, "y")
        bt = rng.normal(0, tau, N_TEST_PEOPLE)
        cal = bt[:, None] + rng.normal(0, sigma, (N_TEST_PEOPLE, max(K_VALUES)))
        test = bt[:, None] + rng.normal(0, sigma, (N_TEST_PEOPLE, TEST_DAYS))
        for k in K_VALUES:
            ybar = cal[:, :k].mean(axis=1)
            w = shrink_weight(k, tau2_hat, sigma2_hat)
            preds = {"population mean": np.full(N_TEST_PEOPLE, mu), "personal mean": ybar,
                     "shrunk mean": mu + w * (ybar - mu)}
            for m, p in preds.items():
                se[(k, m)].append(np.mean((test - p[:, None]) ** 2))
    rows = []
    for k in K_VALUES:
        th = theory(rho, k)
        for m in ("population mean", "personal mean", "shrunk mean"):
            rows.append({"rho": rho, "n_train": n_train, "k": k, "model": m,
                         "rmse_simulated": float(np.sqrt(np.mean(se[(k, m)]))), "rmse_theory": th[m]})
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = [r for rho in RHOS for n in TRAIN_SIZES for r in simulate(rho, n, rng)]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "simulation.csv", index=False)
    piv = out[out["n_train"] == 15].pivot_table(index=["rho", "model"], columns="k", values="rmse_simulated")
    print("Simulated RMSE (variance 1, 15 training people):")
    print(piv.round(3).to_string())
    worst = (out["rmse_simulated"] / out["rmse_theory"]).agg(["min", "max"])
    print("simulated / theory RMSE ratio, range:", worst.round(3).tolist())


if __name__ == "__main__":
    main()
