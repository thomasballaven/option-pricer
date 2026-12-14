"""Monte Carlo pricing of European options under geometric Brownian motion.

Two variance-reduction techniques:
- antithetic variates: for every draw Z also use -Z (the two errors partly cancel);
- control variate: S_T itself, whose risk-neutral expectation S*e^{rT} is known exactly.
  We correct the payoff average by how far the simulated mean of S_T is from its true value.
"""
from __future__ import annotations

import numpy as np


def mc_price(S, K, T, r, sigma, kind="call", n_paths=100_000,
             antithetic=True, control_variate=True, seed=None) -> tuple[float, float]:
    """Returns (price, standard error)."""
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal(n)
    if antithetic:
        Z = np.concatenate([Z, -Z])

    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    X = np.exp(-r * T) * payoff

    Y = np.exp(-r * T) * ST                            # control: E[Y] = S exactly

    if antithetic:                                     # pairs are dependent: average them first
        X, Y = 0.5 * (X[:n] + X[n:]), 0.5 * (Y[:n] + Y[n:])

    if control_variate:
        cov = np.cov(X, Y)
        beta = cov[0, 1] / cov[1, 1]                   # optimal coefficient (regression of X on Y)
        X = X - beta * (Y - S)

    return float(X.mean()), float(X.std(ddof=1) / np.sqrt(len(X)))
