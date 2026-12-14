"""Black-Scholes closed-form price and Greeks for European options (no dividends)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, kind: str = "call") -> float:
    """S spot, K strike, T maturity in years, r risk-free rate, sigma volatility (annual)."""
    if T <= 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if kind == "call":
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, kind: str = "call") -> dict:
    """Sensitivities of the price.

    delta: per 1 unit of spot · gamma: change of delta per 1 unit of spot
    vega: per 1 percentage point of volatility · theta: per calendar day · rho: per 1 point of rate
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    pdf, disc = norm.pdf(d1), np.exp(-r * T)
    gamma = pdf / (S * sigma * np.sqrt(T))
    vega = S * pdf * np.sqrt(T) / 100
    if kind == "call":
        delta = norm.cdf(d1)
        theta = (-S * pdf * sigma / (2 * np.sqrt(T)) - r * K * disc * norm.cdf(d2)) / 365
        rho = K * T * disc * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * pdf * sigma / (2 * np.sqrt(T)) + r * K * disc * norm.cdf(-d2)) / 365
        rho = -K * T * disc * norm.cdf(-d2) / 100
    return {k: float(v) for k, v in
            dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho).items()}
