"""Cox-Ross-Rubinstein binomial tree (European and American exercise)."""
from __future__ import annotations

import numpy as np


def crr_price(S, K, T, r, sigma, kind="call", steps=500, american=False) -> float:
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))          # up move
    d = 1 / u                                # down move
    p = (np.exp(r * dt) - d) / (u - d)       # risk-neutral probability of an up move
    disc = np.exp(-r * dt)

    # prices at maturity: S * u^j * d^(steps-j), j = number of up moves
    j = np.arange(steps + 1)
    ST = S * u**j * d ** (steps - j)
    payoff = lambda s: np.maximum(s - K, 0) if kind == "call" else np.maximum(K - s, 0)
    values = payoff(ST)

    # walk back through the tree: value = discounted expectation (or exercise now if better)
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            Sn = S * u ** np.arange(n + 1) * d ** (n - np.arange(n + 1))
            values = np.maximum(values, payoff(Sn))
    return float(values[0])
