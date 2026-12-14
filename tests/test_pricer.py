import numpy as np
import pytest

from pricer import bs_greeks, bs_price, crr_price, mc_price

P = dict(S=100, K=105, T=0.75, r=0.03, sigma=0.25)


def test_put_call_parity():
    c, p = bs_price(**P, kind="call"), bs_price(**P, kind="put")
    assert c - p == pytest.approx(P["S"] - P["K"] * np.exp(-P["r"] * P["T"]))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_converges_to_black_scholes(kind):
    assert crr_price(**P, kind=kind, steps=2000) == pytest.approx(bs_price(**P, kind=kind), abs=5e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_monte_carlo_within_error(kind):
    price, se = mc_price(**P, kind=kind, n_paths=200_000, seed=1)
    assert abs(price - bs_price(**P, kind=kind)) < 4 * se


def test_variance_reduction_lowers_error():
    _, se_plain = mc_price(**P, n_paths=100_000, antithetic=False, control_variate=False, seed=2)
    _, se_both = mc_price(**P, n_paths=100_000, seed=2)
    assert se_both < 0.5 * se_plain


def test_american_put_worth_at_least_european():
    assert crr_price(**P, kind="put", american=True) >= crr_price(**P, kind="put") - 1e-12
    # no early exercise premium for a call without dividends
    assert crr_price(**P, american=True) == pytest.approx(crr_price(**P))


def test_delta_matches_finite_difference():
    h = 0.01
    fd = (bs_price(P["S"] + h, *list(P.values())[1:]) - bs_price(P["S"] - h, *list(P.values())[1:])) / (2 * h)
    assert bs_greeks(**P)["delta"] == pytest.approx(fd, rel=1e-5)
