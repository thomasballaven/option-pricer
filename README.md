# Multi-Model Option Pricer

Prices European options with three independent methods and checks that they agree,
with an interactive Streamlit dashboard for the Greeks and price sensitivities.

| Method | Idea | File |
|---|---|---|
| **Black-Scholes** | Closed-form solution under geometric Brownian motion; also gives the Greeks | `pricer/black_scholes.py` |
| **Cox-Ross-Rubinstein binomial tree** | The stock moves up or down at each step; the option is valued backwards from maturity. Also prices **American** options (early exercise) | `pricer/binomial.py` |
| **Monte Carlo** | Simulate many terminal prices and average the discounted payoff, with **antithetic variates** and a **control variate** (the stock price itself, whose expectation is known) to cut the error | `pricer/monte_carlo.py` |

## Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

- prices from the three methods side by side, with the Monte Carlo 95 % confidence interval
- early-exercise premium of the American option
- Greeks: delta, gamma, vega, theta, rho
- price as a function of spot, and of volatility for several maturities
- convergence of the binomial tree to Black-Scholes as the number of steps grows, and the drop in Monte
  Carlo standard error brought by variance reduction

## Checks (`pytest`)

- put-call parity holds for the Black-Scholes prices
- the binomial tree converges to Black-Scholes (2 000 steps, error < 0.005)
- the Monte Carlo price lies within 4 standard errors of Black-Scholes
- variance reduction at least halves the Monte Carlo standard error
- an American put is worth at least the European put; an American call on a non-dividend stock is
  worth exactly the European call
- delta matches a finite-difference derivative of the price

## Use as a library

```python
from pricer import bs_price, bs_greeks, crr_price, mc_price

bs_price(S=100, K=105, T=0.75, r=0.03, sigma=0.25, kind="call")
crr_price(100, 105, 0.75, 0.03, 0.25, kind="put", steps=1000, american=True)
price, std_error = mc_price(100, 105, 0.75, 0.03, 0.25, n_paths=200_000)
```
