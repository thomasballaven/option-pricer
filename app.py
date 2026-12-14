"""Interactive option pricer.   Run with:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

from pricer import bs_greeks, bs_price, crr_price, mc_price

st.set_page_config(page_title="Option Pricer", layout="wide")
st.title("European option pricer")
st.caption("Black-Scholes · Cox-Ross-Rubinstein binomial tree · Monte Carlo with variance reduction")

with st.sidebar:
    st.header("Parameters")
    kind = st.radio("Option", ["call", "put"], horizontal=True)
    S = st.number_input("Spot price S", value=100.0, min_value=0.01)
    K = st.number_input("Strike K", value=100.0, min_value=0.01)
    T = st.slider("Maturity T (years)", 0.05, 5.0, 1.0, 0.05)
    r = st.slider("Risk-free rate r (%)", 0.0, 10.0, 3.0, 0.25) / 100
    sigma = st.slider("Volatility σ (%)", 5.0, 100.0, 20.0, 1.0) / 100
    steps = st.select_slider("Binomial steps", [10, 50, 100, 250, 500, 1000], value=500)
    paths = st.select_slider("Monte Carlo paths", [1_000, 10_000, 50_000, 100_000, 500_000], value=100_000)

bs = bs_price(S, K, T, r, sigma, kind)
tree = crr_price(S, K, T, r, sigma, kind, steps)
american = crr_price(S, K, T, r, sigma, kind, steps, american=True)
mc, se = mc_price(S, K, T, r, sigma, kind, paths, seed=0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Black-Scholes", f"{bs:.4f}")
c2.metric("Binomial (European)", f"{tree:.4f}", f"{tree - bs:+.4f} vs BS", delta_color="off")
c3.metric("Monte Carlo", f"{mc:.4f}", f"± {1.96 * se:.4f} (95 %)", delta_color="off")
c4.metric("Binomial (American)", f"{american:.4f}", f"early-exercise premium {american - tree:+.4f}", delta_color="off")

st.subheader("Greeks (Black-Scholes)")
g = bs_greeks(S, K, T, r, sigma, kind)
cols = st.columns(5)
labels = {"delta": "Delta", "gamma": "Gamma", "vega": "Vega (per 1 vol pt)", "theta": "Theta (per day)", "rho": "Rho (per 1 rate pt)"}
for col, (k, v) in zip(cols, g.items()):
    col.metric(labels[k], f"{v:.4f}")

left, right = st.columns(2)
with left:
    st.subheader("Price vs. spot")
    spots = np.linspace(0.5 * K, 1.5 * K, 80)
    df = pd.DataFrame({
        "Option price": [bs_price(s, K, T, r, sigma, kind) for s in spots],
        "Payoff at maturity": [max(s - K, 0) if kind == "call" else max(K - s, 0) for s in spots],
    }, index=pd.Index(spots, name="Spot"))
    st.line_chart(df)
with right:
    st.subheader("Price vs. volatility, for several maturities")
    vols = np.linspace(0.05, 0.8, 40)
    df = pd.DataFrame({f"T = {m} y": [bs_price(S, K, m, r, v, kind) for v in vols] for m in (0.25, 1.0, 3.0)},
                      index=pd.Index(vols * 100, name="Volatility (%)"))
    st.line_chart(df)

st.subheader("Convergence of the numerical methods")
a, b = st.columns(2)
with a:
    n_steps = [5, 10, 25, 50, 100, 250, 500, 1000]
    st.line_chart(pd.DataFrame({"Binomial": [crr_price(S, K, T, r, sigma, kind, n) for n in n_steps],
                                "Black-Scholes": bs}, index=pd.Index(n_steps, name="Steps")))
with b:
    n_paths = [1_000, 5_000, 20_000, 100_000]
    rows = []
    for n in n_paths:
        _, plain = mc_price(S, K, T, r, sigma, kind, n, antithetic=False, control_variate=False, seed=1)
        _, reduced = mc_price(S, K, T, r, sigma, kind, n, seed=1)
        rows.append({"Plain MC": plain, "Antithetic + control variate": reduced})
    st.line_chart(pd.DataFrame(rows, index=pd.Index(n_paths, name="Paths")))
    st.caption("Standard error of the Monte Carlo estimate")
