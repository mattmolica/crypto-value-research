import math

import numpy as np
import pandas as pd

from crypto_value_research import regimes


def weekly(n=10, start="2021-01-03"):
    return pd.date_range(start, periods=n, freq="7D")


def test_forward_basket_return_equal_weight_and_dead_tokens_kept():
    idx = weekly(4)
    prices = pd.DataFrame({"A": [1.0, 2.0, 2.0, 2.0], "B": [1.0, 0.5, np.nan, np.nan]}, index=idx)
    members = prices.notna()
    r = regimes.forward_basket_return(prices, members, h=1)
    assert math.isclose(r.iloc[0], (2.0 + 0.5) / 2 - 1)
    # B stops trading after week 1: it is held at its last price, not dropped
    r2 = regimes.forward_basket_return(prices, members, h=2)
    assert math.isclose(r2.iloc[0], (2.0 + 0.5) / 2 - 1)
    assert math.isnan(r.iloc[-1])  # no future yet


def test_aggregate_revenue_growth_uses_same_tokens_at_both_ends():
    idx = weekly(3)
    rev = pd.DataFrame({f"T{i}": [10.0, 10.0, 20.0] for i in range(10)}, index=idx)
    rev["NEW"] = [np.nan, np.nan, 1e9]  # a new token must not count as growth
    g = regimes.aggregate_revenue_growth(rev, lag=2)
    assert math.isclose(g.iloc[2], math.log(2))
    assert math.isnan(g.iloc[0])


def test_btc_state_drawdown_and_trend():
    days = pd.date_range("2020-01-01", periods=400, freq="D")
    price = pd.Series(np.r_[np.linspace(100, 200, 200), np.linspace(200, 80, 200)], index=days)
    st = regimes.btc_state(price)
    last = st.iloc[-1]
    assert last["btc_high"] == 200
    assert last["btc"] / last["btc_high"] < 0.5
    assert last["btc"] < last["btc_ma200"]
    assert (st.index.dayofweek == 6).all()


def planted(n=300, seed=1):
    """Alts beat BTC by 5% a week whenever the planted signal is on, lose 5% when off."""
    rng = np.random.default_rng(seed)
    idx = weekly(n)
    on = (np.sin(np.arange(n) / 8) > 0).astype(float)
    alt_w = np.where(on == 1, 0.05, -0.05) + rng.normal(0, 0.01, n)
    alt = pd.DataFrame({"X": np.exp(np.cumsum(np.r_[0, alt_w[:-1]]))}, index=idx)
    btc = pd.DataFrame({"btc": 1.0}, index=idx)
    return {"prices": alt, "members": alt.notna()}, btc, pd.Series(on, index=idx)


def test_signal_comparison_finds_planted_effect():
    bk, btc, on = planted()
    y = regimes.forward_excess(bk, btc, h=1)
    res = regimes.compare(y, on)
    assert res["diff"] > 0.08
    assert res["p"] < 0.05
    assert res["on_beat_share"] > 0.9 and res["off_beat_share"] < 0.1


def test_bootstrap_finds_nothing_in_noise():
    rng = np.random.default_rng(3)
    idx = weekly(300)
    y = pd.Series(rng.normal(0, 0.1, 300), index=idx)
    s = pd.Series((rng.random(300) > 0.5).astype(float), index=idx)
    diff, p, _ = regimes.block_bootstrap_diff(y, s, n=500)
    assert abs(diff) < 0.05 and p > 0.05


def test_learn_as_you_go_learns_the_planted_rule_without_peeking():
    bk, btc, on = planted()
    res = regimes.learn_as_you_go(bk, btc, on, h=1, warmup=52, cost=0)
    assert res["strategy"] > res["hold_btc"] and res["strategy"] > res["hold_alts"]
    # flipping the future after the warm-up can't help a rule that only sees the past
    flipped = on.copy()
    flipped.iloc[200:] = 1 - flipped.iloc[200:]
    res2 = regimes.learn_as_you_go(bk, btc, flipped, h=1, warmup=52, cost=0)
    assert res2["strategy"] < res["strategy"]


def test_run_end_to_end_on_synthetic_majors():
    days = pd.date_range("2017-06-01", periods=1500, freq="D")
    rng = np.random.default_rng(0)
    majors = pd.DataFrame({i: np.exp(np.cumsum(rng.normal(0, 0.03, len(days)))) for i in regimes.MAJOR_IDS},
                          index=days)
    out = regimes.run(None, majors)
    assert set(out["baskets"]) == {"eth", "top20_2018", "top20_2020"}
    sigs = out["baskets"]["eth"]["horizons"]["13"]["signals"]
    assert {s["signal"] for s in sigs} >= {"btc_uptrend", "btc_deep_drawdown"}
