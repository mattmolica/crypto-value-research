"""When do altcoins, as a group, beat Bitcoin?

Earlier modules asked *which* tokens to buy. This one asks *when* alts as a
group have done better than simply holding BTC, and whether that "when" was
visible ahead of time.

Alt baskets (equal weight, bought at the start of each window and held):

    revenue     today's 153 revenue-earning tokens (FDV >= $10M at the start).
                Rich data (revenue history) but survivor-only, 2021 onward.
    eth         ETH alone, 2016 onward. The one big alt that existed through
                every cycle, so no picking with hindsight.
    top20_2018  the 20 biggest alts by market cap on 1 Jan 2018, held from
                then on, dead ones included (Bitcoin Gold, NEM, Lisk, ...).
    top20_2020  the same for 1 Jan 2020.

Signals, each a fixed yes/no rule chosen before looking at results (no
thresholds were tuned):

    btc_deep_drawdown   BTC is 50%+ below its all-time high
    btc_uptrend         BTC is above its 200-day average
    btc_up_13w          BTC rose over the last 13 weeks
    alts_up_vs_btc_13w  the basket rose vs BTC over the last 13 weeks
    alts_crashed        the basket's own value is 70%+ below its high so far
    revenue_rising      total protocol revenue (same tokens, 90d annualised)
                        is higher than 13 weeks earlier (revenue basket only;
                        it is also shown against the other baskets)

Every signal only uses data up to the window's start date.

Tests, each built to be hard to fool:

1. Signal on vs off. Average next-13-week (and 26-week) result of the basket
   vs BTC in weeks when the signal was on vs off. Weekly starts overlap, so the
   uncertainty comes from a block bootstrap (blocks of 26 weeks), not from
   pretending each week is independent.
2. Out of sample in time. The same comparison in the first and second half of
   each basket's history, and across four baskets. A real effect should keep
   its sign everywhere.
3. A switching strategy. Hold the alt basket while the signal is on and BTC
   while it is off, rebalanced weekly, against just holding BTC.

Limits: few independent periods (BTC's history has about three big cycles);
the revenue basket is survivors only; price only (no staking or payouts);
the 2018 and 2020 top-20 lists are approximate.

Usage:
    python -m crypto_value_research.regimes --history data/history/full_history.csv \
        --majors data/majors_daily.csv --out results/regimes.json
    (without --majors the daily prices are fetched from DefiLlama)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

MIN_FDV = 10e6
MIN_TOKENS = 10
HORIZONS = (13, 26)
BLOCK = 26  # weeks per bootstrap block
N_BOOT = 2000
SWITCH_COST = 0.005  # 0.5% each time the strategy swaps between alts and BTC

# Biggest alts by market cap (approximate, stablecoins left out), by CoinGecko id.
TOP20_2018 = (
    "ethereum", "ripple", "bitcoin-cash", "cardano", "litecoin", "nem", "iota", "stellar",
    "dash", "neo", "tron", "monero", "eos", "bitcoin-gold", "qtum", "icon",
    "ethereum-classic", "lisk", "nano", "binancecoin",
)
TOP20_2020 = (
    "ethereum", "ripple", "bitcoin-cash", "litecoin", "bitcoin-cash-sv", "eos", "binancecoin",
    "tezos", "stellar", "cardano", "tron", "monero", "leo-token", "chainlink", "huobi-token",
    "ethereum-classic", "neo", "crypto-com-chain", "cosmos", "dash",
)
COHORTS = {"top20_2018": ("2018-01-07", TOP20_2018), "top20_2020": ("2020-01-05", TOP20_2020)}
MAJOR_IDS = ("bitcoin",) + tuple(dict.fromkeys(TOP20_2018 + TOP20_2020))

SIGNALS = ("btc_deep_drawdown", "btc_uptrend", "btc_up_13w", "alts_up_vs_btc_13w",
           "alts_crashed", "revenue_rising")
LABELS = {
    "btc_deep_drawdown": "BTC 50%+ below its high",
    "btc_uptrend": "BTC above its 200-day average",
    "btc_up_13w": "BTC up over the last 13 weeks",
    "alts_up_vs_btc_13w": "Alts up vs BTC over the last 13 weeks",
    "alts_crashed": "Alts 70%+ below their high",
    "revenue_rising": "Protocol revenue up vs 13 weeks ago",
}
BASKET_LABELS = {
    "revenue": "153 revenue tokens (2021+, survivors only)",
    "eth": "ETH alone (2016+)",
    "top20_2018": "Top 20 alts of Jan 2018, held",
    "top20_2020": "Top 20 alts of Jan 2020, held",
}


# ---------------------------------------------------------------- data

def to_weekly(daily: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Last known daily price on each Sunday."""
    daily = daily.sort_index()
    daily.index = pd.to_datetime(daily.index).normalize()
    w = daily.resample("W-SUN").last().ffill(limit=2)
    return w[w.index <= daily.index.max()]  # drop a week that has not ended yet


def btc_state(btc_daily: pd.Series) -> pd.DataFrame:
    """Weekly BTC price with drawdown from its high and its 200-day average."""
    d = btc_daily.sort_index().copy()
    d.index = pd.to_datetime(d.index).normalize()
    d = d.asfreq("D").ffill()
    out = pd.DataFrame({"btc": d, "btc_high": d.cummax(), "btc_ma200": d.rolling(200, min_periods=200).mean()})
    return to_weekly(out)


def weekly_wide(hist: pd.DataFrame, col: str) -> pd.DataFrame:
    """Token history (long) -> weekly wide table date x symbol."""
    h = hist[pd.to_datetime(hist["date"]).dt.dayofweek == 6]
    w = h.pivot_table(index="date", columns="symbol", values=col, aggfunc="last")
    w.index = pd.to_datetime(w.index)
    return w.asfreq("7D")


def forward_basket_return(prices: pd.DataFrame, members: pd.DataFrame, h: int,
                          how: str = "mean") -> pd.Series:
    """Equal-weight buy-and-hold return over the next h weeks of the members at each start.

    A member whose price stops before the end counts at its last known price
    (so a dead token is held at whatever it was last worth, not dropped).
    """
    filled = prices.ffill()
    later = filled.shift(-h)
    rel = (later / prices).where(members & prices.notna())
    ok = later.notna().any(axis=1) & (np.arange(len(prices)) < len(prices) - h)
    agg = rel.median(axis=1) if how == "median" else rel.mean(axis=1)
    out = agg.where(ok & (members.sum(axis=1) > 0))
    return out - 1


def basket_index(prices: pd.DataFrame, members: pd.DataFrame) -> pd.Series:
    """Weekly-rebalanced equal-weight index of the members (starts at 1)."""
    r = (prices.ffill().shift(-1) / prices).where(members & prices.notna())
    wk = r.mean(axis=1).shift(1).fillna(1.0)
    idx = wk.cumprod()
    return idx[members.sum(axis=1).cumsum() > 0]


def aggregate_revenue_growth(revenue: pd.DataFrame, lag: int = 13) -> pd.Series:
    """Log change in total revenue over `lag` weeks, counting only tokens with revenue at both ends."""
    rev = revenue.where(revenue > 0)
    prev = rev.shift(lag)
    both = rev.notna() & prev.notna()
    now_sum = rev.where(both).sum(axis=1)
    prev_sum = prev.where(both).sum(axis=1)
    g = np.log(now_sum / prev_sum)
    return g.where((both.sum(axis=1) >= MIN_TOKENS) & (prev_sum > 0))


def make_baskets(hist: pd.DataFrame | None, majors: pd.DataFrame) -> dict[str, dict]:
    """Each basket: weekly members, prices, and the dates it is defined on."""
    out: dict[str, dict] = {}
    mw = to_weekly(majors)
    if hist is not None and len(hist):
        p = weekly_wide(hist, "price")
        fdv = weekly_wide(hist, "fdv").reindex_like(p)
        members = (fdv >= MIN_FDV) & p.notna()
        members = members[members.sum(axis=1) >= MIN_TOKENS]
        out["revenue"] = {"prices": p.loc[members.index.min():], "members": members.reindex(p.loc[members.index.min():].index, fill_value=False)}
    if "ethereum" in mw:
        p = mw[["ethereum"]].dropna()
        p = p.loc[p.index >= pd.Timestamp("2016-01-03")]
        out["eth"] = {"prices": p, "members": p.notna()}
    for name, (start, ids) in COHORTS.items():
        ids = [i for i in ids if i in mw]
        p = mw[ids].loc[pd.Timestamp(start):]
        if p.empty:
            continue
        # members = every coin of the cohort that had a price on the formation date, forever after
        alive0 = p.iloc[0].notna()
        members = pd.DataFrame(np.repeat(alive0.to_numpy()[None, :], len(p), axis=0), index=p.index, columns=p.columns)
        out[name] = {"prices": p, "members": members}
    return out


def signals_for(basket: dict, btc: pd.DataFrame, rev_growth: pd.Series | None) -> pd.DataFrame:
    """Yes/no signals known at each week's start, aligned to the basket's dates."""
    idx = basket["prices"].index
    b = btc.reindex(idx, method="ffill")
    alt = basket_index(basket["prices"], basket["members"]).reindex(idx)
    s = pd.DataFrame(index=idx)
    s["btc_deep_drawdown"] = (b["btc"] / b["btc_high"] <= 0.5).where(b["btc"].notna())
    s["btc_uptrend"] = (b["btc"] > b["btc_ma200"]).where(b["btc_ma200"].notna())
    lb = np.log(b["btc"])
    s["btc_up_13w"] = (lb.diff(13) > 0).where(lb.diff(13).notna())
    la = np.log(alt)
    rel = la.diff(13) - lb.diff(13)
    s["alts_up_vs_btc_13w"] = (rel > 0).where(rel.notna())
    s["alts_crashed"] = (alt / alt.cummax() <= 0.3).where(alt.notna())
    if rev_growth is not None:
        g = rev_growth.reindex(idx)
        s["revenue_rising"] = (g > 0).where(g.notna())
    else:
        s["revenue_rising"] = np.nan
    return s.astype(float)


def forward_excess(basket: dict, btc: pd.DataFrame, h: int, how: str = "mean") -> pd.Series:
    """Next-h-week basket return vs BTC, as a log ratio (0 = tied).

    how="mean" is the basket you could buy; how="median" is the typical token,
    which one moonshot can't move.
    """
    idx = basket["prices"].index
    alt = forward_basket_return(basket["prices"], basket["members"], h, how)
    b = btc["btc"].reindex(idx, method="ffill")
    btc_ret = b.shift(-h) / b - 1
    return np.log1p(alt) - np.log1p(btc_ret)


# ---------------------------------------------------------------- 1-2. signal on vs off

def block_bootstrap_diff(y: pd.Series, s: pd.Series, block: int = BLOCK, n: int = N_BOOT,
                         seed: int = 0) -> tuple[float, float, float]:
    """Mean(y | s on) - mean(y | s off), with a 90% interval and a two-sided p from a moving block bootstrap."""
    ok = y.notna() & s.notna()
    y, s = y[ok].to_numpy(), s[ok].to_numpy().astype(bool)
    if s.sum() < 4 or (~s).sum() < 4:
        return math.nan, math.nan, math.nan
    diff = y[s].mean() - y[~s].mean()
    rng = np.random.default_rng(seed)
    m = len(y)
    b = min(block, max(1, m // 4))
    nb = math.ceil(m / b)
    diffs = []
    for _ in range(n):
        starts = rng.integers(0, m - b + 1, nb)
        ix = (starts[:, None] + np.arange(b)[None, :]).ravel()[:m]
        yy, ss = y[ix], s[ix]
        if ss.sum() and (~ss).sum():
            diffs.append(yy[ss].mean() - yy[~ss].mean())
    diffs = np.array(diffs)
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    # p: how often the bootstrap distribution, re-centred on 0, is as extreme as the observed diff
    p = float(np.mean(np.abs(diffs - diffs.mean()) >= abs(diff)))
    return float(diff), float(p), float(hi - lo)


def compare(y: pd.Series, s: pd.Series, boot: bool = True) -> dict:
    ok = y.notna() & s.notna()
    y, s = y[ok], s[ok].astype(bool)
    on, off = y[s], y[~s]
    if boot:
        diff, p, width = block_bootstrap_diff(y, s.astype(float))
    else:
        diff = float(on.mean() - off.mean()) if len(on) >= 4 and len(off) >= 4 else math.nan
        p = width = math.nan
    return {
        "weeks": int(len(y)), "weeks_on": int(s.sum()),
        "on_avg": float(np.expm1(on.mean())) if len(on) else math.nan,
        "off_avg": float(np.expm1(off.mean())) if len(off) else math.nan,
        "on_beat_share": float((on > 0).mean()) if len(on) else math.nan,
        "off_beat_share": float((off > 0).mean()) if len(off) else math.nan,
        "diff": diff, "p": p, "ci90_width": width,
    }


def signal_table(y: pd.Series, sig: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid = y.dropna().index
    if len(valid) == 0:
        return pd.DataFrame()
    mid = valid[len(valid) // 2]
    for name in SIGNALS:
        s = sig[name]
        if s.notna().sum() == 0:
            continue
        r = {"signal": name, "label": LABELS[name], **compare(y, s)}
        first = compare(y[y.index < mid], s[s.index < mid], boot=False)
        second = compare(y[y.index >= mid], s[s.index >= mid], boot=False)
        r["first_half_diff"] = first["diff"]
        r["second_half_diff"] = second["diff"]
        r["split_date"] = str(mid.date())
        loyo = [compare(y[y.index.year != yr], s[s.index.year != yr], boot=False)["diff"]
                for yr in sorted(set(y.dropna().index.year))]
        loyo = [d for d in loyo if not math.isnan(d)]
        r["drop_one_year_min"] = min(loyo) if loyo else math.nan
        r["drop_one_year_max"] = max(loyo) if loyo else math.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. switching strategy

def switching(basket: dict, btc: pd.DataFrame, s: pd.Series, cost: float = SWITCH_COST) -> dict:
    """Hold alts while the signal is on, BTC while off; weekly. Growth of $1 vs holding BTC or alts."""
    idx = basket["prices"].index
    alt_r = (basket_index(basket["prices"], basket["members"]).reindex(idx).pct_change()).shift(-1)
    b = btc["btc"].reindex(idx, method="ffill")
    btc_r = (b.pct_change()).shift(-1)
    pos = s.reindex(idx)
    ok = alt_r.notna() & btc_r.notna() & pos.notna()
    alt_r, btc_r, pos = alt_r[ok], btc_r[ok], pos[ok].astype(bool)
    strat = np.where(pos, alt_r, btc_r)
    switches = pos.astype(int).diff().abs().fillna(0).to_numpy()
    strat = (1 + strat) * (1 - cost * switches) - 1
    grow = lambda r: float(np.prod(1 + np.asarray(r)))  # noqa: E731
    return {
        "start": str(pos.index.min().date()) if len(pos) else None,
        "end": str(pos.index.max().date()) if len(pos) else None,
        "strategy": grow(strat), "hold_btc": grow(btc_r), "hold_alts": grow(alt_r),
        "share_in_alts": float(pos.mean()) if len(pos) else math.nan,
        "switches": int(switches.sum()),
    }


def learn_as_you_go(basket: dict, btc: pd.DataFrame, s: pd.Series, h: int = 13, warmup: int = 104,
                    cost: float = SWITCH_COST) -> dict:
    """Out-of-sample switching: each week, look only at finished past windows.

    At week t, take every earlier start whose h-week result was already known
    (start <= t - h), average the alts-vs-BTC result separately for weeks the
    signal was on and off, and hold alts next week only if the average for
    today's signal state is above zero. Nothing about the direction of the
    signal is decided in advance. The first `warmup` weeks only collect data.
    """
    idx = basket["prices"].index
    y = forward_excess(basket, btc, h)
    alt_r = basket_index(basket["prices"], basket["members"]).reindex(idx).pct_change().shift(-1)
    b = btc["btc"].reindex(idx, method="ffill")
    btc_r = b.pct_change().shift(-1)
    sv = s.reindex(idx).to_numpy()
    yv = y.to_numpy()
    first = np.argmax(~np.isnan(sv)) if (~np.isnan(sv)).any() else len(idx)
    pos, rets_s, rets_b, rets_a, dates = [], [], [], [], []
    for t in range(first + warmup, len(idx)):
        if np.isnan(sv[t]) or np.isnan(alt_r.iloc[t]) or np.isnan(btc_r.iloc[t]):
            continue
        past = slice(first, t - h + 1)
        ps, py = sv[past], yv[past]
        ok = ~np.isnan(ps) & ~np.isnan(py)
        same = ok & (ps == sv[t])
        hold_alts = bool(same.sum() >= 8 and py[same].mean() > 0)
        pos.append(hold_alts)
        rets_a.append(alt_r.iloc[t]); rets_b.append(btc_r.iloc[t]); dates.append(idx[t])
    if not pos:
        return {}
    pos_a = np.array(pos)
    sw = np.abs(np.diff(pos_a.astype(int), prepend=pos_a[0]))
    strat = (1 + np.where(pos_a, rets_a, rets_b)) * (1 - cost * sw) - 1
    return {
        "start": str(dates[0].date()), "end": str(dates[-1].date()),
        "strategy": float(np.prod(1 + strat)), "hold_btc": float(np.prod(1 + np.array(rets_b))),
        "hold_alts": float(np.prod(1 + np.array(rets_a))),
        "share_in_alts": float(pos_a.mean()), "switches": int(sw.sum()),
    }


# ---------------------------------------------------------------- driver

def _rec(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def run(hist: pd.DataFrame | None, majors: pd.DataFrame) -> dict:
    btc = btc_state(majors["bitcoin"].dropna())
    rev_growth = None
    if hist is not None and len(hist):
        rev_growth = aggregate_revenue_growth(weekly_wide(hist, "revenue_annual_90d"))
    baskets = make_baskets(hist, majors)
    out: dict = {"baskets": {}}
    for name, bk in baskets.items():
        sig = signals_for(bk, btc, rev_growth)
        res = {"label": BASKET_LABELS[name], "start": str(bk["prices"].index.min().date()),
               "end": str(bk["prices"].index.max().date()), "horizons": {}, "strategies": {}}
        for h in HORIZONS:
            y = forward_excess(bk, btc, h)
            res["horizons"][str(h)] = {
                "weeks": int(y.notna().sum()),
                "avg_vs_btc": float(np.expm1(y.mean())),
                "beat_share": float((y.dropna() > 0).mean()),
                "signals": _rec(signal_table(y, sig)),
            }
            if name == "revenue":  # many tokens: also check the typical token, not just the basket
                ym = forward_excess(bk, btc, h, how="median")
                res["horizons"][str(h)]["median_token"] = {
                    "avg_vs_btc": float(np.expm1(ym.mean())),
                    "beat_share": float((ym.dropna() > 0).mean()),
                    "signals": _rec(signal_table(ym, sig)),
                }
        res["learn_as_you_go"] = {}
        for name_s in SIGNALS:
            if sig[name_s].notna().sum():
                res["strategies"][name_s] = switching(bk, btc, sig[name_s])
                res["learn_as_you_go"][name_s] = learn_as_you_go(bk, btc, sig[name_s])
        idx = basket_index(bk["prices"], bk["members"])
        b = btc["btc"].reindex(idx.index, method="ffill")
        res["path"] = [{"date": str(d.date()), "alts": float(a), "btc": float(v / b.dropna().iloc[0])}
                       for d, a, v in zip(idx.index, idx, b) if not math.isnan(v)]
        out["baskets"][name] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--history", help="full_history.csv from `history` (adds the revenue basket)")
    ap.add_argument("--majors", help="CSV of daily prices, one column per CoinGecko id (default: fetch)")
    ap.add_argument("--save-majors", help="write the fetched daily prices here")
    ap.add_argument("--out", default="regimes.json")
    args = ap.parse_args(argv)
    hist = pd.read_csv(args.history, parse_dates=["date"]) if args.history else None
    if args.majors:
        majors = pd.read_csv(args.majors, index_col=0, parse_dates=True)
    else:
        from datetime import datetime, timezone

        from .sources import llama_prices
        start = int(datetime(2015, 8, 1, tzinfo=timezone.utc).timestamp())
        majors = pd.DataFrame({i: llama_prices.fetch_price_history(i, start=start) for i in MAJOR_IDS})
        if args.save_majors:
            majors.to_csv(args.save_majors)
    res = run(hist, majors)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    cols = ["signal", "weeks_on", "on_avg", "off_avg", "on_beat_share", "off_beat_share", "diff", "p",
            "first_half_diff", "second_half_diff", "drop_one_year_min", "drop_one_year_max"]
    for name, r in res["baskets"].items():
        print(f"\n######## {name}: {r['label']} ({r['start']} to {r['end']})")
        for h, hr in r["horizons"].items():
            print(f"-- next {h} weeks: {hr['weeks']} weekly starts, avg vs BTC {hr['avg_vs_btc']:+.1%}, "
                  f"beat BTC {hr['beat_share']:.0%}")
            t = pd.DataFrame(hr["signals"])
            if not t.empty:
                print(t[cols].round(3).to_string(index=False))
            if "median_token" in hr:
                mt = hr["median_token"]
                print(f"   typical (median) token: avg vs BTC {mt['avg_vs_btc']:+.1%}, beat BTC {mt['beat_share']:.0%}")
                print(pd.DataFrame(mt["signals"])[cols].round(3).to_string(index=False))
        print("-- switching strategy ($1 grows to):")
        print(pd.DataFrame(r["strategies"]).T[["strategy", "hold_btc", "hold_alts", "share_in_alts", "switches"]]
              .round(2).to_string())
        print("-- learn-as-you-go switching, out of sample ($1 grows to):")
        print(pd.DataFrame({k: v for k, v in r["learn_as_you_go"].items() if v}).T[
            ["start", "strategy", "hold_btc", "hold_alts", "share_in_alts", "switches"]].round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
