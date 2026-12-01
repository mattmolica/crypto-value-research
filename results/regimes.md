# When do altcoins, as a group, beat Bitcoin?

Run 2026-12-01 with `python -m crypto_value_research.regimes` (see the module
docstring for the method). Raw numbers: [regimes.json](regimes.json).

## Short answer

Not predictably. None of the classic "alt season" signals (BTC trending up,
BTC after a crash, alts after a crash) told you ahead of time when alts would
beat BTC in a way that held across baskets and time. Two patterns did repeat,
and both are warnings, not buy signals:

1. **Alts that just beat BTC tend to give it back.** If the basket rose vs BTC
   over the last 13 weeks, the typical revenue token did 16 points worse vs BTC
   over the next 13 weeks (-18.5% vs -4.6%), in both halves of the data and with
   any single year left out. Same sign in both top-20 cohorts. Not in ETH.
2. **Rising protocol revenue came before alts lagging.** When total revenue was
   higher than 13 weeks earlier, every basket did worse vs BTC over the next 13
   weeks (typical revenue token -22.8% vs -9.8%; Jan-2018 top 20 -12% vs -3%).
   Revenue is paid in dollars and rises with prices and trading volume, so it
   peaks late in rallies. This only covers 2021-10 to 2026-11, about one cycle.

Even in the best state (revenue falling and alts not recently up), the typical
token still trailed BTC (-6.8% per 13 weeks). Timing reduces how badly alts
lag; it did not find a reliable window where they lead.

## Baskets

| Basket | From | Next 13 weeks vs BTC (avg) | Share of weeks alts beat BTC |
|---|---|---|---|
| 153 revenue tokens, equal weight (survivors only) | 2020-08 | +6.1% | 53% |
| same, typical (median) token | 2020-08 | -13.8% | 19% |
| ETH alone | 2016-01 | +2.7% | 42% |
| Top 20 alts of Jan 2018, held (dead ones included) | 2018-01 | -7.3% | 28% |
| Top 20 alts of Jan 2020, held | 2020-01 | -2.6% | 36% |

The equal-weight revenue basket looks good only because it holds today's
survivors and a few huge winners lift the average. The two top-20 cohorts were
picked with no hindsight and are the fairest test of "buy the big alts".

## Signals, next 13 weeks, signal on minus off (log points vs BTC)

| Signal | Revenue (typical token) | ETH | Top 20 of 2018 | Top 20 of 2020 | Same sign both halves? |
|---|---|---|---|---|---|
| BTC 50%+ below its high | +0.05 | -0.13 | -0.03 | +0.01 | no |
| BTC above 200-day average | -0.09 | +0.09 | -0.02 | -0.02 | no (ETH: +0.22 to 2021, -0.04 after) |
| BTC up over 13 weeks | -0.04 | +0.12 | -0.03 | -0.01 | no |
| Alts up vs BTC over 13 weeks | **-0.16** | -0.01 | -0.04 | -0.06 | yes, except ETH |
| Alts 70%+ below their high | +0.12 | -0.05 | -0.02 | -0.05 | no / too few weeks |
| Protocol revenue up vs 13 weeks ago | **-0.16** | -0.13 | **-0.10** | **-0.11** | yes (short history) |

Weekly start dates overlap, so p-values come from a block bootstrap with
26-week blocks. 6 signals x 4 baskets x 2 horizons is 48 comparisons, so a
single p under 0.05 means little; the table asks for the same sign everywhere.

## Out of sample: learning as you go

Each week, a rule that could only see finished past windows chose alts or BTC
for the next week depending on whether alts had beaten BTC in past weeks with
the same signal state. It mostly ended up stuck on one side: always alts for
the survivor revenue basket, always BTC for the 2018 cohort. For the Jan 2020
cohort every signal lost to just holding BTC. The only wins were ETH with
"BTC up over 13 weeks" ($11.4 vs $8.5 for BTC since 2018) and the survivor
basket, which beats BTC whatever you do.

## The old "alt season" rule faded

For ETH from 2016 to May 2021, BTC being above its 200-day average came before
ETH beating BTC (+0.22 log points over 13 weeks). From May 2021 on the sign
flipped (-0.04). A rule that worked in the 2017 cycle stopped working after.

## Limits

- About three BTC cycles in total, and one for the revenue signal: few truly
  independent periods.
- The revenue basket is today's survivors; the top-20 lists for 2018 and 2020
  are approximate.
- Price only: no staking rewards or holder payouts.
- The signals were chosen from common market lore before looking, with fixed
  thresholds, but they are not the only ones anyone could have tried.
