# Rerun plan, written before the rerun

Written 16 December 2026, after the first full run with the local model and
before the second. The point of writing it first is that the changes below are
fixed in advance and the second run is reported whatever it shows.

## First run

Messy message set, read by Qwen 3.6 35B on a laptop.

| | |
|---|---|
| Messages read correctly (type, instrument, direction) | 90.6% (rules: 46.3%) |
| Learned scores against hidden skill, correlation | 0.70 (desk priors alone: 0.41) |
| Profit against equal weighting, June 2026 on | +7%, Sharpe 3.8 against 3.9 |
| Hit rate, highest-weight fifth against lowest | 51% against 51% |

Reading and skill recovery worked. The trading comparison did not show a
clear gain from weighting.

## Two changes, and why

**1. Most simulated sources now have no skill.**
In the first world, 27 of 39 source-and-type cells had positive skill, so
following everyone was already a good strategy and left little to gain. That
is not what a desk faces. In the new world 7 cells are clearly skilled, 4 are
mildly skilled, 1 is reliably wrong and 27 are noise. This is a change to the
test, not to the method.

**2. A source is only traded against when the evidence is strong.**
In the first run, calls with a negative weight lost money out of sample (203
calls, average outcome -0.06). A slightly negative score is usually bad luck,
not a bad source. The new rule: a negative score sets the weight to zero, and
the source is faded only when its t-statistic is -2 or lower on at least 15
scored days. The same rule applies to the desk-priors baseline, where a low
rating now means "ignore", not "fade".

Nothing else in the scoring changes. The prior strength (20 days), the horizon
defaults, the out-of-sample date and the random seed stay as they were.

## Also changed, not part of the method

The rewrite prompt is tidied (varied small talk, no copied instructions). It
affects how the fake messages read, not how they are scored.

## What will be reported

The same four numbers as the table above, from one run, with no further
changes made after seeing them.

## Result of that run

Extraction all right 89.6% (rules on the same text 49.7%). Learned scores against
true skill 0.63 (priors 0.42). Out of sample, learned weights made less than equal
weight: Sharpe 2.86 against 4.35 on the backtest as it was then.

## Fixes made after seeing the result

These were made after the result was known, so they are listed here and not
presented as part of the plan.

1. Reading. The model read "lifting offers" correctly 43% of the time and "hitting
   bids" 71%. Four such errors in the most trusted source, on large-move days,
   explained the weak top weight group. The extraction prompt (v4) now spells out
   that shorthand with examples.
2. Test data. The rewrite step itself turned "hitting bids" into "buying" in 8
   messages. `uv run bbg-rewrite --repair` puts the original text back for those,
   and new rewrites are checked for it.
3. Backtest. Position size used the average weight of the whole sample, which
   looks ahead. Profit was booked on the day a call ended and days without a
   call were left out of the Sharpe ratio. The backtest is now a daily
   marked-to-market book. Each strategy is sized to the same yearly volatility
   from its own results over the previous 60 trading days, and the first 40
   days are not traded.

The scoring rule, shrinkage, fade rule, out-of-sample date and seed are unchanged.
On the original extraction, fix 3 alone gives Sharpe 3.0 for learned weights
against 4.0 for equal weight out of sample, so the earlier conclusion stands
until the extraction is rerun.

## Result after the fixes

Extraction all right 92.2% (flow direction 97.3%, from 88.6%). Learned scores
against true skill 0.63. Out of sample the three strategies are level, Sharpe
4.35 equal weight, 4.39 desk priors, 4.36 learned weights. Calls grouped by
weight improve steadily from +0.08 in the lowest fifth to +0.32 in the highest.
`docs/research_memo.md` has the ranking test on both reads.
