# Does ranking by source score pick better messages?

17 December 2026. Numbers are from one run of 2,000 simulated messages
read by a local model, out of sample from 2026-06-01, and from 40 simulated
message sets per scenario. Reproduce with `uv run bbg-ranking` and
`uv run bbg-ranking-worlds`.

## Hypothesis

A desk can only read a few messages a day. If the learned source scores are
informative, then the top few messages they pick each day should do better
than a random pick. That value can come from two places. Filtering drops
sources with no record. Ranking orders what is left. A third question is
whether the author's stated conviction adds anything once the source's skill
is known.

## Method

Each day the top K calls (K = 1, 3, 5) are chosen under five rules.

- A. Random, from every scoreable call.
- B. Random, from calls whose source weight is at least 0.05 (the existing filter).
- C. Highest source weight.
- D. Highest stated conviction.
- E. Source weight times a conviction multiplier.

The filter is the same for B to E. For A and B no random draws are made. The
expected outcome of K random picks is the average of the day's pool, so that
average is used directly.

The outcome of a call is its move in the called direction divided by a normal
move over its horizon. A day is eligible for a given K when at least K calls
pass the filter, and all five rules are scored on the same eligible days. Each
day counts once.

Then filtering value is B minus A, ranking value is C minus B, and the
conviction increment is E minus C.

Intervals are 95%, from a paired block bootstrap. Days are resampled in blocks
of 5 to respect short-run dependence, and the difference between two rules is
taken on the same resampled days. 2,000 resamples, fixed seed.

The conviction model follows how the generator works. A source's hidden signal
is `skill * move + noise`, and conviction is the size of that signal in three
bands. So conviction should matter in proportion to skill, and should be noise
for an unskilled source. That suggests a product and not a sum.

    score = source weight * m(conviction)

`m(c)` is the slope of outcome on source weight among past calls with
conviction c, fitted through the origin and shrunk towards the slope for all
calls with a fixed strength of 50 calls. Only calls resolved before the day are
used. Before 100 past calls exist, E is the same as C. Nothing was tuned on the
evaluation period.

As a direct test, `outcome = b0 + b1*w + b2*w*(conviction - 2)` is fitted with
standard errors clustered by day. A positive b2 means conviction adds
information in proportion to source skill.

## Results on the model-read run

Two reads of the same messages are reported. The first read is shown because
it came first and it failed. The second uses an extraction prompt that spells
out dealer shorthand, written after the first result was seen, plus 7 repaired
test messages. It is a follow-up, not a pre-planned test.

Average outcome of the daily picks, second read.

| Rule | Top 1 (119 days) | Top 3 (71 days) | Top 5 (32 days) |
|---|---|---|---|
| A. Random, all | +0.20 | +0.11 | +0.08 |
| B. Random, filtered | +0.25 | +0.16 | +0.17 |
| C. Source score | +0.34 | +0.22 | +0.22 |
| D. Conviction | +0.38 | +0.18 | +0.17 |
| E. Source x conviction | +0.40 | +0.21 | +0.13 |

| Component, second read | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Filtering, B - A | +0.05 [-0.03, +0.15] | +0.05 [-0.02, +0.11] | +0.10 [+0.02, +0.19] |
| Ranking, C - B | +0.09 [-0.09, +0.28] | +0.06 [-0.02, +0.15] | +0.05 [-0.02, +0.11] |
| Conviction, E - C | +0.06 [-0.06, +0.18] | -0.01 [-0.09, +0.04] | -0.09 [-0.18, -0.02] |
| Source score vs random, C - A | +0.14 [-0.07, +0.38] | +0.11 [+0.01, +0.23] | +0.15 [+0.03, +0.27] |

| Component, first read | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Filtering, B - A | +0.02 [-0.06, +0.10] | +0.06 [-0.02, +0.14] | +0.08 [-0.04, +0.18] |
| Ranking, C - B | +0.00 [-0.16, +0.16] | -0.01 [-0.09, +0.08] | +0.02 [-0.03, +0.07] |
| Conviction, E - C | -0.07 [-0.19, +0.05] | -0.04 [-0.15, +0.02] | -0.10 [-0.19, -0.02] |

On the second read, filtering and ranking are positive at every K and close to
the sizes found in the simulated sets below. Taken one at a time most
intervals still include zero. Taken together, source ranking beats a random
pick at top 3 and top 5.

Conviction is mixed. The regression slope b2 is +0.53 (t = 0.9) before June
and +1.56 (t = 2.8) after, so conviction does carry information in proportion
to source skill. But the ranking rule built on it helps only at top 1 and is
worse than plain source ranking at top 5, in both reads. Its multipliers rest
on few calls (the model stated a conviction on about half of them, and high
conviction is rare), and the fitted multiplier for high conviction is below
the one for medium. The finding is that the information is there and this
simple rule does not yet use it well.

In the backtest the second read puts the three strategies level out of sample
(Sharpe 4.4 each) where the first read had learned weights behind (2.7 against
3.6). Calls grouped by weight now improve steadily, from +0.08 in the lowest
fifth to +0.32 in the highest.

## Results across 40 simulated sets

No language model is used here. Calls come from the answer key with 7% of
directions flipped at random. Mean across sets, with a 95% interval from the
spread between sets.

| Component | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Filtering | +0.10 [+0.08, +0.12] | +0.09 [+0.07, +0.10] | +0.09 [+0.07, +0.11] |
| Ranking | +0.09 [+0.06, +0.12] | +0.05 [+0.03, +0.06] | +0.04 [+0.03, +0.06] |
| Conviction | +0.04 [+0.02, +0.07] | +0.02 [+0.01, +0.03] | +0.00 [-0.01, +0.02] |

With all skills set to zero, every component is within its interval of zero
(for example at top 1, filtering -0.00, ranking +0.01, conviction -0.01), and
b2 is -0.09 [-0.34, +0.15]. So the method does not create a lift from nothing.
With skilled sources b2 is +1.29 [+1.17, +1.41].

So the effects are real in the simulated world. Filtering and ranking are each
worth about 0.05 to 0.10 of a normal move per pick. Conviction adds a smaller
amount on top, and only when one or three calls are taken.

## Why the first read failed

1. Reading errors landed in the worst place. The top weight group was 60% one
   cell, Halvorsen flow. The local model misread 4 of its 66 out-of-sample
   calls ("hitting bids", "lifting offers") and they fell on large-move days.
   That took the cell from about +0.33 to +0.02. Across all flows, "lifting
   offers" was read correctly 43% of the time. After the prompt fix, flow
   direction went from 88.6% to 97.3% right.
2. Errors are not spread evenly. A weighting scheme puts the most risk on the
   sources it trusts, so a systematic misreading of how one trusted source
   writes costs far more than the same error rate spread at random. The
   simulated sets use random flips and do not capture this.
3. Too little data in any case. The daily top-1 outcome has a standard
   deviation of about 1.2. Over 120 days the standard error is about 0.11,
   larger than the true lift of about 0.09. In the simulated sets, ranking
   helped in 88% of them, so about one run in eight shows nothing by luck.

## Statistical limits

- One real run and one seed for the model-read data. The 40-set check uses
  perfect reading apart from random flips, and complete conviction.
- 120 or fewer evaluation days, and 24 at K = 5.
- Many comparisons are shown. An occasional interval excluding zero is what
  chance alone would give, so the pattern across K matters more than any one.
- The second read came after seeing the first result. Its improvement is
  real for reading accuracy, which is checked against the answer key, but the
  backtest and ranking gains are not an untouched out-of-sample test.
- Sources in the simulation have fixed skill. Real skill drifts.
- The simulated signal is a noisy copy of the real future move, cleaner than
  anything a real source has.
- Daily closes only, no costs, and a flow call is judged on the next close.
- The block length (5), the shrinkage strength (50) and the filter threshold
  (0.05) were fixed in advance and not varied, so their sensitivity is unknown.

## What more data would be needed

- More history. To see a lift of 0.09 at top 1 with a standard error of 0.03
  takes about 1,500 trading days, or the same number of days across more desks.
- Real messages with outcomes, to learn whether real skill is as stable by
  source and message type as assumed here.
- A hand-labelled sample of a few hundred real messages, to measure reading
  errors by phrase and by source, since those errors are what broke this run.
- Conviction recorded consistently, for example a size or a stated risk on
  every idea, before it can be tested properly.
- Intraday prices, so flow can be judged over hours and not a full day.
