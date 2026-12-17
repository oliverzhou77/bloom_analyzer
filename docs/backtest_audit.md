# Backtest audit

Written 17 December 2026. It covers `portfolio`, `strategy_stats` and `backtest`
in `score.py`, and the look-ahead properties of `outcomes` and `walk_forward`.
The checks are in `tests/test_backtest.py`. All numbers are from the one
existing run (messy set, Qwen extraction, 1,595 calls, 271 trading days).

## What was checked and found

**Position sizing, no problem.** The multiplier for a call entered at the close
of day i is the target daily vol over the 60-day standard deviation of the
unscaled book up to and including day i. That book's result on day i contains
only moves up to the close of day i, from positions entered on earlier days, so
it is known when the order goes in. Using day i is legitimate. A test changes
every market level after a cutoff and finds positions and P&L up to the cutoff
unchanged.

**Repeated messages, changed.** 72 groups (160 calls) had the same source, type,
instrument and day more than once, and each call was a full position, so a
talkative source got more risk. Now one such group is one position. Its
direction is the majority direction and a tie is no position. The weight is
shared equally by the calls that agree with the majority, each held for its own
horizon, and overruled calls are not traded and not counted. A repeat that
matches the existing calls adds nothing. A repeat inside a split group is still
one more vote. Different sources saying the same thing remain separate
positions, on purpose, since that is separate evidence (201 of 1,232
day, type and instrument combinations have more than one source). The scoring
side already counted distinct days, not messages, when shrinking to the prior.

**Comparison window, changed.** The whole-period numbers started on each
strategy's own first trade, so desk priors was measured over 230 days and the
other two over 231. Now every strategy is measured on every day after the
40-day warm-up. The effect here is one day. The June window was already common.

**Risk, no problem.** All three aim at $1.0m a year and realise $1.19m to
$1.26m, within 6% of each other. They overshoot because the 60-day vol estimate
lags and the P&L is lumpy. Sharpe and t do not depend on scale. Dollar P&L does,
by those few percent.

**Look-ahead elsewhere, no problem.** A weight on day D uses calls with
`resolve_date < D`. A test spoils every outcome resolving on or after D, on
synthetic and on the real data, and weights up to D do not move. The risk
normaliser is the trailing 250-day vol including the call day, known at that
close. All messages are stamped before 16:30. The `table` from `walk_forward`
uses the full sample. In `report.py` it feeds the scorecard display and the
skill-recovery correlation, never a position. The June date is
only a reporting window. Weights are walk-forward everywhere.

**t-statistics, small effect.** Positions overlap but the book is marked daily,
so daily P&L is barely autocorrelated (lag 1 between -0.07 and -0.02). A
Newey-West t with 10 lags is now reported as `t_stat_nw`. It is within about
0.2 of the plain t, except equal weight over the whole period, where negative
autocorrelation lifts it from 3.55 to 4.20. The plain t is not materially off.

## Before and after

| | calls | P&L $m | vol $m | Sharpe | t | t (NW) |
|---|---|---|---|---|---|---|
| Whole period, equal, before | 1,361 | 4.39 | 1.26 | 3.81 | 3.65 | 4.39 |
| after | 1,314 | 4.15 | 1.22 | 3.71 | 3.55 | 4.20 |
| Whole period, priors, before | 506 | 3.36 | 1.21 | 3.03 | 2.90 | 2.87 |
| after | 480 | 3.64 | 1.19 | 3.33 | 3.19 | 3.14 |
| Whole period, learned, before | 914 | 5.15 | 1.28 | 4.37 | 4.19 | 4.12 |
| after | 875 | 4.87 | 1.26 | 4.20 | 4.02 | 3.92 |
| From 2026-06-01, equal, before | 745 | 2.31 | 1.12 | 4.02 | 2.88 | 2.91 |
| after | 726 | 2.09 | 1.15 | 3.57 | 2.56 | 2.62 |
| From 2026-06-01, priors, before | 279 | 1.51 | 1.23 | 2.40 | 1.72 | 1.62 |
| after | 269 | 1.71 | 1.21 | 2.76 | 1.98 | 1.81 |
| From 2026-06-01, learned, before | 535 | 1.85 | 1.20 | 3.01 | 2.15 | 2.02 |
| after | 520 | 1.62 | 1.17 | 2.71 | 1.94 | 1.86 |

The ordering from June changed. Learned weights were second and are now last,
just behind desk priors. None of the gaps is significant. The daily difference
between learned and equal weight has a t of 0.7 over the whole period and -0.8
from June. Against desk priors it is 1.3 and -0.1. This run does not show that
learned weights trade better than the baselines.

## Remaining limitations

- One simulated history and one seed. `bbg-worlds` is the place to judge the
  method. A single run is one draw.
- 231 traded days, 129 from June. A Sharpe of 3 over half a year has a standard
  error of about 1.4, so the strategies cannot be told apart.
- The five best days make about a third of each strategy's profit.
- Data previews fall on 34 release days and many sources share each outcome, so
  the independent sample is far smaller than the call count.
- 39 source and type cells are scored, 30 with 15 or more days. Some look
  skilled by chance. The prior and the day minimum limit this but do not remove it.
- The cell t-statistic behind the fade rule treats daily averages as
  independent. Ideas run 5 to 20 days and overlap, so it is overstated for them.
- The fade rule was chosen after seeing the first run's out-of-sample result
  (`docs/rerun_plan.md`), and the simulated world was changed at the same time.
- No costs or bid-offer. Entry and exit at the close. Data is daily, so a
  1-day flow call is scored on the next close, not intraday.
- The simulated signal is cleaner than real skill, so the Sharpe levels mean
  nothing. Only differences between strategies do.
- Equal weight is flattered. 9 of 10 sources have a positive average outcome
  in this run.
- The 60-day vol window lags, so realised risk runs about 20% over target.
- A call that has not resolved by the end of the data is left out of the book
  entirely. This run has none, but a rerun with late long-horizon calls would.
