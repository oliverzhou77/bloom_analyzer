# bbg_analyzer

Too many sell-side messages arrive each day to read, and they are not equally
good. A bank can have excellent flow color and poor trade ideas. This project
scores each source separately for each kind of message, using what the market
did afterwards, and uses those scores to rank what is worth reading.

Open `report/index.html` in a browser to see the result. It has three tabs:
Today (the ranked digest), Sources (the scorecard) and Evidence (the checks).

## Run

    uv run bbg-market      # real UST par yields from the Fed curve file
    uv run bbg-generate    # 2,000 fake messages on real dates
    uv run bbg-rewrite     # optional: local model rewrites them in messy desk language
    uv run bbg-triage      # drop chatter before the LLM sees it
    uv run bbg-extract     # local model turns each message into a record
    uv run bbg-check       # grade triage and extraction against the answer key
    uv run bbg-score       # score every call, learn source weights, run the backtest
    uv run bbg-report      # write report/index.html

`bbg-extract` talks to a local Ollama model, set in `config/settings.yaml`.
Add `--limit 30` for a quick test, or `--backend rules` to run with no model.

## What is real and what is fake

The market is real. `data/raw/feds200628.csv` is the Federal Reserve's
Gurkaynak-Sack-Wright Treasury curve, and we use its 2y, 5y, 10y and 30y par
yields, daily.

The messages are fake. Ten made-up banks send flow color, trade ideas, data
previews, market color and chatter. Each bank has a hidden skill for each kind
of message, set in `config/simulation.yaml`. A skilled bank sees a noisy
version of the real move that followed, so its calls are right more often.
Nothing downstream is allowed to read that file. At the end we check whether
the learned scores match it.

`config/source_registry.yaml` is the desk's hand-written view of each source.
Some of it is wrong on purpose, so we can see the data correct it.

## How a source is scored

Each call is judged on the move in its direction over its horizon, divided by
a normal move of that length at the time. A source's score for one kind of
message is the average of those outcomes, pulled towards the desk's prior:

    score = (days * average + k * prior) / (days + k)

A positive score is used as the weight on that source's next messages. A
negative score sets the weight to zero, and the source is traded against only
when its t-statistic is -2 or lower. `docs/rerun_plan.md` explains why.

`days` counts distinct days, not messages. The weight on any message uses only
calls that had finished before that day. `score.py` never opens the answer key
or `simulation.yaml`.

## How the backtest works

Three strategies trade the same calls with different weights: every source
equally, the desk's priors only, and the learned weights. Each is a daily
marked-to-market book. A call is entered at the close of its day and held for
its horizon. Every book is sized to the same yearly volatility, set in
`settings.yaml`, using its own results over the previous 60 trading days, so
size never depends on anything later than the day of the call. The first 40
days are not traded. Days with no position count as zero in the Sharpe ratio.

`uv run bbg-worlds` repeats the whole test on several hundred freshly simulated
sets of messages, to show how much of one result is luck.

## Ranking test

`uv run bbg-ranking` asks whether the top 1, 3 or 5 calls a day chosen by
source score beat a random pick, and whether stated conviction adds anything.
`uv run bbg-ranking-worlds` repeats that on 40 simulated message sets, with a
control in which no source has any skill. `docs/research_memo.md` has the
method and the results, and `docs/backtest_audit.md` lists what was checked
in the backtest. `uv run pytest` runs the tests for ranking and look-ahead.

## Known limits

- The simulated banks are better on average than real ones, so every strategy
  shows an unrealistic Sharpe ratio. Compare strategies, do not read the level.
- No trading costs.

- Yields are daily closes, so flow color is judged on the next day's move, not
  intraday.
- CPI dates are approximated as the second Wednesday of the month.
- Previews cluster on about 35 event days, so sources share outcomes and the
  number of independent observations is smaller than the message count.
