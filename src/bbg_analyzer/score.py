"""Score every call against what the market did next, and learn source weights.

Outcome of one call
    The move in the called direction, from the close on the message day to the
    close `horizon` trading days later, divided by what a normal move of that
    length looked like at the time (trailing 250-day volatility). +1 means a
    one-standard-deviation move in the source's favour.

Score of a source for one kind of message
    The average outcome of its past calls of that kind, pulled towards the
    desk's prior from the registry:

        score = (days * average + k * prior) / (days + k)

    `days` is the number of distinct days the source made such calls, not the
    number of messages, because three messages on the same day about the same
    move are not three independent pieces of evidence.

Weight of a message
    A positive score is used as the weight. A negative score sets the weight
    to zero, because a slightly negative record is usually bad luck. A source
    is traded against only when its t-statistic is strongly negative.

No look-ahead
    The weight given to a message on day D uses only calls whose horizon ended
    before D. This file never opens the answer key or the hidden skill table.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import yaml

from bbg_analyzer import market
from bbg_analyzer.extract import OUT as RECORDS
from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import SETTINGS

REGISTRY = ROOT / "config" / "source_registry.yaml"
SCORED = ROOT / "data" / "pipeline" / "scored.csv"
SKILL = ROOT / "data" / "pipeline" / "skill_table.csv"
TYPES = ["flow", "idea", "preview", "color"]


def load_priors(per_point: float) -> dict[tuple[str, str], float]:
    reg = yaml.safe_load(REGISTRY.read_text())
    priors = {}
    for code, entry in reg.items():
        ratings = entry.get("ratings") or {}
        for t in TYPES:
            rating = ratings.get(t, ratings.get("overall", 3))
            priors[(code, t)] = round((rating - 3) * per_point, 4)
    return priors


def outcomes(records: pd.DataFrame, levels: pd.DataFrame, default_h: dict) -> pd.DataFrame:
    """Add horizon, resolve date and the risk-adjusted outcome to each call."""
    daily = levels.diff()
    daily[market.OUTRIGHTS] *= 100
    vol = daily.rolling(250).std()
    dates = levels.index
    pos = {d: i for i, d in enumerate(dates)}

    r = records[(records.type != "other") & records.instrument.notna()
                & records.direction.notna()].copy()
    r["date"] = pd.to_datetime(r.timestamp).dt.normalize()
    r = r[r.date.isin(dates)]
    r["sign"] = r.direction.map({"higher": 1, "lower": -1})
    r["horizon"] = [int(h) if pd.notna(h) and h > 0 else default_h[t]
                    for h, t in zip(r.horizon_days, r.type)]
    resolve, move, out, risk = [], [], [], []
    for d, inst, h, s in zip(r.date, r.instrument, r.horizon, r.sign):
        i = pos[d]
        risk.append(vol.at[d, inst] * np.sqrt(h))
        if i + h >= len(dates):
            resolve.append(pd.NaT); move.append(np.nan); out.append(np.nan)
            continue
        m = market.move_bp(levels, inst, d, dates[i + h])
        resolve.append(dates[i + h])
        move.append(s * m)
        out.append(s * m / risk[-1])
    r["resolve_date"], r["move_bp"], r["outcome"], r["risk_bp"] = resolve, move, out, risk
    return r


def walk_forward(calls: pd.DataFrame, priors: dict, k: float, min_days: int = 15,
                 fade_t: float = -2.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each call the weight its source had earned by that morning."""
    calls = calls.sort_values(["date", "msg_id"]).copy()
    pending = calls.dropna(subset=["outcome"]).sort_values("resolve_date")
    pend = list(zip(pending.resolve_date, pending.source, pending.type, pending.date, pending.outcome))
    p = 0
    total = defaultdict(float); n = defaultdict(int)
    by_day = defaultdict(lambda: defaultdict(list))   # cell -> day -> outcomes

    def weight(cell):
        d = len(by_day[cell])
        avg = total[cell] / n[cell] if n[cell] else 0.0
        score = (d * avg + k * priors.get(cell, 0.0)) / (d + k)
        if score >= 0:
            return score
        if d < min_days:
            return 0.0
        daily = np.array([np.mean(v) for v in by_day[cell].values()])
        t = daily.mean() / (daily.std(ddof=1) / np.sqrt(d))
        return score if t <= fade_t else 0.0

    weights = []
    for day, grp in calls.groupby("date", sort=True):
        while p < len(pend) and pend[p][0] < day:
            _, s, t, d, o = pend[p]
            cell = (s, t)
            total[cell] += o; n[cell] += 1; by_day[cell][d].append(o)
            p += 1
        weights.extend(weight((s, t)) for s, t in zip(grp.source, grp.type))
    calls["w_learned"] = weights
    calls["w_prior"] = [max(priors.get((s, t), 0.0), 0.0) for s, t in zip(calls.source, calls.type)]
    calls["w_equal"] = 1.0

    # Final table, using every call that has resolved by the end of the data.
    rows = []
    done = calls.dropna(subset=["outcome"])
    for (s, t), g in done.groupby(["source", "type"]):
        d = g.date.nunique()
        avg = g.outcome.mean()
        by_day = g.groupby("date").outcome.mean()
        se = by_day.std(ddof=1) / np.sqrt(d) if d > 2 else np.nan
        prior = priors.get((s, t), 0.0)
        rows.append(dict(source=s, type=t, calls=len(g), days=d, hit_rate=(g.outcome > 0).mean(),
                         average=avg, t_stat=by_day.mean() / se if se and se > 0 else np.nan,
                         prior=prior, score=(d * avg + k * prior) / (d + k)))
    return calls, pd.DataFrame(rows)


GROUP = ["date", "source", "type", "instrument"]


def portfolio(calls: pd.DataFrame, levels: pd.DataFrame, col: str, target_vol_usd: float,
              lookback: int = 60, warmup: int = 40) -> tuple[pd.Series, pd.Series]:
    """Daily marked-to-market profit of one strategy, and the profit of each call.

    A call is entered at the close of its own day and held for its horizon. Each day it
    earns the day's move in its direction. Its size is weight / (a normal move over the
    horizon), times a multiplier that aims the whole book at `target_vol_usd` a year.
    The multiplier is fixed at entry and uses only the book's own daily results up to
    that day, so every strategy runs at the same risk without looking ahead. Nothing is
    traded in the first `warmup` days, which are needed to measure that risk.

    Messages from one source, of one type, on one instrument, on one day are one view
    and get one position. Its direction is the majority direction, a tie is no position.
    The weight is shared equally by the calls that agree with the majority, so saying
    the same thing three times adds no risk. Overruled calls are not traded.
    """
    daily_bp = levels.diff()
    daily_bp[market.OUTRIGHTS] *= 100
    first = calls.date.min()
    dates = levels.index[levels.index >= first]
    pos = {d: i for i, d in enumerate(dates)}
    c = calls[(calls[col] != 0) & calls.outcome.notna()]
    c = c[c.sign == np.sign(c.groupby(GROUP).sign.transform("sum"))]
    share = c[col] / c.groupby(GROUP).sign.transform("size")

    # Paper book at a multiplier of one: per call, the days it is open and what it earns.
    legs = {}
    paper = np.zeros(len(dates))
    for idx, d, inst, h, sign, w, risk in zip(c.index, c.date, c.instrument, c.horizon,
                                              c.sign, share, c.risk_bp):
        i = pos[d]
        days = np.arange(i + 1, i + h + 1)
        earned = w * sign * daily_bp[inst].reindex(dates[days]).to_numpy() / risk
        legs[idx] = (i, days, earned)
        paper[days] += earned

    # Multiplier known at the close of day i: target over the paper book's recent vol.
    target_daily = target_vol_usd / np.sqrt(252)
    past_vol = pd.Series(paper).rolling(lookback, min_periods=warmup).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.where(past_vol > 0, target_daily / past_vol, np.nan)

    daily = np.zeros(len(dates))
    per_call = pd.Series(np.nan, index=calls.index)
    for idx, (i, days, earned) in legs.items():
        if np.isnan(mult[i]):
            continue
        daily[days] += mult[i] * earned
        per_call[idx] = mult[i] * earned.sum()
    return pd.Series(daily, index=dates), per_call


def newey_west_t(d: pd.Series, lags: int = 10) -> float:
    """t-statistic of the mean daily profit, allowing for correlation up to `lags` days."""
    x = d.to_numpy() - d.mean()
    n = len(x)
    var = x @ x / n
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - lag / (lags + 1)) * (x[lag:] @ x[:-lag]) / n
    return float(d.mean() / np.sqrt(var / n)) if var > 0 else np.nan


def strategy_stats(daily: pd.Series, per_call: pd.Series, calls: pd.DataFrame, col: str,
                   start=None, warmup: int = 40) -> dict:
    """Summary of one strategy from `start` on. Days with no position count as zero.

    With no `start` the window is every day after the warm-up. That is the same set of
    days for every strategy, including the days on which a strategy had nothing on.
    """
    traded = calls[per_call.notna()]
    if start is None or start <= daily.index[warmup]:
        d, c = daily.iloc[warmup:], traded
    else:
        d, c = daily[daily.index >= start], traded[traded.date >= start]
    sd = d.std()
    return dict(calls=len(c), hit_rate=float((np.sign(c[col]) * c.outcome > 0).mean()),
                total_usd=float(d.sum()), vol_usd=float(sd * np.sqrt(252)),
                sharpe=float(d.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                t_stat=float(d.mean() / sd * np.sqrt(len(d))) if sd > 0 else np.nan,
                t_stat_nw=newey_west_t(d) if sd > 0 else np.nan)


STRATEGIES = {"w_equal": "equal weight, all sources", "w_prior": "desk priors only",
              "w_learned": "learned weights"}


def backtest(calls: pd.DataFrame, cfg: dict) -> dict:
    """Run the three strategies. Returns {column: (daily profit, profit per call)}."""
    target = cfg["backtest"]["target_annual_vol_usd"]
    levels = market.load()
    return {col: portfolio(calls, levels, col, target) for col in STRATEGIES}


def run() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = yaml.safe_load(SETTINGS.read_text())
    sc = cfg["scoring"]
    records = pd.read_json(RECORDS, lines=True, convert_dates=False)
    priors = load_priors(sc["prior_per_rating_point"])
    calls = outcomes(records, market.load(), cfg["default_horizon_days"])
    calls, table = walk_forward(calls, priors, sc["prior_strength"], sc["min_days"],
                                sc["fade_t_stat"])
    return calls, table, cfg


def main() -> None:
    calls, table, cfg = run()
    SCORED.parent.mkdir(parents=True, exist_ok=True)
    calls.to_csv(SCORED, index=False)
    table.to_csv(SKILL, index=False)
    bt = cfg["backtest"]
    oos = pd.Timestamp(bt["out_of_sample_from"])
    print(f"{len(calls):,} calls scored, {calls.outcome.notna().sum():,} resolved\n")
    with pd.option_context("display.width", 140):
        print(table.pivot(index="source", columns="type", values="score").round(2).to_string(),
              "\n  ^ learned score (average outcome, shrunk towards the registry prior)\n")
    books = backtest(calls, cfg)
    for label, start in (("Whole period", None), (f"From {oos:%Y-%m-%d} only", oos)):
        print(label)
        for col, name in STRATEGIES.items():
            s = strategy_stats(*books[col], calls, col, start)
            print(f"  {name:<26} calls {s['calls']:>5,}  hit {s['hit_rate']:.1%}  "
                  f"P&L ${s['total_usd']:>10,.0f}  vol ${s['vol_usd']:>9,.0f}  "
                  f"Sharpe {s['sharpe']:>5.2f}  t {s['t_stat']:>5.2f}")
        print()


if __name__ == "__main__":
    main()
