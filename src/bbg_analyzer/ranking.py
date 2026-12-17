"""Does ranking the day's calls beat reading them at random?

Five ways to pick K calls on a day
    A  random among every scoreable call
    B  random among calls that pass the source filter (w_learned >= read_threshold)
    C  highest source weight, within the filter
    D  highest conviction, within the filter (missing conviction counts as 2)
    E  highest source weight times a conviction multiplier, within the filter

    A negative weight means "fade this source". Those calls do not pass the filter
    here, which keeps every model a plain "read the best K" rule.

The conviction multiplier (model E)
    A source's signal is skill * truth + noise, and conviction is the size of that
    signal. So conviction is informative only in proportion to skill, and the model
    is a product, weight * m_c. For each conviction level c, m_c is the slope of a
    regression through the origin of outcome on weight,

        m_c = sum(w * outcome) / sum(w * w)

    over filtered calls of that level whose horizon ended before the day. It is
    shrunk towards the same slope over all filtered calls,

        m_c = (n_c * m_c + SHRINK_K * m_all) / (n_c + SHRINK_K)

    and cannot go below zero. With fewer than MIN_PAST past calls, or a pooled slope
    that is not positive, every multiplier is 1 and E ranks exactly like C.

Ties
    C, D and E break ties by msg_id, lowest first. Outcomes are never used to rank.

Evaluation
    For a given K, a day counts only if at least K calls pass the filter, and every
    model is judged on those same days. A and B are not simulated. The expected mean
    outcome of K random picks is the mean of the pool, so that is what they score.
    Confidence intervals resample days in blocks, and every difference between two
    models is taken on the same resampled days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MODELS = {"A": "Random, all scoreable", "B": "Random, passed source filter",
          "C": "Source score", "D": "Conviction only", "E": "Source x conviction"}
LEVELS = (1, 2, 3)
SHRINK_K = 50      # fixed in advance, not tuned
MIN_PAST = 100     # past filtered calls needed before the multipliers are used
BLOCK = 5          # days per bootstrap block


def passed(calls: pd.DataFrame, cfg: dict) -> np.ndarray:
    """True for calls whose source weight clears the read threshold."""
    return (calls.w_learned >= cfg["backtest"]["read_threshold"]).to_numpy()


def multipliers(calls: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Conviction multipliers known on the morning of each day.

    One row per message day, columns m1, m2, m3, pooled and n (past calls used).
    A row uses only filtered calls with resolve_date before that day.
    """
    days = pd.DatetimeIndex(np.sort(calls.date.unique()))
    past = calls[passed(calls, cfg) & calls.outcome.notna()].sort_values(["resolve_date", "msg_id"])
    # upto[i] = how many past calls had resolved strictly before days[i]
    upto = pd.DatetimeIndex(past.resolve_date).searchsorted(days, side="left")
    w, o, c = past.w_learned.to_numpy(), past.outcome.to_numpy(), past.conviction.to_numpy()

    def running(x):
        return np.concatenate([[0.0], np.cumsum(x)])[upto]

    def slope(mask):
        wo, ww, n = running(w * o * mask), running(w * w * mask), running(1.0 * mask)
        return np.divide(wo, ww, out=np.zeros(len(days)), where=ww > 0), n

    pooled, n = slope(np.ones(len(w)))
    m = pd.DataFrame(index=days)
    for lvl in LEVELS:
        m_c, n_c = slope(c == lvl)
        m[f"m{lvl}"] = (n_c * m_c + SHRINK_K * pooled) / (n_c + SHRINK_K)
    m["pooled"] = pooled
    m = m.clip(lower=0)
    m[(pooled <= 0) | (n < MIN_PAST)] = 1.0
    m["n"] = n.astype(int)
    return m


def scores(calls: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filtered, resolved calls with one ranking score per model in columns C, D, E."""
    calls = _ordered(calls)
    m = multipliers(calls, cfg)
    f = calls[passed(calls, cfg) & calls.outcome.notna()].copy()
    level = f.conviction.fillna(0).astype(int).to_numpy()      # 0 = missing, uses pooled
    table = m[["pooled", "m1", "m2", "m3"]].to_numpy()
    f["mult"] = table[m.index.get_indexer(pd.DatetimeIndex(f.date)), level]
    f["C"] = f.w_learned
    f["D"] = f.conviction.fillna(2)
    f["E"] = f.w_learned * f.mult
    return f


def _ordered(calls: pd.DataFrame) -> pd.DataFrame:
    """A fixed row order, so results do not depend on how the input was sorted."""
    return calls.sort_values(["date", "msg_id"])


def _start(cfg: dict, start) -> pd.Timestamp:
    return pd.Timestamp(cfg["backtest"]["out_of_sample_from"] if start is None else start)


def _top(scored: pd.DataFrame, model: str, k: int, start: pd.Timestamp) -> pd.DataFrame:
    """The k best calls of each eligible day. Ties go to the lowest msg_id."""
    f = scored[scored.date >= start]
    f = f[f.groupby("date").msg_id.transform("size") >= k]
    f = f.sort_values(["date", model, "msg_id"], ascending=[True, False, True])
    return f.groupby("date").head(k)


def selected(calls: pd.DataFrame, cfg: dict, model: str, k: int, start=None) -> pd.DataFrame:
    """The msg_ids model C, D or E picks on each eligible day, best first."""
    top = _top(scores(calls, cfg), model, k, _start(cfg, start))
    return top[["date", "msg_id"]].reset_index(drop=True)


def _daily(calls: pd.DataFrame, scored: pd.DataFrame, k: int, start: pd.Timestamp) -> pd.DataFrame:
    pools = {"A": calls[calls.outcome.notna() & (calls.date >= start)],
             "B": scored[scored.date >= start]}
    for model in "CDE":
        pools[model] = _top(scored, model, k, start)
    size = pools["B"].groupby("date").size()
    days = size.index[size >= k]
    out = pd.DataFrame(index=days)
    for model, pool in pools.items():
        by_day = pool.assign(hit=pool.outcome > 0).groupby("date")
        out[model] = by_day.outcome.mean().reindex(days)
        out[f"hit_{model}"] = by_day.hit.mean().reindex(days)
    return out[list(MODELS) + [f"hit_{m}" for m in MODELS]]


def daily_table(calls: pd.DataFrame, cfg: dict, k: int, start=None) -> pd.DataFrame:
    """Mean outcome (A..E) and hit share (hit_A..hit_E) of each model's top k, per eligible day."""
    calls = _ordered(calls)
    return _daily(calls, scores(calls, cfg), k, _start(cfg, start))


def boot_means(x: np.ndarray, n_boot: int, seed: int, block: int = BLOCK) -> np.ndarray:
    """Column means of x over resampled days, one row per resample.

    Circular moving-block bootstrap. Days are drawn in runs of `block` consecutive
    days (wrapping round the end) so that day-to-day dependence is kept. All columns
    share the same resampled days, which is what makes differences paired.
    """
    n = len(x)
    block = min(block, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return x[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)


def _ci(draws) -> list | None:
    if draws is None:
        return None
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def conviction_table(f: pd.DataFrame, cuts) -> list[dict]:
    """Mean outcome by conviction level within low, mid and high source weight."""
    f = f.dropna(subset=["conviction"])
    bucket = np.array(["low", "mid", "high"])[np.searchsorted(cuts, f.w_learned, side="right")]
    rows = []
    for name in ("low", "mid", "high"):
        for lvl in LEVELS:
            o = f.outcome[(bucket == name) & (f.conviction == lvl).to_numpy()]
            rows.append(dict(tercile=name, conviction=lvl, n=len(o),
                             mean=o.mean() if len(o) else np.nan))
    return rows


def interaction_regression(f: pd.DataFrame) -> dict:
    """outcome = b0 + b1*w + b2*w*(conviction - 2), on calls that state a conviction.

    b2 > 0 means conviction adds information in proportion to the source's weight.
    Standard errors are clustered by message day.
    """
    f = f.dropna(subset=["conviction"])
    day = pd.factorize(f.date)[0]
    n, g = len(f), len(set(day))
    if n <= 3 or g < 2:
        return dict(b2=np.nan, se=np.nan, t=np.nan, n=n, days=g)
    w = f.w_learned.to_numpy()
    x = np.column_stack([np.ones(n), w, w * (f.conviction.to_numpy() - 2)])
    y = f.outcome.to_numpy()
    xtx_inv = np.linalg.pinv(x.T @ x)
    b = xtx_inv @ x.T @ y
    u = y - x @ b
    # Cluster sandwich. Calls on the same day share the same market move, so x*u is
    # summed within each day before it is squared. The last factor is the usual
    # small-sample correction.
    s = np.zeros((g, 3))
    np.add.at(s, day, x * u[:, None])
    v = xtx_inv @ (s.T @ s) @ xtx_inv * g / (g - 1) * (n - 1) / (n - 3)
    se = float(np.sqrt(v[2, 2]))
    return dict(b2=b[2], se=se, t=b[2] / se if se > 0 else np.nan, n=n, days=g)


def _plain(x):
    """Turn numpy values into plain Python ones, and NaN into None, for JSON."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    return x


def evaluate(calls: pd.DataFrame, cfg: dict, ks=(1, 3, 5), n_boot: int = 2000,
             seed: int = 0) -> dict:
    """Compare the five models from the out-of-sample date on. n_boot=0 skips the intervals."""
    oos = _start(cfg, None)
    calls = _ordered(calls)
    scored = scores(calls, cfg)
    all_days = calls[calls.outcome.notna() & (calls.date >= oos)].date.nunique()
    keys = list(MODELS)
    by_k = {}
    for k in ks:
        t = _daily(calls, scored, k, oos)
        n = len(t)
        x = t[keys].to_numpy()
        avg = dict(zip(keys, x.mean(axis=0))) if n else dict.fromkeys(keys, np.nan)
        hit = t[[f"hit_{m}" for m in keys]].mean().to_numpy()
        boot = boot_means(x, n_boot, seed) if n and n_boot else None
        col = {m: None if boot is None else boot[:, i] for i, m in enumerate(keys)}

        def diff(a, b):
            ci = None if boot is None else _ci(col[a] - col[b])
            return dict(value=avg[a] - avg[b], ci=ci)

        rows = []
        for i, m in enumerate(keys):
            vs_a, vs_c = diff(m, "A"), diff(m, "C")
            rows.append(dict(key=m, name=MODELS[m], avg=avg[m], avg_ci=_ci(col[m]), hit=hit[i],
                             lift_random=vs_a["value"], lift_random_ci=vs_a["ci"],
                             lift_source=vs_c["value"], lift_source_ci=vs_c["ci"]))
        by_k[k] = dict(eligible_days=n, coverage=n / all_days if all_days else np.nan, rows=rows,
                       filtering=diff("B", "A"), ranking=diff("C", "B"),
                       conviction_increment=diff("E", "C"))

    pre, post = scored[scored.date < oos], scored[scored.date >= oos]
    # Tercile edges come from the estimation period and are reused after it.
    stated = pre.dropna(subset=["conviction"])
    cuts = stated.w_learned.quantile([1 / 3, 2 / 3]).to_numpy() if len(stated) else None
    m = multipliers(calls, cfg)
    last = m.iloc[-1] if len(m) else pd.Series(1.0, index=["m1", "m2", "m3", "pooled"])
    conviction = dict(
        table_pre=conviction_table(pre, cuts) if cuts is not None else [],
        table_oos=conviction_table(post, cuts) if cuts is not None else [],
        regression_pre=interaction_regression(pre),
        regression_oos=interaction_regression(post),
        multipliers_last={1: last.m1, 2: last.m2, 3: last.m3, "pooled": last.pooled})
    return _plain(dict(models=[dict(key=m, name=name) for m, name in MODELS.items()],
                       by_k=by_k, conviction=conviction))


def _fmt(d: dict, width: int = 6) -> str:
    """A value with its interval, such as +0.12 [-0.03, +0.27]."""
    if d["value"] is None:
        return "n/a"
    ci = d["ci"]
    tail = f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
    return f"{d['value']:>+{width}.3f}{tail}"


def main() -> None:
    from bbg_analyzer import score

    calls, _, cfg = score.run()
    res = evaluate(calls, cfg)
    bt = cfg["backtest"]
    print(f"Top-K ranking from {bt['out_of_sample_from']}, filter w_learned >= "
          f"{bt['read_threshold']}. Outcome is the move in the called direction over a "
          f"normal move.\n95% intervals from a paired block bootstrap over days.\n")
    for k, r in res["by_k"].items():
        print(f"K = {k}   {r['eligible_days']} eligible days, coverage {r['coverage']:.0%}")
        print(f"  {'model':<31}{'avg':>7}  {'95% CI':<18}{'hit':>6}   "
              f"{'vs random (A)':<26}vs source (C)")
        for row in r["rows"]:
            own = dict(value=row["avg"], ci=row["avg_ci"])
            own_ci = f"[{own['ci'][0]:+.3f}, {own['ci'][1]:+.3f}]" if own["ci"] else ""
            print(f"  {row['key']} {row['name']:<29}{row['avg']:>+7.3f}  {own_ci:<18}"
                  f"{row['hit']:>6.1%}   "
                  f"{_fmt(dict(value=row['lift_random'], ci=row['lift_random_ci'])):<26}"
                  f"{_fmt(dict(value=row['lift_source'], ci=row['lift_source_ci']))}")
        print(f"  filtering value (B - A)       {_fmt(r['filtering'])}")
        print(f"  ranking value (C - B)         {_fmt(r['ranking'])}")
        print(f"  conviction increment (E - C)  {_fmt(r['conviction_increment'])}\n")

    c = res["conviction"]
    print("Mean outcome by conviction within source-weight tercile (n in brackets)")
    for label, table in (("before", c["table_pre"]), ("from", c["table_oos"])):
        print(f"  {label} {bt['out_of_sample_from']}" + "".join(f"{f'conviction {v}':>20}" for v in LEVELS))
        for name in ("low", "mid", "high"):
            cells = [r for r in table if r["tercile"] == name]
            text = "".join(f"{'n/a' if r['mean'] is None else format(r['mean'], '+.3f'):>14} ({r['n']:>3})"
                           for r in cells)
            print(f"    {name + ' weight':<14}{text}")
    print("\nIncremental test, outcome = b0 + b1*w + b2*w*(conviction - 2), clustered by day")
    for label, reg in (("before", c["regression_pre"]), ("from", c["regression_oos"])):
        if reg["b2"] is None:
            print(f"  {label:<6} {bt['out_of_sample_from']}  not enough data")
            continue
        print(f"  {label:<6} {bt['out_of_sample_from']}  b2 {reg['b2']:+.3f}  se {reg['se']:.3f}  "
              f"t {reg['t']:+.2f}  n {reg['n']}  days {reg['days']}")
    m = c["multipliers_last"]
    print(f"\nMultipliers on the last day  conviction 1: {m['1']:.2f}  2: {m['2']:.2f}  "
          f"3: {m['3']:.2f}  pooled (missing): {m['pooled']:.2f}")


if __name__ == "__main__":
    main()
