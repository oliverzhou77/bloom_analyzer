"""Checks on the backtest: no look-ahead, the accounting adds up, repeats add no risk."""

import numpy as np
import pandas as pd
import pytest

from bbg_analyzer import market, score

HORIZONS = {"flow": 1, "color": 2, "preview": 1, "idea": 10}
TARGET = 1_000_000


def make_levels(days=520, seed=0):
    """Random-walk yields in percent, with the spreads built the way market.py does."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=days, name="date")
    y = pd.DataFrame(4 + rng.normal(0, 0.05, (days, 4)).cumsum(axis=0),
                     index=dates, columns=market.OUTRIGHTS)
    y["2s10s"] = (y["10y"] - y["2y"]) * 100
    y["5s30s"] = (y["30y"] - y["5y"]) * 100
    y["2s5s10s"] = (2 * y["5y"] - y["2y"] - y["10y"]) * 100
    return y


def make_records(levels, per_day=4, seed=1):
    """Random calls on every day after the first 260, which the 250-day vol needs."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in levels.index[260:-1]:
        for _ in range(per_day):
            t = rng.choice(score.TYPES)
            rows.append(dict(msg_id=f"m{len(rows):05d}", timestamp=f"{d:%Y-%m-%d} 09:00",
                             source=rng.choice(["AAA", "BBB", "CCC"]), type=t,
                             instrument=rng.choice(market.INSTRUMENTS),
                             direction=rng.choice(["higher", "lower"]),
                             horizon_days=5.0 if t == "idea" else np.nan))
    return pd.DataFrame(rows)


def make_calls(levels, records, priors=None):
    calls = score.outcomes(records, levels, HORIZONS)
    calls, _ = score.walk_forward(calls, priors or {("AAA", "flow"): 0.1}, k=20)
    return calls


@pytest.fixture(scope="module")
def world():
    levels = make_levels()
    return levels, make_calls(levels, make_records(levels))


def one_call(date, sign=1, w=1.0, inst="10y", h=1, source="AAA", type_="flow", risk=5.0):
    """A hand-made call row with only the columns the backtest reads."""
    return dict(date=date, source=source, type=type_, instrument=inst, sign=sign, horizon=h,
                risk_bp=risk, outcome=0.1, w_equal=w)


# ---- no look-ahead in sizing

def test_later_calls_do_not_change_earlier_positions(world):
    levels, calls = world
    cutoff = levels.index[420]
    for col in score.STRATEGIES:
        daily, per_call = score.portfolio(calls, levels, col, TARGET)
        daily_cut, per_call_cut = score.portfolio(calls[calls.date <= cutoff], levels, col, TARGET)
        done = calls.index[calls.resolve_date <= cutoff]
        assert per_call[done].notna().sum() > 20
        pd.testing.assert_series_equal(per_call[done], per_call_cut[done])
        pd.testing.assert_series_equal(daily[:cutoff], daily_cut[:cutoff])


def test_later_market_does_not_change_earlier_positions(world):
    levels, calls = world
    cutoff = levels.index[420]
    changed = levels.copy()
    changed.loc[changed.index > cutoff] += 0.5
    changed.iloc[-30:] *= 1.1
    # Outcomes, risk and weights are recomputed, so this covers the whole chain.
    calls2 = make_calls(changed, make_records(levels))
    done = calls.index[calls.resolve_date <= cutoff]
    early = calls.index[calls.date <= cutoff]
    pd.testing.assert_series_equal(calls.outcome[done], calls2.outcome[done])
    pd.testing.assert_series_equal(calls.risk_bp[early], calls2.risk_bp[early])
    pd.testing.assert_series_equal(calls.w_learned[early], calls2.w_learned[early])
    for col in score.STRATEGIES:
        daily, per_call = score.portfolio(calls, levels, col, TARGET)
        daily2, per_call2 = score.portfolio(calls2, changed, col, TARGET)
        pd.testing.assert_series_equal(daily[:cutoff], daily2[:cutoff])
        pd.testing.assert_series_equal(per_call[done], per_call2[done])
        assert not np.allclose(daily[cutoff:].iloc[1:], daily2[cutoff:].iloc[1:])


# ---- no look-ahead in weights

def test_weights_ignore_outcomes_not_yet_resolved(world):
    levels, calls = world
    day = levels.index[420]
    changed = calls.drop(columns=["w_learned", "w_prior", "w_equal"])
    late = changed.resolve_date >= day
    changed.loc[late, "outcome"] = 3.0
    changed, _ = score.walk_forward(changed, {("AAA", "flow"): 0.1}, k=20)
    early = calls.index[calls.date <= day]
    after = calls.index[calls.date > day]
    pd.testing.assert_series_equal(calls.w_learned[early], changed.w_learned[early])
    assert not np.allclose(calls.w_learned[after], changed.w_learned[after])


def test_real_data_has_no_look_ahead():
    if not score.RECORDS.exists():
        pytest.skip("no extracted records")
    calls, _, cfg = score.run()
    levels = market.load()
    day = pd.Timestamp(cfg["backtest"]["out_of_sample_from"])
    sc = cfg["scoring"]
    priors = score.load_priors(sc["prior_per_rating_point"])

    # Weights: spoil every outcome that was not known on the morning of `day`.
    spoiled = calls.drop(columns=["w_learned", "w_prior", "w_equal"])
    spoiled.loc[spoiled.resolve_date >= day, "outcome"] *= -5
    spoiled, _ = score.walk_forward(spoiled, priors, sc["prior_strength"], sc["min_days"],
                                    sc["fade_t_stat"])
    early = calls.index[calls.date <= day]
    pd.testing.assert_series_equal(calls.w_learned[early], spoiled.w_learned[early])
    assert not np.allclose(calls.w_learned.drop(early), spoiled.w_learned.drop(early))

    # Sizing: later calls change nothing that had finished by `day`.
    done = calls.index[calls.resolve_date <= day]
    for col in score.STRATEGIES:
        daily, per_call = score.portfolio(calls, levels, col, TARGET)
        daily_cut, per_call_cut = score.portfolio(calls[calls.date <= day], levels, col, TARGET)
        pd.testing.assert_series_equal(per_call[done], per_call_cut[done])
        pd.testing.assert_series_equal(daily[:day], daily_cut[:day])


# ---- accounting

def test_per_call_profit_adds_up_to_daily_profit(world):
    levels, calls = world
    for col in score.STRATEGIES:
        daily, per_call = score.portfolio(calls, levels, col, TARGET)
        assert daily.abs().sum() > 0
        assert per_call.sum() == pytest.approx(daily.sum())


def test_nothing_is_traded_in_the_warm_up(world):
    levels, calls = world
    daily, per_call = score.portfolio(calls, levels, "w_equal", TARGET)
    dates = levels.index[levels.index >= calls.date.min()]
    # Day 39 is the first close with 40 days of results, so day 40 is the first profit.
    assert (daily.iloc[:40] == 0).all() and daily.iloc[40] != 0
    assert per_call[calls.date < dates[39]].isna().all()
    assert per_call[calls.date == dates[39]].notna().any()


def test_one_call_earns_weight_times_move_over_risk_times_multiplier():
    levels = make_levels()
    dates = levels.index[260:]
    bp = levels["10y"].diff() * 100
    # Background: one 1-day call on the 10y every day for 80 days, risk 5bp, weight 1.
    signs = np.where(np.arange(80) % 3 == 0, -1, 1)
    rows = [one_call(dates[i], sign=s) for i, s in enumerate(signs)]
    # The call under test: 3 days on 2s10s, weight 0.4, risk 8bp, entered on day 80.
    rows.append(one_call(dates[80], sign=-1, w=0.4, inst="2s10s", h=3, risk=8.0))
    calls = pd.DataFrame(rows)
    daily, per_call = score.portfolio(calls, levels, "w_equal", TARGET)

    # Paper book by hand. Day i+1 earns the sign of the call made on day i.
    paper = np.zeros(81)
    paper[1:] = signs * bp[dates[1:81]].to_numpy() / 5.0
    mult = TARGET / np.sqrt(252) / paper[21:81].std(ddof=1)
    moves = levels["2s10s"].diff()[dates[81:84]].to_numpy()
    expected = mult * 0.4 * -1 * moves / 8.0
    np.testing.assert_allclose(daily[dates[82:84]].to_numpy(), expected[1:])
    assert per_call.iloc[-1] == pytest.approx(expected.sum())
    total_move = levels["2s10s"][dates[83]] - levels["2s10s"][dates[80]]
    assert per_call.iloc[-1] == pytest.approx(mult * 0.4 * -1 * total_move / 8.0)
    assert (daily[dates[84:]] == 0).all()


# ---- same-day repeats

def test_repeating_a_message_does_not_change_the_book(world):
    levels, calls = world
    # Repeat messages that are the only one in their group. A repeat inside a split
    # group would be an extra vote, which is a different case, tested below.
    alone = calls.groupby(score.GROUP).sign.transform("size") == 1
    picked = calls[alone & (calls.date > levels.index[320])].iloc[::7]
    assert len(picked) > 50
    repeated = pd.concat([calls, picked, picked], ignore_index=True)
    for col in score.STRATEGIES:
        daily, per_call = score.portfolio(calls, levels, col, TARGET)
        daily_rep, per_call_rep = score.portfolio(repeated, levels, col, TARGET)
        np.testing.assert_allclose(daily_rep, daily, atol=1e-6)
        assert per_call_rep.sum() == pytest.approx(daily_rep.sum())


def test_opposite_views_cancel_and_the_majority_wins():
    levels = make_levels()
    dates = levels.index[260:]
    base = [one_call(dates[i]) for i in range(60)]
    solo = pd.DataFrame(base + [one_call(dates[60], sign=-1)])
    two_to_one = pd.DataFrame(base + [one_call(dates[60], sign=-1), one_call(dates[60], sign=1),
                                      one_call(dates[60], sign=-1)])
    tie = pd.DataFrame(base + [one_call(dates[60], sign=-1), one_call(dates[60], sign=1)])
    other_source = pd.DataFrame(base + [one_call(dates[60], sign=-1),
                                        one_call(dates[60], sign=-1, source="BBB")])
    d_solo, p_solo = score.portfolio(solo, levels, "w_equal", TARGET)
    d_two, p_two = score.portfolio(two_to_one, levels, "w_equal", TARGET)
    d_tie, p_tie = score.portfolio(tie, levels, "w_equal", TARGET)
    d_other, _ = score.portfolio(other_source, levels, "w_equal", TARGET)

    assert d_solo[dates[61]] != 0
    assert d_two[dates[61]] == pytest.approx(d_solo[dates[61]])
    # The two agreeing calls share the profit, the overruled one is not traded.
    assert p_two.iloc[60] == pytest.approx(p_solo.iloc[60] / 2)
    assert np.isnan(p_two.iloc[61]) and p_two.iloc[62] == pytest.approx(p_two.iloc[60])
    assert d_tie[dates[61]] == 0 and p_tie.iloc[60:].isna().all()
    # A second source saying the same thing is separate evidence and does add risk.
    assert d_other[dates[61]] == pytest.approx(2 * d_solo[dates[61]])


# ---- statistics

def test_sharpe_counts_days_with_no_position():
    dates = pd.bdate_range("2025-01-01", periods=140)
    rng = np.random.default_rng(3)
    values = np.zeros(140)
    values[60:140:2] = rng.normal(100, 1000, 40)
    daily = pd.Series(values, index=dates)
    calls = pd.DataFrame({"date": dates[59:139:2], "outcome": 0.1, "w_equal": 1.0})
    per_call = pd.Series(1.0, index=calls.index)
    s = score.strategy_stats(daily, per_call, calls, "w_equal")

    window = values[40:]
    assert s["sharpe"] == pytest.approx(window.mean() / window.std(ddof=1) * np.sqrt(252))
    assert s["t_stat"] == pytest.approx(window.mean() / window.std(ddof=1) * np.sqrt(100))
    assert s["vol_usd"] == pytest.approx(window.std(ddof=1) * np.sqrt(252))
    active = window[window != 0]
    assert s["sharpe"] != pytest.approx(active.mean() / active.std(ddof=1) * np.sqrt(252))
    assert s["calls"] == 40 and s["total_usd"] == pytest.approx(values.sum())


def test_strategies_share_one_evaluation_window(world):
    levels, calls = world
    sparse = calls.copy()
    # A strategy that takes nothing until well after the warm-up.
    sparse.loc[sparse.date < levels.index[330], "w_prior"] = 0.0
    a = score.portfolio(sparse, levels, "w_equal", TARGET)
    b = score.portfolio(sparse, levels, "w_prior", TARGET)
    sa = score.strategy_stats(*a, sparse, "w_equal")
    sb = score.strategy_stats(*b, sparse, "w_prior")
    n = len(a[0]) - 40
    # vol * t / sharpe = sqrt(n) * daily std * sqrt(252) / sqrt(252), so n can be read back.
    for s, (daily, _) in ((sa, a), (sb, b)):
        assert s["t_stat"] / s["sharpe"] == pytest.approx(np.sqrt(n / 252))
        assert s["total_usd"] == pytest.approx(daily.sum())


def test_newey_west_t_stat():
    rng = np.random.default_rng(5)
    noise = rng.normal(0.1, 1, 2000)
    d = pd.Series(noise)
    naive = d.mean() / d.std() * np.sqrt(len(d))
    # With no lags it is the plain t-statistic, up to the n against n-1 divisor.
    assert score.newey_west_t(d, lags=0) == pytest.approx(naive, rel=1e-3)
    # A 5-day moving sum is positively autocorrelated, so the honest t is smaller.
    smooth = d.rolling(5).sum().dropna()
    naive_smooth = smooth.mean() / smooth.std() * np.sqrt(len(smooth))
    assert score.newey_west_t(smooth) < 0.6 * naive_smooth
    assert score.newey_west_t(smooth) == pytest.approx(naive, rel=0.25)
