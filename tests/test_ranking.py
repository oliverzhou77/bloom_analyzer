"""Tests for ranking.py on small frames built here. Nothing reads data/."""

import json

import numpy as np
import pandas as pd
import pytest

from bbg_analyzer import ranking

CFG = {"backtest": {"read_threshold": 0.05, "out_of_sample_from": "2026-01-05"}}
D1, D2 = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")


def frame(rows):
    """rows of (msg_id, date, w_learned, conviction, outcome). Resolves two days later."""
    df = pd.DataFrame(rows, columns=["msg_id", "date", "w_learned", "conviction", "outcome"])
    df["resolve_date"] = df.date + pd.Timedelta(days=2)
    return df


def hand_made():
    return frame([
        ("m1", D1, 0.30, 1, -1.0),
        ("m2", D1, 0.20, 3, 2.0),
        ("m3", D1, 0.10, np.nan, 0.5),   # missing conviction counts as 2
        ("m4", D1, 0.06, 3, -0.5),
        ("m5", D1, 0.01, 3, 4.0),        # below the threshold
        ("m6", D1, 0.00, 3, -3.0),       # below the threshold
        ("m7", D2, 0.40, 2, 1.0),        # only one filtered call on this day
        ("m8", D2, 0.00, 3, 5.0),
    ])


def random_calls(n=900, days=150, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-06-02", periods=days)
    date = np.sort(rng.choice(dates, n))
    df = pd.DataFrame({
        "msg_id": [f"m{i:05d}" for i in range(n)],
        "date": date,
        "w_learned": rng.choice([0.0, 0.02, 0.06, 0.1, 0.2, 0.3], n),
        "conviction": rng.choice([1, 2, 3, np.nan], n),
    })
    df["resolve_date"] = df.date + pd.to_timedelta(rng.integers(1, 8, n), unit="D")
    df["outcome"] = df.w_learned * df.conviction.fillna(2) + rng.standard_normal(n)
    return df


def picks(calls, model, k, start=None):
    s = ranking.selected(calls, CFG, model, k, start)
    return list(zip(s.date, s.msg_id))


# ranking correctness

def test_top_one_picks_by_hand():
    t = ranking.daily_table(hand_made(), CFG, 1)
    assert list(t.index) == [D1, D2]
    assert t.loc[D1, "A"] == pytest.approx((-1 + 2 + 0.5 - 0.5 + 4 - 3) / 6)
    assert t.loc[D1, "B"] == pytest.approx((-1 + 2 + 0.5 - 0.5) / 4)
    assert t.loc[D1, "C"] == -1.0       # m1 has the highest weight
    assert t.loc[D1, "D"] == 2.0        # m2 and m4 tie on conviction 3, m2 is first by msg_id
    assert t.loc[D1, "E"] == -1.0       # no history, so E ranks like C
    assert t.loc[D1, "hit_A"] == pytest.approx(3 / 6)
    assert t.loc[D1, "hit_B"] == pytest.approx(2 / 4)
    assert t.loc[D1, "hit_C"] == 0.0 and t.loc[D1, "hit_D"] == 1.0
    assert t.loc[D2, "A"] == pytest.approx(3.0) and t.loc[D2, "C"] == 1.0


def test_top_three_and_eligibility():
    calls = hand_made()
    t = ranking.daily_table(calls, CFG, 3)
    assert list(t.index) == [D1]                             # D2 has one filtered call
    assert t.loc[D1, "C"] == pytest.approx((-1 + 2 + 0.5) / 3)   # m1, m2, m3
    assert t.loc[D1, "D"] == pytest.approx((2 - 0.5 + 0.5) / 3)  # m2, m4, then m3 as a 2
    assert t.loc[D1, "hit_C"] == pytest.approx(2 / 3)
    assert picks(calls, "C", 3) == [(D1, "m1"), (D1, "m2"), (D1, "m3")]
    assert picks(calls, "D", 3) == [(D1, "m2"), (D1, "m4"), (D1, "m3")]
    assert ranking.daily_table(calls, CFG, 5).empty


def test_start_defaults_to_out_of_sample_date():
    calls = hand_made()
    assert list(ranking.daily_table(calls, CFG, 1, start=D2).index) == [D2]
    cfg = {"backtest": {**CFG["backtest"], "out_of_sample_from": "2026-01-06"}}
    assert list(ranking.daily_table(calls, cfg, 1).index) == [D2]


def test_below_threshold_never_selected():
    calls = random_calls()
    low = set(calls.msg_id[calls.w_learned < 0.05])
    start = calls.date.min()
    for model in "CDE":
        for k in (1, 3):
            chosen = {m for _, m in picks(calls, model, k, start)}
            assert chosen and not chosen & low
    # B is the mean of the filtered pool only
    t = ranking.daily_table(calls, CFG, 1, start)
    ok = calls[calls.w_learned >= 0.05]
    assert np.allclose(t.B, ok.groupby("date").outcome.mean().reindex(t.index))
    assert np.allclose(t.A, calls.groupby("date").outcome.mean().reindex(t.index))


def test_unresolved_and_fade_calls_are_left_out():
    calls = hand_made()
    calls.loc[calls.msg_id == "m1", ["outcome", "resolve_date"]] = [np.nan, pd.NaT]
    calls.loc[calls.msg_id == "m4", "w_learned"] = -0.2
    assert picks(calls, "C", 2) == [(D1, "m2"), (D1, "m3")]


def test_multiplier_formula():
    calls = random_calls()
    m = ranking.multipliers(calls, CFG)
    day = m.index[-1]
    past = calls[(calls.w_learned >= 0.05) & (calls.resolve_date < day)]
    assert m.loc[day, "n"] == len(past) >= ranking.MIN_PAST
    pooled = (past.w_learned * past.outcome).sum() / (past.w_learned ** 2).sum()
    assert m.loc[day, "pooled"] == pytest.approx(pooled)
    for lvl in (1, 2, 3):
        p = past[past.conviction == lvl]
        m_c = (p.w_learned * p.outcome).sum() / (p.w_learned ** 2).sum()
        want = (len(p) * m_c + ranking.SHRINK_K * pooled) / (len(p) + ranking.SHRINK_K)
        assert m.loc[day, f"m{lvl}"] == pytest.approx(max(want, 0))
    early = m[m.n < ranking.MIN_PAST]
    assert len(early) and (early[["m1", "m2", "m3", "pooled"]] == 1).all().all()


def test_falls_back_to_source_score_when_pooled_slope_is_negative():
    calls = random_calls()
    calls["outcome"] = -calls.w_learned - 1.0
    m = ranking.multipliers(calls, CFG)
    assert (m[["m1", "m2", "m3", "pooled"]] == 1).all().all()
    start = calls.date.min()
    assert picks(calls, "E", 3, start) == picks(calls, "C", 3, start)


# look-ahead leakage

def test_later_outcomes_do_not_change_earlier_multipliers_or_picks():
    calls = random_calls()
    start = calls.date.min()
    day = np.sort(calls.date.unique())[100]
    changed = calls.copy()
    late = changed.resolve_date >= day
    changed.loc[late, "outcome"] = -5 * changed.loc[late, "outcome"] + 3

    before, after = ranking.multipliers(calls, CFG), ranking.multipliers(changed, CFG)
    assert (before.loc[:day, ["m1", "m2", "m3"]] != 1).any().any()   # the test has teeth
    pd.testing.assert_frame_equal(before.loc[:day], after.loc[:day])
    assert not before.loc[day:].iloc[10:].equals(after.loc[day:].iloc[10:])

    for k in (1, 3):
        was = [p for p in picks(calls, "E", k, start) if p[0] <= day]
        now = [p for p in picks(changed, "E", k, start) if p[0] <= day]
        assert was and was == now


def test_row_order_does_not_matter():
    calls = random_calls()
    shuffled = calls.sample(frac=1, random_state=3).reset_index(drop=True)
    cfg = {"backtest": {**CFG["backtest"], "out_of_sample_from": "2025-10-01"}}
    a = ranking.evaluate(calls, cfg, n_boot=50)
    b = ranking.evaluate(shuffled, cfg, n_boot=50)
    assert json.dumps(a) == json.dumps(b)
    for model in "CDE":
        assert picks(calls, model, 3, "2025-10-01") == picks(shuffled, model, 3, "2025-10-01")


def test_outcomes_are_not_used_to_break_ties():
    calls = random_calls()
    start = calls.date.min()
    day = np.sort(calls.date.unique())[60]
    flipped = calls.copy()
    flipped.loc[flipped.date == day, "outcome"] *= -1
    for model in "CD":
        for k in (1, 3):
            assert picks(calls, model, k, start) == picks(flipped, model, k, start)
    # D ties go by msg_id, not by source weight
    tied = frame([("m2", D1, 0.30, 3, 1.0), ("m1", D1, 0.10, 3, -1.0)])
    assert picks(tied, "D", 1) == [(D1, "m1")]
    assert picks(tied, "C", 1) == [(D1, "m2")]


# bootstrap and output

def test_constant_paired_difference_gives_a_degenerate_interval():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(60)
    x = np.column_stack([a, a + 0.3])
    boot = ranking.boot_means(x, 500, seed=0)
    assert boot.shape == (500, 2)
    assert boot[:, 0].std() > 0                      # each model's own mean does vary
    lo, hi = ranking._ci(boot[:, 1] - boot[:, 0])
    assert lo == pytest.approx(0.3) and hi == pytest.approx(0.3) and lo > 0


def test_blocks_are_runs_of_consecutive_days():
    x = np.arange(20.0).reshape(-1, 1)
    rng = np.random.default_rng(5)
    starts = rng.integers(0, 20, size=(3, 4))
    want = ((starts[:, :, None] + np.arange(5)) % 20).reshape(3, -1).mean(axis=1)
    assert np.allclose(ranking.boot_means(x, 3, seed=5)[:, 0], want)


def test_fixed_seed_repeats_and_output_is_json():
    calls = random_calls()
    cfg = {"backtest": {**CFG["backtest"], "out_of_sample_from": "2025-10-01"}}
    a = ranking.evaluate(calls, cfg, n_boot=200, seed=7)
    b = ranking.evaluate(calls, cfg, n_boot=200, seed=7)
    assert json.dumps(a, allow_nan=False) == json.dumps(b, allow_nan=False)
    assert set(a["by_k"]) == {"1", "3", "5"}
    r = a["by_k"]["3"]
    assert [row["key"] for row in r["rows"]] == list("ABCDE")
    assert r["rows"][2]["lift_source"] == 0 and r["rows"][2]["lift_source_ci"] == [0, 0]
    lo, hi = r["conviction_increment"]["ci"]
    assert lo <= r["conviction_increment"]["value"] <= hi
    assert 0 < r["coverage"] <= 1
    assert set(a["conviction"]["multipliers_last"]) == {"1", "2", "3", "pooled"}


def test_fast_path_skips_the_bootstrap():
    calls = random_calls()
    cfg = {"backtest": {**CFG["backtest"], "out_of_sample_from": "2025-10-01"}}
    fast = ranking.evaluate(calls, cfg, n_boot=0)
    slow = ranking.evaluate(calls, cfg, n_boot=100)
    for k in fast["by_k"]:
        assert fast["by_k"][k]["filtering"]["ci"] is None
        for f, s in zip(fast["by_k"][k]["rows"], slow["by_k"][k]["rows"]):
            assert f["avg_ci"] is None and f["lift_random_ci"] is None
            assert f["avg"] == s["avg"] and f["hit"] == s["hit"]


def test_empty_window_gives_none_not_nan():
    out = ranking.evaluate(hand_made(), CFG, ks=(5,))
    r = out["by_k"]["5"]
    assert r["eligible_days"] == 0 and r["rows"][0]["avg"] is None
    json.dumps(out, allow_nan=False)


def test_regression_recovers_a_planted_interaction():
    rng = np.random.default_rng(2)
    n = 4000
    f = pd.DataFrame({"date": rng.choice(pd.bdate_range("2025-01-01", periods=200), n),
                      "w_learned": rng.uniform(0.05, 0.4, n),
                      "conviction": rng.choice([1.0, 2.0, 3.0], n)})
    f["outcome"] = 0.1 + 1.0 * f.w_learned + 2.0 * f.w_learned * (f.conviction - 2) \
        + 0.5 * rng.standard_normal(n)
    reg = ranking.interaction_regression(f)
    assert reg["n"] == n and reg["days"] == 200
    assert abs(reg["b2"] - 2.0) < 3 * reg["se"] and reg["t"] > 10
    # with one call per cluster the sandwich is the usual robust (HC1) variance
    w = f.w_learned.to_numpy()
    x = np.column_stack([np.ones(n), w, w * (f.conviction.to_numpy() - 2)])
    u = f.outcome.to_numpy() - x @ np.linalg.lstsq(x, f.outcome.to_numpy(), rcond=None)[0]
    inv = np.linalg.inv(x.T @ x)
    hc1 = inv @ (x.T * u ** 2) @ x @ inv * n / (n - 3)
    solo = ranking.interaction_regression(f.assign(date=pd.bdate_range("2000-01-03", periods=n)))
    assert solo["se"] == pytest.approx(np.sqrt(hc1[2, 2]) * np.sqrt((n - 1) / (n - 1)), rel=1e-9)
