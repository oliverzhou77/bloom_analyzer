"""Run the whole experiment on many random draws to see how noisy the result is.

One run of the demo is one draw of 2,000 messages. Its backtest can come out
well or badly by luck. This script redraws the messages a few hundred times
with the same hidden skill table, runs the same scoring each time, and reports
the spread.

To keep it fast it does not call a language model. Each message is read by the
rule extractor from its clean text, and a share of directions is then flipped
at random to stand in for a model's reading errors (default 7%, close to what
the local model measured). Nothing in the scoring method differs from the
main pipeline.
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

from bbg_analyzer import generate, market, score
from bbg_analyzer.extract import extract_rules
from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import SETTINGS, triage

OUT = ROOT / "data" / "many_worlds.csv"


def one_world(args: tuple[int, float]) -> dict:
    seed, read_errors = args
    sim = yaml.safe_load(generate.CONFIG.read_text())
    cfg = yaml.safe_load(SETTINGS.read_text())
    sim["seed"] = seed
    messages, _, hidden = generate.generate(sim)

    rng = np.random.default_rng(seed + 10_000)
    keep = {t["msg_id"] for t in triage(messages.to_dict("records")) if t["keep"]}
    rows = []
    for m in messages.itertuples():
        if m.msg_id not in keep:
            continue
        r = extract_rules(m.text).model_dump()
        if r["direction"] and rng.random() < read_errors:
            r["direction"] = "lower" if r["direction"] == "higher" else "higher"
        rows.append({"msg_id": m.msg_id, "timestamp": m.timestamp, "source": m.source, **r})
    records = pd.DataFrame(rows)

    sc, bt = cfg["scoring"], cfg["backtest"]
    priors = score.load_priors(sc["prior_per_rating_point"])
    calls = score.outcomes(records, market.load(), cfg["default_horizon_days"])
    calls, table = score.walk_forward(calls, priors, sc["prior_strength"], sc["min_days"],
                                      sc["fade_t_stat"])
    oos = pd.Timestamp(bt["out_of_sample_from"])
    books = score.backtest(calls, cfg)
    stats = {k: score.strategy_stats(*books[k], calls, k, oos) for k in books}

    t = table[table.days >= sc["min_days"]]
    true = np.array([hidden.at[s, ty] for s, ty in zip(t.source, t.type)])
    prior = t.prior.to_numpy()
    o = calls[(calls.date >= oos) & calls.outcome.notna()]
    kept, ignored = o[o.w_learned != 0], o[o.w_learned == 0]
    rank = kept.w_learned.abs().rank(pct=True, method="first")
    hit = lambda x: float((np.sign(x.w_learned) * x.outcome > 0).mean())
    out = {"seed": seed,
           "corr_learned": np.corrcoef(t.score, true)[0, 1],
           "corr_prior": np.corrcoef(prior, true)[0, 1] if prior.std() > 0 else np.nan,
           "hit_top_fifth": hit(kept[rank > 0.8]), "hit_bottom_fifth": hit(kept[rank <= 0.2]),
           "avg_kept": float((np.sign(kept.w_learned) * kept.outcome).mean()),
           "avg_ignored": float(ignored.outcome.mean()) if len(ignored) else np.nan}
    for k, s in stats.items():
        name = k[2:]
        out |= {f"total_{name}": s["total_usd"], f"sharpe_{name}": s["sharpe"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worlds", type=int, default=300)
    ap.add_argument("--read-errors", type=float, default=0.07,
                    help="share of directions flipped to mimic a model's reading errors")
    args = ap.parse_args()

    jobs = [(1000 + i, args.read_errors) for i in range(args.worlds)]
    with Pool(os.cpu_count()) as pool:
        df = pd.DataFrame(pool.map(one_world, jobs))
    df.to_csv(OUT, index=False)

    def line(label, a, b, fmt="{:,.2f}"):
        d = df[a] - df[b]
        print(f"  {label:<34} learned {fmt.format(df[a].median()):>10}   equal {fmt.format(df[b].median()):>10}"
              f"   learned ahead in {(d > 0).mean():.0%} of worlds")

    print(f"{len(df)} worlds, reading errors {args.read_errors:.0%}, out of sample only. Medians.\n")
    line("Sharpe", "sharpe_learned", "sharpe_equal")
    line("Total profit ($)", "total_learned", "total_equal", "{:,.0f}")
    print(f"\n  Learned scores vs true skill, correlation   median {df.corr_learned.median():.2f}, "
          f"middle 90% of worlds {df.corr_learned.quantile(.05):.2f} to {df.corr_learned.quantile(.95):.2f}")
    print(f"  Desk priors vs true skill, correlation      median {df.corr_prior.median():.2f}")
    print(f"  Learned closer to the truth than the priors in {(df.corr_learned > df.corr_prior).mean():.0%} of worlds")
    print(f"\n  Hit rate, top weight fifth      median {df.hit_top_fifth.median():.1%}")
    print(f"  Hit rate, bottom weight fifth   median {df.hit_bottom_fifth.median():.1%}")
    print(f"  Top fifth ahead of bottom fifth in {(df.hit_top_fifth > df.hit_bottom_fifth).mean():.0%} of worlds")
    print(f"\n  Average outcome of calls kept     {df.avg_kept.median():+.3f}")
    print(f"  Average outcome of calls ignored  {df.avg_ignored.median():+.3f}"
          f"   kept ahead in {(df.avg_kept > df.avg_ignored).mean():.0%} of worlds")
    d = df.sharpe_learned - df.sharpe_equal
    print(f"\n  Sharpe gap, learned minus equal: median {d.median():+.2f}, "
          f"middle 90% of worlds {d.quantile(.05):+.2f} to {d.quantile(.95):+.2f}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
