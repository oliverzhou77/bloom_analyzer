"""Repeat the Top-K ranking test on many simulated message sets.

One dataset has about 120 out-of-sample days, too few to see a lift of a few
hundredths. This script redraws the messages for many seeds and averages.

It is kept apart from the language-model benchmark. No message is read. Each
call is taken straight from the generator's answer key, and a share of the
directions is flipped at random to stand in for reading errors. Scoring and
ranking are the same code as the main pipeline.

Two scenarios are run. In "skilled" the sources have the skill written in
config/simulation.yaml. In "zero" every skill is set to zero, so any lift that
shows up there is produced by the method and not by the data.
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

from bbg_analyzer import generate, market, ranking, score
from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import SETTINGS

OUT_CSV = ROOT / "data" / "ranking_worlds.csv"
OUT_JSON = ROOT / "data" / "ranking_worlds.json"
KS = (1, 3, 5)
PARTS = {"filtering": "Filtering (B - A)", "ranking": "Ranking (C - B)",
         "conviction_increment": "Conviction (E - C)"}


def one_world(args: tuple[str, int, float]) -> dict:
    scenario, seed, read_errors = args
    sim = yaml.safe_load(generate.CONFIG.read_text())
    cfg = yaml.safe_load(SETTINGS.read_text())
    sim["seed"] = seed
    if scenario == "zero":
        for src in sim["sources"]:
            src["skill"] = {t: 0.0 for t in src["skill"]}
    messages, key, _ = generate.generate(sim)

    rng = np.random.default_rng(seed + 10_000)
    k = key[key.true_type != "noise"].merge(messages[["msg_id", "timestamp"]], on="msg_id")
    flip = np.where(rng.random(len(k)) < read_errors, -1, 1)
    records = pd.DataFrame({
        "msg_id": k.msg_id, "timestamp": k.timestamp, "source": k.source, "type": k.true_type,
        "instrument": k.instrument, "horizon_days": k.horizon_days, "conviction": k.conviction,
        "direction": np.where(k.direction * flip > 0, "higher", "lower")})

    sc = cfg["scoring"]
    calls = score.outcomes(records, market.load(), cfg["default_horizon_days"])
    calls, _ = score.walk_forward(calls, score.load_priors(sc["prior_per_rating_point"]),
                                  sc["prior_strength"], sc["min_days"], sc["fade_t_stat"])
    res = ranking.evaluate(calls, cfg, ks=KS, n_boot=0)

    out = {"scenario": scenario, "seed": seed,
           "b2_oos": res["conviction"]["regression_oos"]["b2"]}
    for kk in KS:
        r = res["by_k"][str(kk)]
        out[f"days_{kk}"] = r["eligible_days"]
        for row in r["rows"]:
            out[f"{row['key']}_{kk}"] = row["avg"]
        for part in PARTS:
            out[f"{part}_{kk}"] = r[part]["value"]
    return out


def summarise(df: pd.DataFrame) -> dict:
    """Mean across seeds with a 95% interval from the spread between seeds."""
    def stat(x: pd.Series) -> dict:
        x = x.dropna().astype(float)
        se = x.std(ddof=1) / np.sqrt(len(x))
        return dict(mean=round(x.mean(), 4), lo=round(x.mean() - 1.96 * se, 4),
                    hi=round(x.mean() + 1.96 * se, 4), positive=round(float((x > 0).mean()), 3))

    out = {}
    for scenario, g in df.groupby("scenario"):
        out[scenario] = {"seeds": len(g), "b2_oos": stat(g.b2_oos), "by_k": {}}
        for kk in KS:
            out[scenario]["by_k"][str(kk)] = {
                "days": round(g[f"days_{kk}"].mean(), 1),
                "models": {m: stat(g[f"{m}_{kk}"]) for m in ranking.MODELS},
                **{part: stat(g[f"{part}_{kk}"]) for part in PARTS}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--read-errors", type=float, default=0.07,
                    help="share of directions flipped to mimic a model's reading errors")
    args = ap.parse_args()

    jobs = [(s, 1000 + i, args.read_errors) for s in ("skilled", "zero") for i in range(args.seeds)]
    with Pool(os.cpu_count()) as pool:
        df = pd.DataFrame(pool.map(one_world, jobs))
    df.to_csv(OUT_CSV, index=False)
    summary = summarise(df) | {"read_errors": args.read_errors}
    OUT_JSON.write_text(json.dumps(summary, indent=1))

    print(f"{args.seeds} seeds per scenario, reading errors {args.read_errors:.0%}, out of sample only.")
    print("Mean across seeds, 95% interval from the spread between seeds, share of seeds above zero.\n")
    for scenario in ("skilled", "zero"):
        s = summary[scenario]
        print(f"{scenario} sources")
        for kk in KS:
            r = s["by_k"][str(kk)]
            print(f"  K = {kk}   {r['days']:.0f} eligible days on average")
            print("    " + "   ".join(f"{m} {r['models'][m]['mean']:+.3f}" for m in ranking.MODELS))
            for part, label in PARTS.items():
                p = r[part]
                print(f"    {label:<20} {p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]"
                      f"   above zero in {p['positive']:.0%}")
        b = s["b2_oos"]
        print(f"  conviction x source slope b2  {b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]\n")


if __name__ == "__main__":
    main()
