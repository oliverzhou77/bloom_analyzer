"""Build the one-file page: report/index.html.

Three tabs. Today is the ranked digest for a PM. Sources is the scorecard.
Evidence is for checking whether any of it is real.

The Evidence tab is the one place that compares against the hidden skill table
and the answer key. The pipeline that produced the scores never saw either.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bbg_analyzer import ranking, score
from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import OUT as TRIAGE
from bbg_analyzer.triage import messages_path, read_jsonl

TEMPLATE = Path(__file__).with_name("page.html")
OUT = ROOT / "report" / "index.html"
SYNTH = ROOT / "data" / "synthetic"
WORLDS = ROOT / "data" / "ranking_worlds.json"   # written by bbg-ranking-worlds


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build() -> dict:
    calls, table, cfg = score.run()
    if calls.empty:
        raise SystemExit("No call has both an instrument and a direction, so nothing can be "
                         "scored. Run `uv run bbg-check` to see what extraction got wrong.")
    bt, sc = cfg["backtest"], cfg["scoring"]
    usd = bt["target_annual_vol_usd"]
    oos = pd.Timestamp(bt["out_of_sample_from"])
    messages = {m["msg_id"]: m for m in read_jsonl(messages_path())}
    triage = read_jsonl(TRIAGE)
    registry = yaml.safe_load(score.REGISTRY.read_text())

    # ---- Today
    per_day_in = pd.Series([m["timestamp"][:10] for m in messages.values()]).value_counts()
    kept_ids = {t["msg_id"] for t in triage if t["keep"]}
    per_day_kept = pd.Series([messages[i]["timestamp"][:10] for i in kept_ids]).value_counts()
    rows = []
    for c in calls.itertuples():
        m = messages[c.msg_id]
        rows.append(dict(
            id=c.msg_id, d=c.date.strftime("%Y-%m-%d"), tm=m["timestamp"][11:], s=c.source,
            who=m["sender"], ch=m["channel"], ty=c.type, i=c.instrument, dir=int(c.sign),
            h=int(c.horizon), e=_r(c.entry, 4), tg=_r(c.target, 4), st=_r(c.stop, 4),
            cv=_r(c.conviction, 0), w=_r(c.w_learned), p=_r(c.w_prior), o=_r(c.outcome, 2),
            bp=_r(c.move_bp, 1), tx=m["text"]))
    days = {d: dict(n_in=int(per_day_in.get(d, 0)), n_kept=int(per_day_kept.get(d, 0)))
            for d in sorted(per_day_in.index)}

    # ---- Sources
    books = score.backtest(calls, cfg)
    calls["pnl_learned"] = books["w_learned"][1]
    worth = calls.groupby("source").pnl_learned.sum()
    worth_cell = calls.groupby(["source", "type"]).pnl_learned.sum()
    cells = []
    for r in table.itertuples():
        cells.append(dict(s=r.source, ty=r.type, calls=int(r.calls), days=int(r.days),
                          hit=_r(r.hit_rate), avg=_r(r.average), t=_r(r.t_stat, 2), prior=_r(r.prior),
                          score=_r(r.score), usd=_r(worth_cell.get((r.source, r.type), 0), 0)))
    sources = [dict(code=code, name=e["name"], notes=" ".join(str(e.get("notes", "")).split()),
                    ratings=e.get("ratings") or {}, usd=_r(worth.get(code, 0), 0))
               for code, e in registry.items()]

    # ---- Evidence: backtest
    names = {"w_equal": "Equal weight, all sources", "w_prior": "Desk priors only",
             "w_learned": "Learned weights"}
    strategies, curves = [], {}
    done = calls.dropna(subset=["outcome"])
    all_days = list(books["w_equal"][0].index)
    for col, name in names.items():
        daily, per_call = books[col]
        curves[col] = [round(v) for v in daily.cumsum().values]
        strategies.append(dict(key=col, name=name,
                               all=score.strategy_stats(daily, per_call, calls, col),
                               oos=score.strategy_stats(daily, per_call, calls, col, oos)))

    # ---- Evidence: does a higher weight mean a better call? (out of sample)
    o = done[done.date >= oos].copy()
    o["signed"] = np.sign(o.w_learned) * o.outcome
    ignored_calls = o[o.w_learned == 0]
    ignored = dict(n=len(ignored_calls), avg=_r(ignored_calls.outcome.mean()),
                   hit=_r((ignored_calls.outcome > 0).mean())) if len(ignored_calls) else None
    o = o[o.w_learned != 0].copy()
    o["bucket"] = pd.qcut(o.w_learned.abs().rank(method="first"), 5, labels=False)
    buckets = [dict(q=int(q) + 1, n=len(g), avg=_r(g.signed.mean()), hit=_r((g.signed > 0).mean()),
                    w=_r(g.w_learned.abs().mean()))
               for q, g in o.groupby("bucket")]

    # ---- Evidence: conviction
    conv = [dict(cv=int(cv), n=len(g), avg=_r(g.outcome.mean()), hit=_r((g.outcome > 0).mean()))
            for cv, g in done.dropna(subset=["conviction"]).groupby("conviction")]

    # ---- Evidence: against the hidden truth (answer key side)
    hidden = pd.read_csv(SYNTH / "hidden_skill.csv", index_col=0)
    scatter = []
    for r in table.itertuples():
        true = hidden.at[r.source, r.type]
        if pd.notna(true):
            scatter.append(dict(s=r.source, ty=r.type, true=_r(true), score=_r(r.score),
                                prior=_r(r.prior), days=int(r.days)))
    enough = [p for p in scatter if p["days"] >= sc["min_days"]]
    corr = lambda a, b: _r(np.corrcoef([p[a] for p in enough], [p[b] for p in enough])[0, 1], 2)
    key = pd.read_json(SYNTH / "answer_key.jsonl", lines=True).set_index("msg_id")
    rec = pd.read_json(score.RECORDS, lines=True).set_index("msg_id").join(key, rsuffix="_true")
    real = rec[rec.true_type != "noise"]
    right = ((real.type == real.true_type) & (real.instrument == real.instrument_true)
             & (real.direction.map({"higher": 1, "lower": -1}) == real.direction_true))
    tri = pd.DataFrame(triage).set_index("msg_id").join(key.true_type)

    return dict(
        meta=dict(extractor=str(rec.extractor.iloc[0]), message_set=messages_path().name,
                  first=min(days), last=max(days), usd=usd, oos=str(oos.date()),
                  min_days=sc["min_days"], k=sc["prior_strength"], fade_t=sc["fade_t_stat"], thr=bt["read_threshold"]),
        days=days, calls=rows, sources=sources, cells=cells, strategies=strategies,
        curve_days=[pd.Timestamp(d).strftime("%Y-%m-%d") for d in all_days], curves=curves,
        buckets=buckets, ignored=ignored, conviction=conv, scatter=scatter,
        ranking=ranking.evaluate(calls, cfg),
        ranking_worlds=json.loads(WORLDS.read_text()) if WORLDS.exists() else None,
        truth=dict(n=len(enough), learned=corr("score", "true"), prior=corr("prior", "true")),
        funnel=dict(messages=len(messages), kept=len(kept_ids), scoreable=len(calls),
                    noise_total=int((tri.true_type == "noise").sum()),
                    noise_dropped=int(((tri.true_type == "noise") & ~tri.keep).sum()),
                    real_dropped=int(((tri.true_type != "noise") & ~tri.keep).sum()),
                    extraction_right=_r(right.mean())),
    )


def main() -> None:
    data = build()
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    t = data["truth"]
    print(f"wrote {OUT.relative_to(ROOT)} ({len(html) / 1e6:.1f} MB)")
    print(f"learned score vs hidden skill, correlation {t['learned']} "
          f"(registry priors alone: {t['prior']}) over {t['n']} cells")
    for b in data["buckets"]:
        print(f"  weight bucket {b['q']}: avg outcome {b['avg']:+.3f}, hit {b['hit']:.0%}, n {b['n']}")
    top = sorted(data["sources"], key=lambda s: -s["usd"])
    print("worth: " + ", ".join(f"{s['code']} ${s['usd']:,.0f}" for s in top))
    print("conviction: " + ", ".join(f"{c['cv']}: {c['avg']:+.2f}" for c in data["conviction"]))


if __name__ == "__main__":
    main()
