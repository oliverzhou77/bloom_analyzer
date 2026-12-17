"""Grade triage and extraction against the answer key.

This is the only pipeline-side script allowed to open answer_key.jsonl, and it
only reports accuracy. Nothing it reads is fed back into the records.
"""

from __future__ import annotations

import pandas as pd

from bbg_analyzer.extract import OUT as RECORDS
from bbg_analyzer.market import OUTRIGHTS, ROOT
from bbg_analyzer.triage import OUT as TRIAGE

KEY = ROOT / "data" / "synthetic" / "answer_key.jsonl"


def main() -> None:
    key = pd.read_json(KEY, lines=True).set_index("msg_id")
    tri = pd.read_json(TRIAGE, lines=True).set_index("msg_id")
    rec = pd.read_json(RECORDS, lines=True).set_index("msg_id")

    key = key.loc[tri.index]  # a --limit run only covers part of the set
    real = key.true_type != "noise"
    print("Triage")
    print(f"  noise dropped             {(~tri.keep[~real]).mean():.1%}  of {(~real).sum():,}")
    lost = real & ~tri.keep
    print(f"  real messages dropped     {lost.sum():,} of {real.sum():,}"
          f"  ({(tri.reason[lost] == 'repeat').sum():,} were exact repeats)")

    j = rec.join(key, rsuffix="_true")
    j["dir_num"] = j.direction.map({"higher": 1, "lower": -1})
    truth = j.true_type.replace("noise", "other")
    r = j[j.true_type != "noise"]
    print(f"\nExtraction with {rec.extractor.iloc[0]}, {len(j):,} records")
    print(f"  type                      {(j.type == truth).mean():.1%}")
    print(f"  instrument                {(r.instrument == r.instrument_true).mean():.1%}")
    print(f"  direction                 {(r.dir_num == r.direction_true).mean():.1%}")
    ideas = r[r.true_type == "idea"]
    if len(ideas):
        print(f"  idea horizon              {(ideas.horizon_days == ideas.horizon_days_true).mean():.1%}")
        tol = ideas.instrument_true.isin(OUTRIGHTS).map({True: 0.006, False: 0.06})
        for f in ("entry", "target", "stop"):
            ok = (ideas[f] - ideas[f + "_true"]).abs() <= tol
            print(f"  idea {f:<21}{ok.mean():.1%}")
    all_ok = (r.type == r.true_type) & (r.instrument == r.instrument_true) & (r.dir_num == r.direction_true)
    print(f"  type, instrument and direction all right   {all_ok.mean():.1%}")
    print("\n  direction accuracy by true type")
    print((r.dir_num == r.direction_true).groupby(r.true_type).agg(["mean", "size"])
          .round(3).to_string(header=False).replace("\n", "\n    ").join(["    ", ""]))
    noise = j[j.true_type == "noise"]
    if len(noise):
        print(f"\n  noise that got past triage and was called a signal   "
              f"{(noise.type != 'other').sum():,} of {len(noise):,}")


if __name__ == "__main__":
    main()
