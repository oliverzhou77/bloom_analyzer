"""Cheap first pass. Decide which messages are worth sending to the LLM.

No model is used here, only a few rules, so it costs nothing and runs in
milliseconds. A message is kept when it mentions a rates instrument. Exact
repeats from the same source on the same day are dropped. Everything else
("lol", "run attached", holiday schedules) never reaches the LLM.

The rules lean towards keeping. A wrongly kept message costs a few tokens. A
wrongly dropped one is a call we never score.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from bbg_analyzer.market import ROOT

SETTINGS = ROOT / "config" / "settings.yaml"
OUT = ROOT / "data" / "pipeline" / "triage.jsonl"

RATES_WORDS = re.compile(
    r"\b(\d{1,2}\s?(y|yr|s)\b|\d{1,2}s\d{1,2}s|twos|fives|tens|bonds?|long bond|belly|"
    r"steepen\w*|flatten\w*|curve|dv01|cpi|payrolls|nfp|fomc|fed|ty|fv|tu|wn|ust|tsys?|"
    r"treasur\w+|yields?|duration|front end|long end|gilts?|bunds?)\b", re.I)


def messages_path() -> Path:
    """The clean templated set, or the rewritten one, as chosen in settings.yaml."""
    which = yaml.safe_load(SETTINGS.read_text()).get("messages", "clean")
    name = "messages_messy.jsonl" if which == "messy" else "messages.jsonl"
    return ROOT / "data" / "synthetic" / name


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def triage(messages: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    out = []
    for m in messages:
        text = m["text"].strip()
        key = (m["source"], m["timestamp"][:10], text.lower())
        if len(text) < 12:
            keep, reason = False, "too short"
        elif not RATES_WORDS.search(text):
            keep, reason = False, "no rates content"
        elif key in seen:
            keep, reason = False, "repeat"
        else:
            keep, reason = True, "rates content"
        seen.add(key)
        out.append({"msg_id": m["msg_id"], "keep": keep, "reason": reason})
    return out


def main() -> None:
    path = messages_path()
    messages = read_jsonl(path)
    print(f"reading {path.name}")
    result = triage(messages)
    write_jsonl(OUT, result)
    kept = {r["msg_id"] for r in result if r["keep"]}
    chars_all = sum(len(m["text"]) for m in messages)
    chars_kept = sum(len(m["text"]) for m in messages if m["msg_id"] in kept)
    print(f"{len(messages):,} messages in, {len(kept):,} kept for the LLM "
          f"({1 - len(kept) / len(messages):.0%} dropped)")
    reasons: dict[str, int] = {}
    for r in result:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    for reason, n in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:<18}{n:>6,}")
    print(f"text sent to the LLM: {chars_kept:,} of {chars_all:,} characters")


if __name__ == "__main__":
    main()
