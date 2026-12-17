"""Turn each kept message into a structured record that can be scored.

Two backends write the same record:

    ollama   a local model reads the message and fills in the fields
    rules    regular expressions, no model needed

Direction is always about the quoted number, the yield or the spread in bp.
"lower" means the source expects it to fall (buying, receiving, long,
flattener, receiving the belly). "higher" is the opposite.

The model is not asked for that direction. It is asked what the message says
in the author's own terms (buy, sell, steepener, fade today's move), and the
code turns that into higher or lower. Models read language well and get bond
sign conventions wrong, so the arithmetic stays in code.

Results are cached by model and message text, so a rerun only pays for
messages it has not seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ValidationError

from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import SETTINGS, messages_path, read_jsonl, write_jsonl
from bbg_analyzer.triage import OUT as TRIAGE

OUT = ROOT / "data" / "pipeline" / "records.jsonl"
CACHE = ROOT / "data" / "pipeline" / "llm_cache.jsonl"
PROMPT_VERSION = "v4"

Instrument = Literal["2y", "5y", "10y", "30y", "2s10s", "5s30s", "2s5s10s"]


class Record(BaseModel):
    type: Literal["flow", "idea", "preview", "color", "other"]
    instrument: Optional[Instrument] = None
    direction: Optional[Literal["higher", "lower"]] = None
    horizon_days: Optional[int] = None
    entry: Optional[float] = None
    target: Optional[float] = None
    stop: Optional[float] = None
    conviction: Optional[Literal[1, 2, 3]] = None
    stance: Optional[str] = None        # what the model read, before conversion
    todays_move: Optional[str] = None


# The schema the model must fill. Every field is required and may be null.
# Pydantic's own schema marks fields with defaults as optional, and a model
# held to that schema is free to leave them out, so it is written by hand.
STANCES = ["buy", "sell", "steepener", "flattener", "receive_belly", "pay_belly",
           "follow_todays_move", "fade_todays_move", "expects_higher", "expects_lower"]

SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"enum": ["flow", "idea", "preview", "color", "other"]},
        "instrument": {"enum": ["2y", "5y", "10y", "30y", "2s10s", "5s30s", "2s5s10s", None]},
        "todays_move": {"enum": ["up", "down", None]},
        "stance": {"enum": [*STANCES, None]},
        "horizon_days": {"type": ["integer", "null"]},
        "entry": {"type": ["number", "null"]},
        "target": {"type": ["number", "null"]},
        "stop": {"type": ["number", "null"]},
        "conviction": {"enum": [1, 2, 3, None]},
    },
    "required": ["type", "instrument", "todays_move", "stance", "horizon_days", "entry",
                 "target", "stop", "conviction"],
}

SYSTEM = """You read short messages that banks send to a US Treasury trading desk and \
turn each one into a JSON record. Always include all nine fields.

type
  flow     a report of what clients are buying or selling right now
  idea     a trade recommendation, usually with entry, target and stop
  preview  a forecast ahead of CPI, payrolls or the FOMC, with a preferred trade
  color    a comment on today's price move, with a view on what comes next
  other    anything else, including chatter and questions with no view

instrument
  One of 2y, 5y, 10y, 30y, 2s10s, 5s30s, 2s5s10s.
  "twos", "2s" and "2yr" on their own are 2y. "tens" and "TY" are 10y. "bonds" and
  "the long bond" are 30y. Use 2s10s or 5s30s only when both maturities are written
  together as a curve. "Sell 2s" is 2y, not 2s10s. "5s" and "fives" on their own are
  5y. Use 2s5s10s only for "the belly", "the fly" or "5s vs 2s and 10s".

todays_move
  Only for color. Did the yield or spread go up or down today?
    up    +5.6bp, higher, steeper, sold off, cheapened
    down  -2.2bp, "off 2.2bp", lower, flatter, rallied
  null for every other type.

stance
  What the message says, in the author's own terms. Do not convert it into a yield
  direction. That is done later.
    buy, sell            one maturity. buy covers buying, long, receiving, adding.
                         sell covers selling, short, paying, dumping, lightening up.
                         For a flow it is what the clients are doing. "would be short
                         2y" is sell.
    steepener, flattener for 2s10s and 5s30s. "stp" and "stps" are steepeners, "flt"
                         and "flts" are flatteners. Buying a flattener, adding to
                         flatteners and flattener interest are all flattener. The same
                         goes for steepeners. Selling or unwinding one is the opposite.
    receive_belly, pay_belly   for 2s5s10s. Buying 5s against 2s and 10s is receive_belly.
    follow_todays_move   color where the author thinks today's move continues:
                         "more to go", "wouldn't fight it", "momentum intact", "extends"
    fade_todays_move     color where the author doubts today's move: "overdone",
                         "stretched", "would fade", "lean against it", "not sure it
                         holds", "expect some retracement"
    expects_higher, expects_lower   only when the author states outright where the
                         yield or spread is going and nothing above fits
  Every flow, idea, preview and color has a stance. null only for other.

  Dealer shorthand is easy to read backwards. Go by the verb, not by the word bid or
  offer. A client who hits a bid is selling to it. A client who lifts or takes an offer
  is buying from it.
    "real money hitting bids in 2y"         sell
    "10y bids getting hit all morning"      sell
    "pensions lifting offers in the 5y"     buy
    "10y offers lifted, decent clip"        buy
    "better sellers of tens"                sell
    "hfs buying 2s10s flt"                  flattener

horizon_days  trading days, only when stated. 1 week = 5, 2 weeks = 10, 1 month = 20.
entry, target, stop  the levels as written, numbers only. 4.25% is 4.25, 54.8bp is 54.8.
conviction  1 small or light, 2 medium or decent size, 3 high conviction or big size.

Use null for anything the message does not say. Do not guess levels or horizons."""


def to_direction(stance: Optional[str], todays_move: Optional[str]) -> Optional[str]:
    """Turn what the author said into where the yield or spread is expected to go."""
    if stance in ("sell", "steepener", "pay_belly", "expects_higher"):
        return "higher"
    if stance in ("buy", "flattener", "receive_belly", "expects_lower"):
        return "lower"
    if todays_move in ("up", "down"):
        same = "higher" if todays_move == "up" else "lower"
        other = "lower" if todays_move == "up" else "higher"
        if stance == "follow_todays_move":
            return same
        if stance == "fade_todays_move":
            return other
    return None


# ------------------------------------------------------------------ rules

NUM = r"(-?\d+(?:\.\d+)?)\s?(?:%|bp)"
OUTRIGHT_WORDS = [
    ("2y", r"\b(2y|2yr|2s|twos)\b"), ("5y", r"\b(5y|5yr|5s|fives)\b"),
    ("10y", r"\b(10y|10yr|10s|tens)\b"), ("30y", r"\b(30y|30yr|30s|bonds|long bond)\b"),
]
BUY = r"buy|long\b|receiv|adding|lifting offers|picking up"
SELL = r"sell|short\b|\bpay|lightening|hitting bids|offloading"
FADE = r"fade|overdone|stretched|retrace|lean against|not sure it holds"


def _find(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text, re.I)
    return float(m.group(1)) if m else None


def extract_rules(text: str) -> Record:
    t = text.lower()

    if re.search(r"2s5s10s|belly|5s vs 2s and 10s", t):
        inst = "2s5s10s"
    elif "2s10s" in t:
        inst = "2s10s"
    elif "5s30s" in t:
        inst = "5s30s"
    else:
        inst = next((name for name, pat in OUTRIGHT_WORDS if re.search(pat, t)), None)

    entry = _find(r"(?:\bat|@|from|entry)\s?" + NUM, t)
    target = _find(r"(?:target|tgt|looking for)\s?" + NUM, t)
    stop = _find(r"(?:stop out at|stop)\s?" + NUM, t)

    if "preview" in t:
        kind = "preview"
    elif target is not None or "trade idea" in t:
        kind = "idea"
    elif re.search(r"on the day|(steeper|flatter) by", t):
        kind = "color"
    elif inst and re.search(BUY + "|" + SELL + "|steepener|flattener", t):
        kind = "flow"
    else:
        return Record(type="other")
    if inst is None:
        return Record(type="other")

    def stated_direction(s: str) -> Optional[str]:
        if inst == "2s5s10s":
            if re.search(r"receive the belly|buy 5s", s):
                return "lower"
            return "higher" if re.search(r"pay the belly|sell 5s", s) else None
        if inst in ("2s10s", "5s30s"):
            if "steep" in s:
                return "higher"
            return "lower" if "flat" in s else None
        if re.search(BUY, s):
            return "lower"
        return "higher" if re.search(SELL, s) else None

    if kind == "idea" and entry is not None and target is not None:
        direction = "higher" if target > entry else "lower"
    elif kind == "color":
        move = re.search(r"([+-]\d+(?:\.\d+)?)bp on the day", t)
        if move:
            today = "higher" if float(move.group(1)) >= 0 else "lower"
        else:
            today = "higher" if "steeper" in t else "lower"
        other = "lower" if today == "higher" else "higher"
        direction = other if re.search(FADE, t) else today
    elif kind == "preview":
        tail = t.split("prefer to")[-1].split("would")[-1]
        direction = stated_direction(tail)
    else:
        direction = stated_direction(t)

    horizon = None
    m = re.search(r"(\d)\s?(week|month)", t)
    if m:
        horizon = int(m.group(1)) * (5 if m.group(2) == "week" else 20)

    if re.search(r"high conviction|big size|1mm|persistent|biggest", t):
        conviction = 3
    elif re.search(r"medium conviction|decent|250k|steady", t):
        conviction = 2
    else:
        conviction = 1

    return Record(type=kind, instrument=inst, direction=direction, horizon_days=horizon,
                  entry=entry, target=target, stop=stop, conviction=conviction)


# ------------------------------------------------------------------ ollama

def _post(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def pick_model(cfg: dict) -> str:
    with urllib.request.urlopen(cfg["url"] + "/api/tags", timeout=10) as r:
        installed = [m["name"] for m in json.loads(r.read())["models"]]
    if cfg["model"] in installed:
        return cfg["model"]
    for name in installed:
        if cfg["model_hint"].lower() in name.lower():
            return name
    raise SystemExit(f"No Ollama model matches '{cfg['model']}'. Installed: {installed}")


class Ollama:
    def __init__(self, cfg: dict):
        self.url = cfg["url"] + "/api/chat"
        self.model = pick_model(cfg)
        self.think_off = True
        self.last_error = ""

    def extract(self, message: dict) -> Optional[Record]:
        """One record, or None if the model could not be reached after two tries."""
        for attempt in (1, 2):
            try:
                return self._extract(message)
            except Exception as e:  # noqa: BLE001 - one bad call must not stop the run
                body = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                self.last_error = f"{type(e).__name__}: {e} {body}".strip()
        return None

    def _extract(self, message: dict) -> Record:
        user = f"Channel: {message['channel']}\n"
        if message.get("subject"):
            user += f"Subject: {message['subject']}\n"
        user += f"Message: {message['text']}"
        payload = {
            "model": self.model, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}],
        }
        if self.think_off:
            payload["think"] = False
        try:
            reply = _post(self.url, payload)
        except urllib.error.HTTPError as e:
            if e.code != 400 or not self.think_off:
                raise
            self.think_off = False  # this model has no thinking switch
            payload.pop("think")
            reply = _post(self.url, payload)
        try:
            raw = json.loads(reply["message"]["content"])
            raw["direction"] = to_direction(raw.get("stance"), raw.get("todays_move"))
            return Record.model_validate(raw)
        except (ValueError, ValidationError):
            return Record(type="other")


# ------------------------------------------------------------------ main

def _cache_key(model: str, message: dict) -> str:
    raw = "|".join([PROMPT_VERSION, model, message["channel"], message.get("subject") or "",
                    message["text"]])
    return hashlib.sha1(raw.encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=["ollama", "rules"])
    ap.add_argument("--limit", type=int, help="only the first N kept messages, for a quick test")
    ap.add_argument("--match", help="only messages whose text matches this pattern, for a "
                                    "targeted test such as --match 'hitting bids|lifting offers'")
    args = ap.parse_args()

    cfg = yaml.safe_load(SETTINGS.read_text())
    backend = args.backend or cfg["llm"]["backend"]
    if not TRIAGE.exists():
        raise SystemExit("Run `uv run bbg-triage` first.")
    keep = {r["msg_id"] for r in read_jsonl(TRIAGE) if r["keep"]}
    todo = [m for m in read_jsonl(messages_path()) if m["msg_id"] in keep]
    if args.match:
        todo = [m for m in todo if re.search(args.match, m["text"], re.I)]
    todo = todo[: args.limit]

    start = time.time()
    if backend == "rules":
        model = "rules"
        records = [extract_rules(m["text"]) for m in todo]
        new = 0
    else:
        llm = Ollama(cfg["llm"])
        model = llm.model
        print(f"model: {model}")
        cache = {r["key"]: r["record"] for r in read_jsonl(CACHE)} if CACHE.exists() else {}
        keys = [_cache_key(model, m) for m in todo]
        missing = {k: m for k, m in zip(keys, todo) if k not in cache}
        new = len(missing)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE, "a") as f, ThreadPoolExecutor(cfg["llm"]["workers"]) as pool:
            failed = 0
            for i, (k, rec) in enumerate(zip(missing, pool.map(llm.extract, missing.values())), 1):
                if rec is None:
                    failed += 1
                    if failed == i and i >= 5:
                        raise SystemExit(f"The first {i} calls to the model all failed. "
                                         f"Last error: {llm.last_error}")
                    continue
                cache[k] = rec.model_dump()
                f.write(json.dumps({"key": k, "record": cache[k]}) + "\n")
                f.flush()
                if i % 25 == 0 or i == new:
                    rate = i / (time.time() - start)
                    print(f"  {i}/{new}  {rate:.1f} msg/s  "
                          f"about {(new - i) / rate / 60:.0f} min left", flush=True)
        if failed:
            print(f"  {failed} calls failed and were left as unread. Run again to retry them. "
                  f"Last error: {llm.last_error}")
        records = [Record.model_validate(cache[k]) if k in cache else Record(type="other")
                   for k in keys]

    rows = [{"msg_id": m["msg_id"], "timestamp": m["timestamp"], "source": m["source"],
             "extractor": model, **r.model_dump()} for m, r in zip(todo, records)]
    write_jsonl(OUT, rows)
    scoreable = sum(r["type"] != "other" and r["instrument"] is not None
                    and r["direction"] is not None for r in rows)
    print(f"{len(rows):,} records written with {model} in {time.time() - start:.0f}s "
          f"({new:,} new model calls). {scoreable:,} can be scored.")


if __name__ == "__main__":
    main()
