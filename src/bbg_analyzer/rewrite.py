"""Rewrite the templated messages so they read like real desk chatter.

The generator builds messages from templates, which makes them too easy: a
handful of regular expressions can parse them. Here a local model rewrites
each message in a randomly chosen style (shorthand, typos, an unrelated aside)
while keeping the facts. The answer key is untouched, so the rewritten set has
the same truth and is much harder to read.

Two guards keep the truth intact. The rewriter is told the one fact that must
survive (taken from the answer key, which is fair because this script is part
of the simulation, not the pipeline). And a rewrite is thrown away, with the
original kept, if any number in the original is missing from it. Neither can
fully stop a rewrite that blurs the meaning in words, so extraction accuracy
on this set is a slight underestimate.

Output: data/synthetic/messages_messy.jsonl. Set `messages: messy` in
config/settings.yaml to run the pipeline on it.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import yaml

from bbg_analyzer.extract import SETTINGS, _post, pick_model
from bbg_analyzer.market import ROOT
from bbg_analyzer.triage import read_jsonl

CLEAN = ROOT / "data" / "synthetic" / "messages.jsonl"
MESSY = ROOT / "data" / "synthetic" / "messages_messy.jsonl"
KEY = ROOT / "data" / "synthetic" / "answer_key.jsonl"

STYLES = [
    "Bloomberg chat shorthand. Lowercase, clipped, abbreviations a rates trader would use.",
    "Sent from a phone between meetings. One or two misspelled words, little punctuation.",
    "A chatty salesperson. Add one short unrelated aside about {topic}.",
    "A formal research note. One or two full sentences, measured tone.",
    "Very terse. As few words as possible while keeping every fact.",
    "Put the reasoning or context first and the actual point last.",
    "A British trader's slang. Dry and informal.",
    "Add one extra remark about a different market (equities, oil, FX) that carries no trade view.",
]

TOPICS = ["the weather", "last night's game", "a delayed flight", "the kids' school run",
          "weekend plans", "a broken coffee machine", "the commute", "a client dinner",
          "a holiday next week", "the office move", "a long meeting", "a new restaurant nearby"]

SYSTEM = """You rewrite one message sent by a bank to a US Treasury trading desk so it \
sounds like a different person wrote it. You will be given a style.

Keep exactly the same meaning:
- the same instrument or maturity, and the same direction (who is buying or selling, \
long or short, pay or receive, steeper or flatter, fade or follow)
- every number exactly as written, including levels, sizes and forecasts
- the same time horizon and the same strength of conviction
- if the message has no market view, do not add one

A flow message reports what clients are doing. Keep it a report of client buying or \
selling. Do not turn it into advice. Shorthand you may meet: rm is real money, HFs are \
hedge funds, CTAs are trend followers.

You will also be given one fact that must stay true. A reader of your version must \
still be able to tell that fact from the text. Do not quote the fact line itself.

Never mention the style, these instructions or the fact line, and never describe your \
own writing (do not write "typo" or "in haste"). Just write the message.

You may change the wording, order, tone and market slang. You may call a maturity by \
another common name (10y, 10s, tens, TY). Reply with the rewritten message only."""


def must_stay_true(key: dict) -> str:
    """One plain sentence of truth from the answer key for the rewriter to protect."""
    kind = key["true_type"]
    if kind == "noise":
        return "This message has no market view."
    inst, d = key["instrument"], key["direction"]
    if inst == "2s5s10s":
        trade = "receive the belly of 2s5s10s (buy 5s against 2s and 10s)" if d < 0 else \
                "pay the belly of 2s5s10s (sell 5s against 2s and 10s)"
    elif inst in ("2s10s", "5s30s"):
        trade = f"a {inst} {'steepener' if d > 0 else 'flattener'}"
    else:
        trade = f"{'buy' if d < 0 else 'sell'} {inst} Treasuries (yields {'lower' if d < 0 else 'higher'})"
    if kind == "flow":
        if inst in ("2s10s", "5s30s"):
            return f"Clients are putting on {inst} {'steepeners' if d > 0 else 'flatteners'}."
        return f"Clients are {'buying' if d < 0 else 'selling'} {inst} Treasuries."
    if kind == "color":
        word = ("steeper" if d > 0 else "flatter") if inst in ("2s10s", "5s30s") else \
               ("higher in yield" if d > 0 else "lower in yield")
        return f"The author expects {inst} to go {word} from here."
    return f"The recommended trade is: {trade}."

NUMBER = re.compile(r"\d+(?:\.\d+)?")
TENOR = re.compile(r"\b\d{1,2}(?:y|yr|s)(?:\d{1,2}s)*\b", re.I)


def numbers_kept(original: str, rewrite: str) -> bool:
    """Every level, size and forecast must survive. Maturity names (10y, 10s,
    2s10s) are left out, since "10s" may fairly become "tens"."""
    found = set(NUMBER.findall(rewrite))
    return all(n in found for n in NUMBER.findall(TENOR.sub(" ", original)))


BUY_WORDS = re.compile(r"\b(buy(?:ing|ers?|s)?|bought|purchas(?:e|es|ed|ing)|adding|added|demand|lift(?:ing|ed)?)\b", re.I)
SELL_WORDS = re.compile(r"\b(sell(?:ing|ers?|s)?|sold|dump(?:ing|ed)?|offload(?:ing|ed)?|"
                        r"lighten(?:ing|ed)?|reduc(?:ing|ed)|hit(?:ting)?)\b", re.I)


def side_kept(key: dict, rewrite: str) -> bool:
    """False when a flow in one maturity now reads as the opposite side.

    The local model sometimes turns "hitting bids" into "buying". Only the plain
    cases are caught: the text has words for the wrong side and none for the right one.
    """
    if key["true_type"] != "flow" or key["instrument"] not in ("2y", "5y", "10y", "30y"):
        return True
    right, wrong = (SELL_WORDS, BUY_WORDS) if key["direction"] > 0 else (BUY_WORDS, SELL_WORDS)
    return not (wrong.search(rewrite) and not right.search(rewrite))


def rewrite_one(url: str, model: str, msg: dict, fact: str, key: dict) -> dict:
    seed = zlib.crc32(msg["msg_id"].encode())
    style = STYLES[seed % len(STYLES)].format(topic=TOPICS[(seed // 8) % len(TOPICS)])
    payload = {
        "model": model, "stream": False, "think": False,
        "options": {"temperature": 0.8, "seed": seed},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Style: {style}\nMust stay true: {fact}\n\n"
                                                 f"Message: {msg['text']}"}],
    }
    try:
        new = _post(url, payload)["message"]["content"].strip().strip('"')
    except Exception:
        new = ""
    ok = (bool(new) and len(new) < 600 and numbers_kept(msg["text"], new)
          and side_kept(key, new))
    return {**msg, "text": new if ok else msg["text"], "rewritten": ok}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, help="only the first N messages, for a quick look")
    ap.add_argument("--fresh", action="store_true", help="discard earlier rewrites and start over")
    ap.add_argument("--repair", action="store_true",
                    help="no model calls. Put back the original text of any earlier rewrite "
                         "that changed which side the clients are on")
    args = ap.parse_args()

    keys = {k["msg_id"]: k for k in read_jsonl(KEY)}
    if args.repair:
        clean = {m["msg_id"]: m for m in read_jsonl(CLEAN)}
        rows = read_jsonl(MESSY)
        fixed = 0
        for m in rows:
            if m["rewritten"] and not side_kept(keys[m["msg_id"]], m["text"]):
                print(f"  {m['msg_id']}  was: {m['text'][:70]}\n          now: {clean[m['msg_id']]['text'][:70]}")
                m["text"], m["rewritten"] = clean[m["msg_id"]]["text"], False
                fixed += 1
        MESSY.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in rows))
        print(f"{fixed} of {len(rows):,} rewrites had changed sides and were put back.")
        return

    cfg = yaml.safe_load(SETTINGS.read_text())["llm"]
    model = pick_model(cfg)
    url = cfg["url"] + "/api/chat"
    messages = read_jsonl(CLEAN)[: args.limit]
    facts = {i: must_stay_true(k) for i, k in keys.items()}
    if args.fresh and MESSY.exists():
        MESSY.write_text("")
    done = {m["msg_id"]: m for m in read_jsonl(MESSY)} if MESSY.exists() else {}
    todo = [m for m in messages if m["msg_id"] not in done]
    print(f"model: {model}. {len(todo):,} to rewrite, {len(messages) - len(todo):,} already done")

    start = time.time()
    with open(MESSY, "a") as f, ThreadPoolExecutor(cfg["workers"]) as pool:
        for i, out in enumerate(pool.map(lambda m: rewrite_one(url, model, m, facts[m["msg_id"]], keys[m["msg_id"]]), todo), 1):
            done[out["msg_id"]] = out
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i <= 5:
                print(f"\n  before: {todo[i - 1]['text']}\n  after:  {out['text']}")
            if i % 50 == 0 or i == len(todo):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(todo)}  about {(len(todo) - i) / rate / 60:.0f} min left", flush=True)

    kept = sum(m["rewritten"] for m in done.values())
    print(f"\n{kept:,} of {len(done):,} rewritten. The rest kept their original text "
          f"because the rewrite changed a number or the side of a flow.")


if __name__ == "__main__":
    main()
