"""Generate fake sell-side messages on top of the real UST market.

Each fake source has a hidden skill for each kind of message (see
config/simulation.yaml). When a source "writes" a directional message, it
looks at a noisy version of what the market really did next:

    signal = skill * z + sqrt(1 - skill^2) * noise

where z is the real move over the message's horizon, scaled by that
instrument's typical move. The sign of the signal sets the direction it
recommends, and its size sets how strongly it is worded. A source with skill 0
is a coin flip. A source with skill 0.45 is right much more often, but nowhere
near always.

Outputs (in data/synthetic/):
    messages.jsonl    what the desk would see: time, source, sender, channel, text
    answer_key.jsonl  the truth for each message, for grading extraction later
    hidden_skill.csv  the true skill table, for grading the source scores later
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bbg_analyzer import market

ROOT = market.ROOT
CONFIG = ROOT / "config" / "simulation.yaml"
OUT_DIR = ROOT / "data" / "synthetic"

TYPES = ["flow", "idea", "preview", "color"]

# ---------------------------------------------------------------- vocabulary

TENOR_WORDS = {
    "2y": ["2y", "2s", "twos", "2yr"],
    "5y": ["5y", "5s", "fives", "5yr"],
    "10y": ["10y", "10s", "tens", "10yr"],
    "30y": ["30y", "30s", "bonds", "the long bond"],
}

CLIENTS = [
    "real money", "RM", "asset managers", "fast money", "HFs", "Asia real money",
    "reserve managers", "insurers", "pension accounts", "CTAs", "macro funds",
    "Japanese accounts", "a large US asset manager", "bank portfolios",
]

BUY_VERBS = ["better buyers of", "buying", "adding", "lifting offers in", "picking up"]
SELL_VERBS = ["better sellers of", "selling", "lightening up on", "hitting bids in", "offloading"]

SIZE_WORDS = {
    1: ["", " in small size", ", nothing big", ", light so far"],
    2: [" in decent size", ", ~250k dv01", ", steady all morning", ", decent clip"],
    3: [" in big size", ", ~1mm dv01 and counting", ", very persistent", ", biggest we've seen this week"],
}

FLOW_EXTRAS = [
    "", "", "", " street looks short into it", " Asia did the same overnight",
    " might be index related", " mostly via futures", " cash and futures both",
]

COLOR_REASONS = [
    "after the data", "on supply concession", "with oil higher", "with equities offered",
    "on Fed speak", "month-end flows", "no real catalyst", "on headlines out of Europe",
    "with JGBs moving", "into the auction",
]
MOMENTUM_VIEWS = [
    "feels like there's more to go", "wouldn't fight it", "momentum looks intact",
    "think this extends", "positioning says it keeps going",
]
FADE_VIEWS = [
    "looks overdone, would fade", "feels stretched here", "expect some retracement",
    "would lean against it", "not sure it holds into the close",
]

IDEA_RATIONALES = [
    "Positioning is still long and the data has stopped helping.",
    "Supply is heavy over the next two weeks.",
    "Fed pricing looks too aggressive relative to our forecast.",
    "Term premium has room to rebuild.",
    "Carry and roll are both positive here.",
    "Data momentum is softening.",
    "Cheap to our fair value model by about one standard deviation.",
    "Month-end extension should help.",
    "Curve has lagged the move in the front end.",
    "Seasonals favour it into year end.",
    "Technicals look supportive after the failed break.",
]

HEDGES = [
    "That said, we hold this view loosely.",
    "On the other hand, risks are two-sided.",
    "We would not be surprised by a move the other way first.",
    "Clearly this depends on the incoming data.",
]

NOISE = [
    "morning all", "gm", "pls call when free", "can you give me a ring re: axes",
    "OOO until Monday, please contact {other} in my absence",
    "Reminder: early close on Friday", "can we set up a call Thursday?", "+1",
    "thanks!", "lol", "run attached", "Webinar invite: our 2027 rates outlook, sign up below",
    "Repo GC opened {gc}", "axes in the 7y sector, ping me", "anyone around?",
    "{tenor} looks interesting here, thoughts?", "will send the deck shortly",
    "apologies, ignore previous", "happy friday", "who's covering you this week?",
    "Holiday schedule for next week attached",
]

HORIZON_WORDS = {5: "1 week", 10: "2 weeks", 15: "3 weeks", 20: "1 month"}

FIRST = ["Nils", "Priya", "Marcus", "Hannah", "Dev", "Sofia", "Tom", "Aiko", "Ben", "Lena",
         "Raj", "Claire", "Owen", "Mei", "Jonah", "Elena", "Sam", "Ivy", "Theo", "Nadia",
         "Felix", "Grace", "Luca", "Rosa", "Kenji", "Maya", "Ollie", "Zara", "Hugo", "Leah"]
LAST = ["Berg", "Shah", "Doyle", "Kim", "Patel", "Romero", "Walsh", "Tanaka", "Cole", "Fischer",
        "Mehta", "Dubois", "Reyes", "Lin", "Hart", "Novak", "Price", "Ward", "Okafor", "Silva"]


# ------------------------------------------------------------------ helpers

class Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def pick(self, items, p=None):
        return items[self.rng.choice(len(items), p=p)]

    def signal(self, skill: float, z: float) -> tuple[int, int]:
        s = skill * z + math.sqrt(1 - skill**2) * self.rng.standard_normal()
        direction = 1 if s >= 0 else -1
        conviction = 1 if abs(s) < 0.5 else (2 if abs(s) < 1.2 else 3)
        return direction, conviction


def fmt_level(instrument: str, level: float) -> str:
    if instrument in market.OUTRIGHTS:
        return f"{level:.2f}%"
    return f"{level:.1f}bp"


def action_words(g: Gen, inst: str, d: int) -> str:
    if inst in market.OUTRIGHTS:
        t = g.pick(TENOR_WORDS[inst])
        if d < 0:
            return g.pick([f"Buy {t}", f"Long {t}", f"Receive {inst}", f"Go long {t}"])
        return g.pick([f"Sell {t}", f"Short {t}", f"Pay {inst}"])
    if inst == "2s5s10s":
        if d < 0:
            return g.pick(["Receive the belly in 2s5s10s", "Buy 5s vs 2s and 10s"])
        return g.pick(["Pay the belly in 2s5s10s", "Sell 5s vs 2s and 10s"])
    word = "steepener" if d > 0 else "flattener"
    return g.pick([f"{inst} {word}", f"Enter a {inst} {word}",
                   f"{'Steepen' if d > 0 else 'Flatten'} {inst}"])


def style_text(g: Gen, style: str, text: str, kind: str) -> str:
    if style == "terse":
        text = text.replace(", ", " ").replace(". ", ", ").rstrip(".")
        return text.lower() if kind != "idea" else text
    if style == "verbose":
        opener = g.pick(["Hi all, ", "Morning, ", "Quick one: ", "Team, ", ""])
        tail = " " + g.pick(HEDGES) if g.rng.random() < 0.5 else ""
        return opener + text + tail
    return text


def event_calendar(dates: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, str]]:
    """Approximate release calendar. NFP is the first Friday, CPI is taken as the
    second Wednesday (real CPI dates move around), FOMC uses statement days."""
    fomc = ["2025-12-10", "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
            "2026-07-29", "2026-09-16", "2026-10-28"]
    events = [(pd.Timestamp(d), "FOMC") for d in fomc]
    for m in pd.period_range(dates[0], dates[-1], freq="M"):
        first = date(m.year, m.month, 1)
        fridays = [first + timedelta(days=i) for i in range(31)
                   if (first + timedelta(days=i)).month == m.month
                   and (first + timedelta(days=i)).weekday() == 4]
        weds = [first + timedelta(days=i) for i in range(31)
                if (first + timedelta(days=i)).month == m.month
                and (first + timedelta(days=i)).weekday() == 2]
        events.append((pd.Timestamp(fridays[0]), "NFP"))
        events.append((pd.Timestamp(weds[1]), "CPI"))
    out = []
    for d, name in events:
        pos = dates.searchsorted(d)  # roll to next trading day if needed
        if 1 <= pos < len(dates):
            out.append((dates[pos], name))
    return sorted(set(out))


# ---------------------------------------------------------------- message makers

def make_flow(g, src, t, levels, z, H):
    inst = g.pick(["2y", "5y", "10y", "30y", "2s10s", "5s30s"],
                  p=[0.18, 0.22, 0.32, 0.13, 0.10, 0.05])
    h = H["flow"]
    d, conv = g.signal(src["skill"]["flow"], z[h].at[t, inst])
    client = g.pick(CLIENTS)
    size = g.pick(SIZE_WORDS[conv])
    extra = g.pick(FLOW_EXTRAS)
    if inst in market.OUTRIGHTS:
        tenor = g.pick(TENOR_WORDS[inst])
        verb = g.pick(BUY_VERBS if d < 0 else SELL_VERBS)
        text = g.pick([
            f"{client} {verb} {tenor}{size}.{extra}",
            f"seeing {client} {verb} {tenor}{size}.{extra}",
            f"Flow: {client} {verb} {tenor}{size}.",
            f"{tenor}, {client} {verb} them{size}.{extra}",
        ])
    else:
        word = "steepeners" if d > 0 else "flatteners"
        text = g.pick([
            f"{client} putting on {inst} {word}{size}.",
            f"decent {inst} {word[:-1]} interest from {client}{size}.",
            f"Flow: {inst} {word} from {client}{size}.{extra}",
        ])
    return text, dict(true_type="flow", instrument=inst, direction=d, horizon_days=h,
                      conviction=conv), "IB chat", None


def make_color(g, src, t, levels, z, H, prev):
    inst = g.pick(["2y", "5y", "10y", "30y", "2s10s"], p=[0.2, 0.15, 0.4, 0.1, 0.15])
    h = H["color"]
    d, conv = g.signal(src["skill"]["color"], z[h].at[t, inst])
    today = market.move_bp(levels, inst, prev, t)
    sign_today = 1 if today >= 0 else -1
    if inst in market.OUTRIGHTS:
        tenor = g.pick(TENOR_WORDS[inst])
        desc = f"{tenor} {today:+.1f}bp on the day"
    else:
        desc = f"{inst} {'steeper' if today >= 0 else 'flatter'} by {abs(today):.1f}bp"
    view = g.pick(MOMENTUM_VIEWS if d == sign_today else FADE_VIEWS)
    text = f"{desc} {g.pick(COLOR_REASONS)}, {view}."
    return text, dict(true_type="color", instrument=inst, direction=d, horizon_days=h,
                      conviction=conv), "IB chat", None


def make_idea(g, src, t, prev, levels, z, H, vols):
    inst = g.pick(market.INSTRUMENTS, p=[0.08, 0.14, 0.16, 0.07, 0.25, 0.18, 0.12])
    h = int(g.pick(H["idea"]))
    d, conv = g.signal(src["skill"]["idea"], z[h].at[t, inst])
    entry = levels.at[prev, inst]  # they quote yesterday's close
    v = vols[h][inst] / (100 if inst in market.OUTRIGHTS else 1)
    target = entry + d * 1.2 * v
    stop = entry - d * 0.7 * v
    act = action_words(g, inst, d)
    conv_word = {1: "Small risk.", 2: "Medium conviction.", 3: "High conviction."}[conv]
    rationale = g.pick(IDEA_RATIONALES)
    E, T, S = (fmt_level(inst, x) for x in (entry, target, stop))
    if src["style"] == "terse":
        text = f"{act} @ {E}, tgt {T}, stop {S}. {HORIZON_WORDS[h]} view. {rationale}"
    else:
        text = g.pick([
            f"TRADE IDEA: {act} at {E}, target {T}, stop {S}. Horizon {HORIZON_WORDS[h]}. "
            f"{rationale} {conv_word}",
            f"New trade: {act}, entry {E}. {rationale} Looking for {T} over "
            f"the next {HORIZON_WORDS[h]}, would stop out at {S}.",
            f"{conv_word} {act} from {E}. Target {T} / stop {S}, {HORIZON_WORDS[h]}. {rationale}",
        ])
    subject = g.pick(["Trade idea", "Rates strategy", "New trade", "Weekly trade update",
                      f"{inst}: new recommendation"])
    return text, dict(true_type="idea", instrument=inst, direction=d, horizon_days=h,
                      conviction=conv, entry=round(entry, 4), target=round(target, 4),
                      stop=round(stop, 4)), "research email", subject


def make_preview(g, src, t, event, levels, z, H):
    h = H["preview"]
    inst = "2y" if (event == "FOMC" or g.rng.random() < 0.7) else "10y"
    d, conv = g.signal(src["skill"]["preview"], z[h].at[t, inst])
    tenor = g.pick(TENOR_WORDS[inst])
    trade = f"{'pay' if d > 0 else 'receive'} {tenor}" if g.rng.random() < 0.5 else \
            f"be {'short' if d > 0 else 'long'} {tenor}"
    if event == "CPI":
        cons = g.pick([0.2, 0.3])
        fc = cons + 0.1 * d if conv > 1 else cons
        skew = "higher" if d > 0 else "lower"
        text = (f"CPI preview: we look for core {fc:.1f}% m/m vs {cons:.1f}% consensus, "
                f"risks skewed {skew}. Prefer to {trade} into the print.")
    elif event == "NFP":
        cons = int(g.rng.integers(9, 19)) * 10
        fc = cons + d * int(g.rng.integers(3, 9)) * 10
        text = (f"Payrolls preview: we're at {fc}k vs {cons}k consensus. "
                f"Would {trade} into the number.")
    else:
        tone = "hawkish" if d > 0 else "dovish"
        text = (f"FOMC preview: we expect the statement and dots to come across {tone} "
                f"relative to current pricing. Prefer to {trade} into the meeting.")
    return text, dict(true_type="preview", instrument=inst, direction=d, horizon_days=h,
                      conviction=conv, event=event), "research email", f"{event} preview"


def make_noise(g, src, senders):
    text = g.pick(NOISE).format(
        other=g.pick(senders), gc=f"{g.rng.uniform(3.4, 4.1):.2f}",
        tenor=g.pick(TENOR_WORDS[g.pick(market.OUTRIGHTS)]))
    return text, dict(true_type="noise"), "IB chat", None


# ------------------------------------------------------------------ main

def generate(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = Gen(cfg["seed"])
    all_levels = market.load()
    levels = all_levels.loc[cfg["start_date"]:cfg["end_date"]]
    dates = levels.index
    H = cfg["horizon_days"]
    horizons = sorted({H["flow"], H["color"], H["preview"], *H["idea"]})

    # Real forward moves (bp) and their typical size, per horizon.
    fwd, z, vols = {}, {}, {}
    for h in horizons:
        chg = levels.shift(-h) - levels
        chg[market.OUTRIGHTS] *= 100
        fwd[h] = chg
        vols[h] = chg.std()
        z[h] = chg / vols[h]

    events = event_calendar(dates)
    total_vol = sum(s["volume"] for s in cfg["sources"])
    msgs, keys = [], []

    for src in cfg["sources"]:
        n = round(cfg["n_messages"] * src["volume"] / total_vol)
        senders = [f"{g.pick(FIRST)} {g.pick(LAST)}" for _ in range(3)]
        mix = src["mix"]
        kinds = list(mix)
        p = np.array([mix[k] for k in kinds], dtype=float)
        p /= p.sum()
        for _ in range(n):
            kind = g.pick(kinds, p=p)
            if kind == "preview":
                ev_day, event = events[g.rng.integers(len(events))]
                i = dates.get_loc(ev_day) - 1
            elif kind == "idea":
                i = int(g.rng.integers(1, len(dates) - max(H["idea"])))
            else:
                i = int(g.rng.integers(1, len(dates) - 2))
            t, prev = dates[i], dates[i - 1]

            if kind == "flow":
                text, key, channel, subject = make_flow(g, src, t, levels, z, H)
            elif kind == "color":
                text, key, channel, subject = make_color(g, src, t, levels, z, H, prev)
            elif kind == "idea":
                text, key, channel, subject = make_idea(g, src, t, prev, levels, z, H, vols)
            elif kind == "preview":
                text, key, channel, subject = make_preview(g, src, t, event, levels, z, H)
            else:
                text, key, channel, subject = make_noise(g, src, senders)

            if kind != "noise":
                key["realized_bp"] = round(float(fwd[key["horizon_days"]].at[t, key["instrument"]]), 2)
                key["realized_z"] = round(float(z[key["horizon_days"]].at[t, key["instrument"]]), 3)
            text = style_text(g, src["style"], text, kind)

            # Color quotes the day's move, so it is sent near the close.
            lo, hi = {"preview": (420, 540), "idea": (390, 720), "color": (900, 990)}.get(kind, (420, 990))
            minute = int(g.rng.integers(lo, hi))
            ts = t + pd.Timedelta(minutes=minute)
            sender = g.pick(senders)
            msgs.append(dict(timestamp=ts, source=src["code"],
                             sender=f"{sender} ({src['name']})", channel=channel,
                             subject=subject, text=text))
            keys.append(dict(source=src["code"], date=t.date().isoformat(), **key))

    m = pd.DataFrame(msgs)
    k = pd.DataFrame(keys)
    order = m["timestamp"].argsort(kind="stable")
    m, k = m.iloc[order].reset_index(drop=True), k.iloc[order].reset_index(drop=True)
    ids = [f"m{i:05d}" for i in range(1, len(m) + 1)]
    m.insert(0, "msg_id", ids)
    k.insert(0, "msg_id", ids)
    m["timestamp"] = m["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    skill = pd.DataFrame({s["code"]: s["skill"] for s in cfg["sources"]}).T[TYPES]
    skill.index.name = "source"
    return m, k, skill


def sanity_table(k: pd.DataFrame, skill: pd.DataFrame) -> pd.DataFrame:
    """Does the hidden skill actually show up in the generated calls?"""
    d = k[k.true_type != "noise"]
    rows = []
    for (s, t), grp in d.groupby(["source", "true_type"]):
        hit = (np.sign(grp.realized_bp) == grp.direction).mean()
        ic = np.corrcoef(grp.direction, grp.realized_z)[0, 1] if len(grp) > 2 else np.nan
        rows.append(dict(source=s, type=t, n=len(grp), true_skill=skill.at[s, t],
                         hit_rate=round(hit, 2), ic=round(ic, 2)))
    return pd.DataFrame(rows)


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    if not market.OUT.exists():
        market.main()
    m, k, skill = generate(cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m.to_json(OUT_DIR / "messages.jsonl", orient="records", lines=True, force_ascii=False)
    k.to_json(OUT_DIR / "answer_key.jsonl", orient="records", lines=True)
    skill.to_csv(OUT_DIR / "hidden_skill.csv")

    print(f"{len(m):,} messages from {m.source.nunique()} sources, "
          f"{m.timestamp.min()[:10]} to {m.timestamp.max()[:10]}")
    print(k.true_type.value_counts().to_string(), "\n")
    tab = sanity_table(k, skill)
    with pd.option_context("display.width", 120):
        print(tab.pivot(index="source", columns="type", values="ic").round(2)
              .to_string(), "\n  ^ realized IC (direction vs real move)\n")
        print(tab.pivot(index="source", columns="type", values="true_skill")
              .to_string(), "\n  ^ hidden skill\n")
        print(tab.pivot(index="source", columns="type", values="n").to_string(),
              "\n  ^ number of calls")


if __name__ == "__main__":
    main()
