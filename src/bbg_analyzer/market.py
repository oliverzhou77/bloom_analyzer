"""Real UST par yields from the Fed's GSW curve file, plus the curve spreads we trade.

The raw file is the Federal Reserve's Gurkaynak-Sack-Wright Treasury curve
(feds200628.csv). We take par yields at 2, 5, 10 and 30 years, which is how
traders quote the benchmarks, and build the spreads in basis points.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "feds200628.csv"
OUT = ROOT / "data" / "market" / "ust_par_yields.csv"

TENORS = {"2y": "SVENPY02", "5y": "SVENPY05", "10y": "SVENPY10", "30y": "SVENPY30"}

# Every tradable line we talk about. Outrights are in percent, spreads in bp.
# A direction of +1 always means "this number goes up".
INSTRUMENTS = ["2y", "5y", "10y", "30y", "2s10s", "5s30s", "2s5s10s"]
OUTRIGHTS = ["2y", "5y", "10y", "30y"]


def _read_raw(path: Path = RAW) -> pd.DataFrame:
    # The file opens with a few lines of notes before the real header.
    with open(path) as f:
        skip = next(i for i, line in enumerate(f) if line.startswith("Date,"))
    raw = pd.read_csv(path, skiprows=skip, usecols=["Date", *TENORS.values()],
                      parse_dates=["Date"], na_values=["NA"])
    return raw.set_index("Date").rename(columns={v: k for k, v in TENORS.items()})


def build(raw_path: Path = RAW) -> pd.DataFrame:
    y = _read_raw(raw_path).dropna()
    y["2s10s"] = (y["10y"] - y["2y"]) * 100
    y["5s30s"] = (y["30y"] - y["5y"]) * 100
    y["2s5s10s"] = (2 * y["5y"] - y["2y"] - y["10y"]) * 100
    y.index.name = "date"
    return y[INSTRUMENTS].round(4)


def load(path: Path = OUT) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def move_bp(levels: pd.DataFrame, instrument: str, start, end) -> float:
    """Change from the close of `start` to the close of `end`, in bp."""
    d = levels.at[end, instrument] - levels.at[start, instrument]
    return d * 100 if instrument in OUTRIGHTS else d


def main() -> None:
    y = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    y.to_csv(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(y):,} days, "
          f"{y.index[0]:%Y-%m-%d} to {y.index[-1]:%Y-%m-%d}")
    print(y.tail(3).to_string())


if __name__ == "__main__":
    main()
