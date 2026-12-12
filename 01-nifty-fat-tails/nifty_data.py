"""Load and check daily index closes for the fat-tails notebook.

Nifty 50: the loader uses the first source that is available.
  1. nifty50.csv in this folder. Download it from NSE Indices: niftyindices.com > Reports > Historical Data >
     NIFTY 50. The data starts in 1990. The video uses the data from 3 Nov 1995.
  2. The CSV file in the NIFTY_CSV environment variable. The file must have a date column and a close column.
  3. Yahoo Finance (^NSEI), through yfinance. This needs no setup, but the data starts in September 2007.
S&P 500: the CSV file in SPX_CSV, if it is set. If not, Yahoo Finance (^GSPC).

Each series carries its source in series.attrs: "source" ("nse", "csv" or "yahoo"), "file" and "file_sha256". The
results file records them, with a SHA-256 of the closes themselves (fat_tails.closes_sha256), so two runs on different
data never look the same.

The CSV reader stops on bad data. It does not drop a row: a dropped close joins two days into one return, and this study
is about the extreme returns.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def read_closes(path) -> pd.Series:
    """Read a date column and a close column. Raise ValueError on any date or close that is not valid."""
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in df.columns}
    try:
        date = next(cols[c] for c in cols if "date" in c)
        close = next(cols[c] for c in cols if c.startswith("close"))
    except StopIteration:
        raise ValueError(f"{path.name}: needs a date column and a close column, has {list(df.columns)}") from None
    raw = df[date].str.strip()
    if raw.str.match(r"^\d{4}-\d{2}-\d{2}$").all():   # ISO dates: do not let day-first parsing swap day and month
        when = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    else:                                             # NSE downloads write dates like 03-Nov-1995 or 03 Nov 1995
        when = pd.to_datetime(raw, dayfirst=True, format="mixed", errors="coerce")
    bad = raw[when.isna()]
    if len(bad):
        raise ValueError(f"{path.name}: {len(bad)} dates are not valid, first: {bad.iloc[0]!r}")
    text = df[close].str.replace(",", "", regex=False).str.strip()   # NSE files can write 1,100.25
    prices = pd.to_numeric(text, errors="coerce")
    bad = df[close][prices.isna()]
    if len(bad):
        raise ValueError(f"{path.name}: {len(bad)} closes are not numbers, first: {bad.iloc[0]!r} "
                         f"on {raw[prices.isna()].iloc[0]}")
    s = pd.Series(prices.to_numpy(dtype=float), index=pd.DatetimeIndex(when), name="close").sort_index()
    check_closes(s, path.name)
    s.attrs.update(file=path.name, file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return s


def check_closes(s: pd.Series, name: str = "series") -> None:
    if s.index.has_duplicates:
        d = s.index[s.index.duplicated()][0]
        raise ValueError(f"{name}: duplicate trading date {d:%Y-%m-%d}")
    if not np.isfinite(s.to_numpy()).all():
        raise ValueError(f"{name}: missing or non-finite closes")
    if (s <= 0).any():
        raise ValueError(f"{name}: a close is zero or negative, on {s.index[(s <= 0).to_numpy()][0]:%Y-%m-%d}")


def longest_gaps(s: pd.Series, n: int = 3) -> pd.Series:
    """The n longest gaps between two closes, in calendar days, indexed by the date after the gap.

    A full check needs an exchange calendar with its holidays and special sessions. This is a quick look: on NSE a gap
    of more than 5 days is rare, so read any long gap before you trust the returns next to it.
    """
    gaps = s.index.to_series().diff().dt.days.dropna()
    return gaps.nlargest(n).astype(int)


def _yahoo(ticker, start, end) -> pd.Series:
    import yfinance as yf  # the fallback source needs this package only
    df = yf.download(ticker, start=start, end=pd.Timestamp(end) + pd.Timedelta(days=1), auto_adjust=False, progress=False)
    s = df["Close"].squeeze().dropna().astype(float)
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    s.name = "close"
    check_closes(s, ticker)
    s.attrs.update(file=None, file_sha256=None)
    return s


def _cut(s: pd.Series, start, end, **attrs) -> pd.Series:
    out = s[start:end].copy()
    out.attrs = {**s.attrs, **attrs}
    return out


def load_nifty_closes(start="1995-11-03", end="2026-06-30") -> pd.Series:
    for p, src in [(HERE / "nifty50.csv", "nse"), (os.environ.get("NIFTY_CSV"), "csv")]:
        if p and Path(p).exists():
            s = read_closes(p)
            print(f"Nifty 50 from {Path(p).name}")
            break
    else:
        s, src = _yahoo("^NSEI", start, end), "yahoo"
        print("Nifty 50 from Yahoo Finance (starts Sep 2007). The results go to results/yahoo_run.json.")
    return _cut(s, start, end, source=src, index="NIFTY 50")


def load_spx_closes(start="1950-01-01", end="2026-06-30") -> pd.Series:
    p = os.environ.get("SPX_CSV")
    if p and Path(p).exists():
        s, src = read_closes(p), "csv"
    else:
        s, src = _yahoo("^GSPC", start, end), "yahoo"
    return _cut(s, start, end, source=src, index="S&P 500")
