"""Market data pipeline: download once from Yahoo Finance, then serve from a local parquet cache.

The demo and all experiments read from the cache only, so results are reproducible
and nothing depends on the network at demo time.

    python -m finagent.data            # download / refresh the cache
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"

# 25 large caps across sectors, plus SPY as the market benchmark (used for beta).
TICKERS = [
    # Tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
    # Finance
    "JPM", "BAC", "GS", "V",
    # Healthcare
    "JNJ", "PFE", "UNH", "LLY",
    # Consumer
    "KO", "PEP", "WMT", "MCD", "NKE",
    # Energy / Industrials
    "XOM", "CVX", "CAT", "BA", "GE",
]
BENCHMARK = "SPY"
START = "2021-01-01"
END = "2026-01-01"  # exclusive in yfinance -> data through 2025-12-31


def download(tickers: list[str] | None = None, start: str = START, end: str = END) -> pd.DataFrame:
    """Download split/dividend-adjusted daily closes and write them to the parquet cache."""
    import yfinance as yf

    tickers = list(tickers or TICKERS) + [BENCHMARK]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    closes = closes.dropna(how="all").sort_index()
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    closes.index.name = "date"

    missing = [t for t in tickers if t not in closes.columns or closes[t].isna().all()]
    if missing:
        raise RuntimeError(f"No data returned for: {missing}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    closes.to_parquet(PRICES_PATH)
    load_prices.cache_clear()
    return closes


@lru_cache(maxsize=1)
def load_prices() -> pd.DataFrame:
    """Wide DataFrame: index = trading date, columns = tickers, values = adjusted close."""
    if not PRICES_PATH.exists():
        raise FileNotFoundError(f"{PRICES_PATH} not found. Run `python -m finagent.data` first.")
    return pd.read_parquet(PRICES_PATH)


def get_series(ticker: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """Adjusted close for one ticker over [start, end] (inclusive, ISO dates)."""
    prices = load_prices()
    ticker = ticker.upper()
    if ticker not in prices.columns:
        raise KeyError(f"Unknown ticker {ticker!r}. Available: {sorted(prices.columns)}")
    s = prices[ticker].loc[start:end].dropna()
    if len(s) < 2:
        raise ValueError(f"Not enough data for {ticker} between {start} and {end}")
    return s


if __name__ == "__main__":
    df = download()
    print(f"Cached {df.shape[1]} tickers x {df.shape[0]} days "
          f"({df.index.min().date()} to {df.index.max().date()}) -> {PRICES_PATH}")
