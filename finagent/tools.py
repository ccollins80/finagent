"""Deterministic financial tools.

These serve three purposes:
  1. The "tool-only" execution path (no LLM call at all).
  2. Functions exposed to the tool-augmented LLM via function calling (see TOOL_SPECS).
  3. Ground truth for the benchmark — every quantitative answer is computed here.

Conventions (state these in the report so the ground truth is unambiguous):
  * Prices are split/dividend-adjusted daily closes; date ranges are inclusive.
  * Windows are anchored on the last close before `start` (standard "return in 2023" convention).
  * Adjusted closes include dividends, so returns are total returns and will run slightly
    above price-only figures quoted in the press.
  * Daily returns are simple returns: p_t / p_{t-1} - 1.
  * Annualization uses 252 trading days.
  * Volatility = std(daily returns, ddof=1) * sqrt(252).
  * Sharpe = (mean daily return - rf/252) / std daily return * sqrt(252), rf default 0.
  * Max drawdown is reported as a negative fraction (e.g. -0.35 = -35%).
  * All values are fractions, not percentages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BENCHMARK, get_series, load_prices

TRADING_DAYS = 252


def _window(ticker: str, start: str | None, end: str | None) -> pd.Series:
    """Closes for the window, anchored on the last close BEFORE `start`.

    This matches the usual convention: "AAPL's return in 2023" runs from the 2022-12-30
    close to the 2023-12-29 close, so the first trading day's move is included.
    (For windows starting at the very beginning of the dataset no prior close exists.)
    """
    s = get_series(ticker, None, end)
    if start:
        i = s.index.searchsorted(pd.Timestamp(start))
        s = s.iloc[max(i - 1, 0):]
    if len(s) < 2:
        raise ValueError(f"Not enough data for {ticker} between {start} and {end}")
    return s


def _returns(ticker: str, start: str | None, end: str | None) -> pd.Series:
    return _window(ticker, start, end).pct_change().dropna()


# ---------------------------------------------------------------- single-asset

def total_return(ticker: str, start: str, end: str) -> float:
    """Cumulative return from the close before `start` to the last close on/before `end`."""
    s = _window(ticker, start, end)
    return float(s.iloc[-1] / s.iloc[0] - 1)


def annualized_return(ticker: str, start: str, end: str) -> float:
    """Compound annual growth rate over the window."""
    s = _window(ticker, start, end)
    years = (len(s) - 1) / TRADING_DAYS
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1)


def annualized_volatility(ticker: str, start: str, end: str) -> float:
    """Annualized standard deviation of daily simple returns."""
    return float(_returns(ticker, start, end).std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(ticker: str, start: str, end: str, risk_free_rate: float = 0.0) -> float:
    """Annualized Sharpe ratio of daily returns (risk_free_rate is annual)."""
    r = _returns(ticker, start, end) - risk_free_rate / TRADING_DAYS
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def max_drawdown(ticker: str, start: str, end: str) -> float:
    """Largest peak-to-trough decline in the window (negative fraction)."""
    s = _window(ticker, start, end)
    return float((s / s.cummax() - 1).min())


def moving_average(ticker: str, window: int, as_of: str) -> float:
    """Simple moving average of the last `window` closes up to and including `as_of`."""
    s = get_series(ticker, None, as_of)
    if len(s) < window:
        raise ValueError(f"Only {len(s)} observations before {as_of}, need {window}")
    return float(s.iloc[-window:].mean())


def price_on(ticker: str, date: str) -> float:
    """Adjusted close on `date`, or the last trading day before it."""
    return float(get_series(ticker, None, date).iloc[-1])


# ------------------------------------------------------------------ multi-asset

def correlation(ticker_a: str, ticker_b: str, start: str, end: str) -> float:
    """Pearson correlation of daily returns between two tickers."""
    a, b = _returns(ticker_a, start, end), _returns(ticker_b, start, end)
    joined = pd.concat([a, b], axis=1, join="inner").dropna()
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


def beta(ticker: str, start: str, end: str, benchmark: str = BENCHMARK) -> float:
    """Beta of daily returns against the benchmark (default SPY)."""
    a, m = _returns(ticker, start, end), _returns(benchmark, start, end)
    joined = pd.concat([a, m], axis=1, join="inner").dropna()
    cov = np.cov(joined.iloc[:, 0], joined.iloc[:, 1], ddof=1)
    return float(cov[0, 1] / cov[1, 1])


METRICS = {
    "total_return": total_return,
    "annualized_return": annualized_return,
    "annualized_volatility": annualized_volatility,
    "sharpe_ratio": sharpe_ratio,
    "max_drawdown": max_drawdown,
    "beta": beta,
}


def rank_by_metric(tickers: list[str], metric: str, start: str, end: str,
                   descending: bool = True) -> list[tuple[str, float]]:
    """Compute `metric` for each ticker and return [(ticker, value), ...] sorted."""
    fn = METRICS[metric]
    scored = [(t.upper(), fn(t, start, end)) for t in tickers]
    return sorted(scored, key=lambda x: x[1], reverse=descending)


def available_tickers() -> list[str]:
    return sorted(c for c in load_prices().columns if c != BENCHMARK)


# ------------------------------------------------- registry for routing / LLMs

TOOLS = {
    "total_return": total_return,
    "annualized_return": annualized_return,
    "annualized_volatility": annualized_volatility,
    "sharpe_ratio": sharpe_ratio,
    "max_drawdown": max_drawdown,
    "moving_average": moving_average,
    "price_on": price_on,
    "correlation": correlation,
    "beta": beta,
    "rank_by_metric": rank_by_metric,
}

_T = {"type": "string", "description": "Stock ticker, e.g. AAPL"}
_S = {"type": "string", "description": "Start date, YYYY-MM-DD (inclusive)"}
_E = {"type": "string", "description": "End date, YYYY-MM-DD (inclusive)"}


def _spec(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props, "required": required}}


# Provider-neutral JSON-schema specs (Anthropic `tools=` format; trivially adapted for OpenAI).
TOOL_SPECS = [
    _spec("total_return", "Cumulative return of a stock over a date range, as a fraction.",
          {"ticker": _T, "start": _S, "end": _E}, ["ticker", "start", "end"]),
    _spec("annualized_return", "CAGR of a stock over a date range, as a fraction.",
          {"ticker": _T, "start": _S, "end": _E}, ["ticker", "start", "end"]),
    _spec("annualized_volatility", "Annualized volatility of daily returns, as a fraction.",
          {"ticker": _T, "start": _S, "end": _E}, ["ticker", "start", "end"]),
    _spec("sharpe_ratio", "Annualized Sharpe ratio of daily returns.",
          {"ticker": _T, "start": _S, "end": _E,
           "risk_free_rate": {"type": "number", "description": "Annual risk-free rate, default 0"}},
          ["ticker", "start", "end"]),
    _spec("max_drawdown", "Largest peak-to-trough decline (negative fraction).",
          {"ticker": _T, "start": _S, "end": _E}, ["ticker", "start", "end"]),
    _spec("moving_average", "Simple moving average of closing prices as of a date.",
          {"ticker": _T, "window": {"type": "integer"},
           "as_of": {"type": "string", "description": "YYYY-MM-DD"}},
          ["ticker", "window", "as_of"]),
    _spec("price_on", "Adjusted closing price on a date (or last trading day before).",
          {"ticker": _T, "date": {"type": "string", "description": "YYYY-MM-DD"}},
          ["ticker", "date"]),
    _spec("correlation", "Correlation of daily returns between two stocks.",
          {"ticker_a": _T, "ticker_b": _T, "start": _S, "end": _E},
          ["ticker_a", "ticker_b", "start", "end"]),
    _spec("beta", "Beta of a stock's daily returns versus SPY.",
          {"ticker": _T, "start": _S, "end": _E}, ["ticker", "start", "end"]),
    _spec("rank_by_metric", "Rank several stocks by a metric; returns [[ticker, value], ...].",
          {"tickers": {"type": "array", "items": {"type": "string"}},
           "metric": {"type": "string", "enum": list(METRICS)},
           "start": _S, "end": _E,
           "descending": {"type": "boolean", "description": "True = highest first"}},
          ["tickers", "metric", "start", "end"]),
]


def call_tool(name: str, args: dict):
    """Dispatch a tool call by name (used by the LLM execution path)."""
    return TOOLS[name](**args)
