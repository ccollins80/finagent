"""Deterministic query parser for the tool-only path.

Turns a single-metric lookup ("What was the annualized volatility of TSLA in 2023?") into
one tool call, with no LLM involved. Returns None whenever the query is not a clean
single lookup -- the router then escalates to an LLM path.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .periods import parse_period
from .tools import available_tickers

# Order matters: more specific phrases first ("annualized return" before "return").
METRIC_PATTERNS = [
    ("moving_average", r"moving average|\bsma\b"),
    ("correlation", r"correlat"),
    ("annualized_volatility", r"volatil"),
    ("sharpe_ratio", r"sharpe"),
    ("max_drawdown", r"drawdown|peak[- ]to[- ]trough"),
    ("beta", r"\bbeta\b"),
    ("annualized_return", r"annuali[sz]ed return|\bcagr\b|compound annual"),
    ("total_return", r"total return|\breturn(ed)?\b|gain or lose|\bgain(ed)?\b|\blose\b|\blost\b"),
]

# Words that signal comparison, ranking or explanation -> not a pure lookup.
REASONING = re.compile(
    r"\b(which|compare|compared|versus|vs\.?|explain|why|assess|implies?|imply|should|"
    r"among|exceed|higher|lower|better|worse|best|worst|rank|whether|interpret|mean|"
    r"benefit|diversif\w*|riskier|risky)\b",
    re.IGNORECASE,
)
# The query already states a statistic ("... was 0.50", "had a beta of 1.2") -> the user
# wants interpretation of a given number, not a lookup.
GIVEN_STAT = re.compile(
    r"\b(was|were|is|of|had)\s+-?(?!(?:19|20)\d\d\b)(?!\d{4}-\d\d)\d+(\.\d+)?%?",  # not years/dates
    re.IGNORECASE)


def states_statistics(text: str) -> bool:
    return bool(GIVEN_STAT.search(text))


@dataclass
class ToolPlan:
    tool: str
    args: dict


def find_tickers(text: str) -> list[str]:
    known = set(available_tickers()) | {"SPY"}
    seen: list[str] = []
    for tok in re.findall(r"\b[A-Z]{1,5}\b", text):
        if tok in known and tok not in seen:
            seen.append(tok)
    return seen


def find_metrics(text: str) -> list[str]:
    t = text.lower()
    hits = []
    for name, pat in METRIC_PATTERNS:
        if re.search(pat, t):
            hits.append(name)
            if name == "annualized_return":  # "annualized return" also matches "return"
                break
    if "annualized_return" in hits and "total_return" in hits:
        hits.remove("total_return")
    return hits


def parse_query(text: str) -> ToolPlan | None:
    if REASONING.search(text) or states_statistics(text):
        return None
    metrics = find_metrics(text)
    tickers = [t for t in find_tickers(text) if t != "SPY"]
    if len(metrics) != 1:
        return None
    metric = metrics[0]

    if metric == "moving_average":
        w = re.search(r"(\d+)[- ]day", text)
        d = re.search(r"(\d{4}-\d\d-\d\d)", text)
        if len(tickers) == 1 and w and d:
            return ToolPlan("moving_average", {"ticker": tickers[0], "window": int(w.group(1)), "as_of": d.group(1)})
        return None

    period = parse_period(text)
    if period is None:
        return None
    start, end = period

    if metric == "correlation":
        if len(tickers) == 2:
            return ToolPlan("correlation", {"ticker_a": tickers[0], "ticker_b": tickers[1], "start": start, "end": end})
        return None

    if len(tickers) != 1:
        return None
    return ToolPlan(metric, {"ticker": tickers[0], "start": start, "end": end})
