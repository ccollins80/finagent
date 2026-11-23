"""Rule-based task router.

The proposal frames routing as choosing route r for query q to minimise
    J(r | q) = a*C(r) + b*L(r) + g*E(r, q).
C and L are known per route (tool_only < small_llm < tool_llm). The rules below are a
cheap estimate of E: they pick the cheapest route whose expected error is low, using
interpretable features. A learned classifier can replace `route()` later.

Routes:
  tool_only  -- clean single-metric lookup the parser can turn into one tool call
  small_llm  -- the question supplies its own statistics and asks for interpretation
  tool_llm   -- everything else (comparisons, rankings, multi-step, compute + reason)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parser import REASONING, find_metrics, find_tickers, parse_query, states_statistics

COMPUTE_VERBS = re.compile(r"\b(calculate|compute|determine|find)\b", re.IGNORECASE)

ROUTES = ("tool_only", "small_llm", "tool_llm")
ROUTE_COST_RANK = {r: i for i, r in enumerate(ROUTES)}


@dataclass
class RouteDecision:
    route: str
    reason: str
    features: dict = field(default_factory=dict)
    plan: object = None  # ToolPlan when route == tool_only


def features(query: str) -> dict:
    return {
        "n_tickers": len([t for t in find_tickers(query) if t != "SPY"]),
        "metrics": find_metrics(query),
        "reasoning_words": bool(REASONING.search(query)),
        "states_statistics": states_statistics(query),
        "explicit_compute": bool(COMPUTE_VERBS.search(query)),
    }


def route(query: str) -> RouteDecision:
    f = features(query)
    plan = parse_query(query)
    if plan is not None:
        return RouteDecision("tool_only", f"single lookup -> {plan.tool}", f, plan)
    if f["states_statistics"] and not f["explicit_compute"]:
        return RouteDecision("small_llm", "statistics given in question; interpretation only", f)
    if f["n_tickers"] > 1 or f["reasoning_words"]:
        why = "multiple assets" if f["n_tickers"] > 1 else "comparison/reasoning requested"
    else:
        why = "computation plus reasoning, or unparseable query"
    return RouteDecision("tool_llm", why, f)
