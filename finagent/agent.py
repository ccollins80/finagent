"""FinAgent and the fixed baselines, all behind one `run(system, query)` interface.

Systems:
  finagent       router picks tool_only / small_llm / tool_llm per query (the proposal)
  large_only     high-capability LLM for every query, no tools   (baseline 1)
  small_only     small LLM for every query, no tools             (baseline 2)
  tool_llm_only  high-capability LLM WITH tools for every query  (baseline 3)
  web_llm_only   Opus with web search + fetch, no FinAgent tools (opt-in extra)
  small_tool_llm small LLM (Haiku) WITH the same tools for every query (opt-in extra)

Every run returns a RunResult with the answer plus latency, tokens, cost and model calls.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from . import llm
from .data import load_prices
from .router import route
from .tools import TOOL_SPECS, available_tickers, call_tool

SYSTEMS = ("finagent", "large_only", "small_only", "tool_llm_only", "web_llm_only", "small_tool_llm",
           "finagent_v2")
DEFAULT_SYSTEMS = SYSTEMS[:4]  # the rest are opt-in extras
# finagent_v2: same router, but route 3 (tool-augmented LLM) uses Haiku instead of Opus.
# Motivated by the small_tool_llm baseline: with the tools, Haiku matched Opus on computation.


def _dataset_note() -> str:
    idx = load_prices().index
    return (f"Dataset: daily split/dividend-adjusted closes for {', '.join(available_tickers())} "
            f"and SPY, {idx.min().date()} to {idx.max().date()}.")


FORMAT_RULES = (
    "Report returns, volatility and drawdowns as percentages with two decimals (e.g. 34.52%); "
    "report Sharpe ratio, beta and correlation as decimals (e.g. 1.23). "
    "Lead with the direct answer in the first sentence; add brief reasoning only if the question asks for it."
)

TOOL_SYSTEM = (
    "You are a financial analytics assistant with tools that compute statistics over a local "
    "price dataset. {dataset} Always call tools to obtain numbers; never estimate them. "
    "Use calendar boundaries for periods (e.g. 'in 2023' = start 2023-01-01, end 2023-12-31; "
    "'first half of 2022' = 2022-01-01 to 2022-06-30). Tools return fractions, not percentages. "
    + FORMAT_RULES
)
SMALL_SYSTEM = ("You are a concise financial analyst. Answer using the statistics given in the "
                "question; do not invent new figures. Keep it to 2-4 sentences. " + FORMAT_RULES)
NO_TOOL_SYSTEM = ("You are a financial analyst. Answer the question directly. If it asks for a "
                  "number or a ticker, always give a specific one (your best estimate if unsure). "
                  + FORMAT_RULES)
# Same conventions the benchmark uses, so a web answer isn't marked wrong for a different-but-valid definition.
CONVENTIONS = (
    "Conventions: use split/dividend-adjusted daily closes (so returns are total returns); a period "
    "like 'in 2023' runs from the last close before it (2022-12-30) to the last close in it; daily "
    "returns are simple returns; annualized volatility = standard deviation of daily returns x sqrt(252); "
    "Sharpe ratio uses a 0% risk-free rate unless stated; beta is versus SPY on daily returns; "
    "maximum drawdown is the largest peak-to-trough decline. "
)
WEB_SYSTEM = ("You are a financial analyst with web search and web fetch. Use the web to find or "
              "compute the figures the question needs; you may fetch historical price data. "
              + CONVENTIONS + "If it asks for a number or a ticker, always give a specific one "
              "(your best estimate if unsure). " + FORMAT_RULES)

METRIC_LABEL = {
    "total_return": "Total return", "annualized_return": "Annualized return (CAGR)",
    "annualized_volatility": "Annualized volatility", "sharpe_ratio": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown", "beta": "Beta vs SPY", "correlation": "Correlation of daily returns",
    "moving_average": "Simple moving average", "price_on": "Adjusted close",
}
PCT = {"total_return", "annualized_return", "annualized_volatility", "max_drawdown"}


@dataclass
class RunResult:
    system: str
    query: str
    answer: str
    route: str
    route_reason: str = ""
    latency_s: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    models: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    error: str | None = None
    web_searches: int = 0

    def to_dict(self):
        return asdict(self)


def format_tool_answer(tool: str, args: dict, value) -> str:
    label = METRIC_LABEL.get(tool, tool)
    subject = args.get("ticker") or f"{args.get('ticker_a')} / {args.get('ticker_b')}"
    if "start" in args:
        when = f"from {args['start']} to {args['end']}"
    else:
        when = f"as of {args.get('as_of') or args.get('date')}"
    if tool in PCT:
        shown = f"{value * 100:.2f}% ({value:.4f})"
    elif tool in ("moving_average", "price_on"):
        shown = f"${value:,.2f}"
    else:
        shown = f"{value:.3f}"
    return f"{label} of {subject} {when}: {shown}"


# ------------------------------------------------------------ execution paths

def _tool_only(plan, usage) -> str:
    usage.tool_calls.append({"tool": plan.tool, "args": plan.args})
    return format_tool_answer(plan.tool, plan.args, call_tool(plan.tool, plan.args))


def _small_llm(query, usage, mock) -> str:
    return llm.chat(llm.SMALL_MODEL, SMALL_SYSTEM, query, usage, mock)


def _tool_llm(query, usage, mock, model=None) -> str:
    """Tool-augmented LLM. Default Opus (FinAgent's route 3); small_tool_llm passes Haiku."""
    system = TOOL_SYSTEM.format(dataset=_dataset_note())
    return llm.chat_with_tools(model or llm.LARGE_MODEL, system, query, TOOL_SPECS, call_tool, usage, mock)


# ------------------------------------------------------------------- systems

def run(system: str, query: str, mock: bool | None = None) -> RunResult:
    usage = llm.LLMUsage()
    t0 = time.perf_counter()
    route_name, reason, error, answer = system, "", None, ""
    try:
        if system in ("finagent", "finagent_v2"):
            tool_model = llm.SMALL_MODEL if system == "finagent_v2" else llm.LARGE_MODEL
            d = route(query)
            route_name, reason = d.route, d.reason
            if d.route == "tool_only":
                try:
                    answer = _tool_only(d.plan, usage)
                except Exception as e:  # e.g. date outside dataset -> escalate
                    route_name, reason = "tool_llm", f"escalated: tool_only failed ({e})"
                    answer = _tool_llm(query, usage, mock, model=tool_model)
            elif d.route == "small_llm":
                answer = _small_llm(query, usage, mock)
            else:
                answer = _tool_llm(query, usage, mock, model=tool_model)
        elif system == "large_only":
            answer = llm.chat(llm.LARGE_MODEL, NO_TOOL_SYSTEM, query, usage, mock)
        elif system == "small_only":
            answer = llm.chat(llm.SMALL_MODEL, NO_TOOL_SYSTEM, query, usage, mock)
        elif system == "tool_llm_only":
            answer = _tool_llm(query, usage, mock)
        elif system == "small_tool_llm":
            answer = _tool_llm(query, usage, mock, model=llm.SMALL_MODEL)
        elif system == "web_llm_only":
            answer = llm.chat_with_web(llm.LARGE_MODEL, WEB_SYSTEM, query, usage, mock)
        else:
            raise ValueError(f"unknown system {system!r}; choose from {SYSTEMS}")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - t0
    return RunResult(system, query, answer, route_name, reason, round(latency, 4),
                     usage.llm_calls, usage.input_tokens, usage.output_tokens,
                     round(usage.cost, 6), usage.models, usage.tool_calls, error,
                     web_searches=usage.web_searches)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was the annualized volatility of TSLA in 2023?"
    r = run("finagent", q)
    print(f"route: {r.route}  ({r.route_reason})")
    print(f"answer: {r.answer}")
    print(f"latency {r.latency_s:.3f}s | LLM calls {r.llm_calls} | cost ${r.cost_usd:.5f}")
    if r.error:
        print("error:", r.error)
