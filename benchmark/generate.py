"""Generate the FinAgent benchmark from templates, with ground truth computed by finagent.tools.

    python -m benchmark.generate                 # writes benchmark/queries.jsonl
    python -m benchmark.generate --n-quant 100   # change category sizes

Every item records:
  id, category, query, answer_type, ground_truth, tolerance,
  gold_calls     -- the tool calls that produce the ground truth (useful for failure analysis)
  expected_route -- the cheapest route that should answer it (useful for router accuracy)

Categories (from the proposal):
  quantitative   one metric, one ticker, exact numeric answer         -> tool_only
  multi_step     several calls + comparison/ranking                   -> tool_llm
  interpretation stats are given in the prompt; explain/compare them  -> small_llm
  mixed          compute something AND reason about it qualitatively  -> tool_llm
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from finagent import tools as T
from finagent.periods import PERIODS

OUT = Path(__file__).resolve().parent / "queries.jsonl"

METRIC_PHRASES = {
    "total_return": ["What was the total return of {t} {p}?",
                     "How much did {t} gain or lose {p}?"],
    "annualized_return": ["What was the annualized return (CAGR) of {t} {p}?"],
    "annualized_volatility": ["What was the annualized volatility of {t} {p}?",
                              "Calculate the annualized volatility of {t}'s daily returns {p}."],
    "sharpe_ratio": ["What was the Sharpe ratio of {t} {p}, assuming a 0% risk-free rate?"],
    "max_drawdown": ["What was the maximum drawdown of {t} {p}?",
                     "What was {t}'s largest peak-to-trough decline {p}?"],
    "beta": ["What was the beta of {t} relative to SPY {p}?"],
}
METRIC_NAMES = {
    "total_return": "total return", "annualized_return": "annualized return",
    "annualized_volatility": "annualized volatility", "sharpe_ratio": "Sharpe ratio",
    "max_drawdown": "maximum drawdown", "beta": "beta",
}
# Fractions (returns, vol, drawdown) vs plain ratios (Sharpe, beta, correlation).
FRACTION_METRICS = {"total_return", "annualized_return", "annualized_volatility", "max_drawdown"}


def tol_for(metric: str) -> dict:
    """Generous enough to forgive rounding in the answer text, tight enough to catch guesses."""
    if metric in FRACTION_METRICS:
        return {"abs": 0.005, "rel": 0.02}   # 0.5 percentage points or 2%
    return {"abs": 0.02, "rel": 0.03}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


class Gen:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.tickers = T.available_tickers()
        self.items: list[dict] = []

    def add(self, category, query, answer_type, truth, gold_calls, route, tolerance=None, rubric=None):
        item = {
            "id": f"{category[:4]}-{sum(i['category'] == category for i in self.items) + 1:03d}",
            "category": category, "query": query, "answer_type": answer_type,
            "ground_truth": truth, "tolerance": tolerance, "gold_calls": gold_calls,
            "expected_route": route,
        }
        if rubric:
            item["rubric"] = rubric
        self.items.append(item)

    def pick(self, k=1):
        return self.rng.sample(self.tickers, k)

    def period(self):
        label = self.rng.choice(list(PERIODS))
        return label, *PERIODS[label]

    # ------------------------------------------------------------ quantitative
    def quantitative(self, n: int):
        seen = set()
        while sum(i["category"] == "quantitative" for i in self.items) < n:
            metric = self.rng.choice(list(METRIC_PHRASES))
            (t,), (label, s, e) = self.pick(), self.period()
            if (metric, t, label) in seen:
                continue
            seen.add((metric, t, label))
            q = self.rng.choice(METRIC_PHRASES[metric]).format(t=t, p=label)
            val = T.METRICS[metric](t, s, e)
            self.add("quantitative", q, "number", round(val, 6),
                     [{"tool": metric, "args": {"ticker": t, "start": s, "end": e}}],
                     "tool_only", tol_for(metric))

        # a few correlation / moving-average questions so every tool is exercised
        for _ in range(max(2, n // 10)):
            a, b = self.pick(2)
            label, s, e = self.period()
            val = T.correlation(a, b, s, e)
            self.add("quantitative", f"What was the correlation of daily returns between {a} and {b} {label}?",
                     "number", round(val, 6),
                     [{"tool": "correlation", "args": {"ticker_a": a, "ticker_b": b, "start": s, "end": e}}],
                     "tool_only", tol_for("correlation"))
        for _ in range(max(2, n // 20)):
            (t,) = self.pick()
            w = self.rng.choice([20, 50, 200])
            d = self.rng.choice(["2022-06-30", "2023-12-29", "2024-09-30", "2025-06-30"])
            val = T.moving_average(t, w, d)
            self.add("quantitative", f"What was {t}'s {w}-day simple moving average price as of {d}?",
                     "number", round(val, 4),
                     [{"tool": "moving_average", "args": {"ticker": t, "window": w, "as_of": d}}],
                     "tool_only", {"abs": 0.5, "rel": 0.01})

    # -------------------------------------------------------------- multi-step
    def multi_step(self, n: int):
        kinds = ["compare_two", "rank_best", "rank_worst", "spread", "risk_adjusted"]
        for i in range(n):
            kind = kinds[i % len(kinds)]
            label, s, e = self.period()
            metric = self.rng.choice(list(T.METRICS))
            name = METRIC_NAMES[metric]

            # Drawdowns are stored as negative fractions, so "higher" is ambiguous. For drawdown
            # questions we always talk about the SIZE of the decline ("larger" = deeper fall).
            if kind == "compare_two":
                a, b = self.pick(2)
                va, vb = T.METRICS[metric](a, s, e), T.METRICS[metric](b, s, e)
                if metric == "max_drawdown":
                    winner = a if va < vb else b  # more negative = larger decline
                    q = f"Which had the larger maximum drawdown (deeper peak-to-trough decline) {label}: {a} or {b}?"
                else:
                    winner = a if va > vb else b
                    q = f"Which had the higher {name} {label}: {a} or {b}?"
                self.add("multi_step", q, "ticker", winner,
                         [_call(metric, a, s, e), _call(metric, b, s, e)], "tool_llm")

            elif kind in ("rank_best", "rank_worst"):
                group = self.pick(self.rng.choice([3, 4, 5]))
                if metric == "max_drawdown":
                    # rank_best -> largest decline (most negative first); rank_worst -> smallest
                    ranked = T.rank_by_metric(group, metric, s, e, descending=(kind == "rank_worst"))
                    word = "largest" if kind == "rank_best" else "smallest"
                    q = (f"Among {', '.join(group)}, which stock had the {word} maximum drawdown "
                         f"(peak-to-trough decline) {label}?")
                else:
                    ranked = T.rank_by_metric(group, metric, s, e, descending=(kind == "rank_best"))
                    word = "highest" if kind == "rank_best" else "lowest"
                    q = f"Among {', '.join(group)}, which stock had the {word} {name} {label}?"
                self.add("multi_step", q, "ticker", ranked[0][0],
                         [_call(metric, t, s, e) for t in group], "tool_llm")

            elif kind == "spread":
                a, b = self.pick(2)
                m = self.rng.choice(sorted(FRACTION_METRICS))
                va, vb = T.METRICS[m](a, s, e), T.METRICS[m](b, s, e)
                if m == "max_drawdown":
                    diff = abs(va) - abs(vb)  # positive = a fell further than b
                    q = (f"By how many percentage points was {a}'s maximum drawdown deeper than {b}'s {label}? "
                         f"(Give a negative number if {a}'s decline was smaller.)")
                else:
                    diff = va - vb
                    q = (f"By how many percentage points did {a}'s {METRIC_NAMES[m]} exceed {b}'s {label}? "
                         f"(Give a negative number if it was lower.)")
                self.add("multi_step", q, "number", round(diff, 6),
                         [_call(m, a, s, e), _call(m, b, s, e)], "tool_llm", tol_for(m))

            else:  # risk_adjusted: return per unit of volatility, ranked
                group = self.pick(3)
                ranked = T.rank_by_metric(group, "sharpe_ratio", s, e)
                self.add("multi_step",
                         f"Of {', '.join(group)}, which delivered the best risk-adjusted return {label}, "
                         f"measured by Sharpe ratio, and what was that Sharpe ratio?",
                         "ticker+number", {"ticker": ranked[0][0], "value": round(ranked[0][1], 6)},
                         [_call("sharpe_ratio", t, s, e) for t in group], "tool_llm", tol_for("sharpe_ratio"))

    # ---------------------------------------------------------- interpretation
    def interpretation(self, n: int):
        for i in range(n):
            label, s, e = self.period()
            a, b = self.pick(2)
            kind = i % 4
            if kind == 0:
                va, vb = T.annualized_volatility(a, s, e), T.annualized_volatility(b, s, e)
                riskier = a if va > vb else b
                q = (f"{label.capitalize()}, {a} had annualized volatility of {pct(va)} and {b} had {pct(vb)}. "
                     f"Which was the riskier holding, and what does that difference imply for position sizing?")
                rubric = [f"Identifies {riskier} as riskier/more volatile",
                          "Explains that higher volatility warrants a smaller position for the same risk budget"]
                truth = {"key_ticker": riskier}
            elif kind == 1:
                sa, sb = T.sharpe_ratio(a, s, e), T.sharpe_ratio(b, s, e)
                ra, rb = T.total_return(a, s, e), T.total_return(b, s, e)
                better = a if sa > sb else b
                q = (f"{label.capitalize()}, {a} returned {pct(ra)} with a Sharpe ratio of {sa:.2f}, while {b} "
                     f"returned {pct(rb)} with a Sharpe ratio of {sb:.2f}. Which had better risk-adjusted "
                     f"performance, and why can that differ from which had the higher raw return?")
                rubric = [f"Identifies {better} as better risk-adjusted",
                          "Explains Sharpe normalizes return by volatility"]
                truth = {"key_ticker": better}
            elif kind == 2:
                bt = T.beta(a, s, e)
                side = "more" if bt > 1 else "less"
                q = (f"{a} had a beta of {bt:.2f} versus SPY {label}. Explain what this means for how {a} "
                     f"tends to move relative to the market.")
                rubric = [f"States {a} was {side} sensitive to market moves than SPY (beta {'>' if bt > 1 else '<'} 1)",
                          f"Gives a concrete example, e.g. a 1% market move -> about {bt:.2f}% move in {a}"]
                truth = {"direction": side}
            else:
                c = T.correlation(a, b, s, e)
                level = "high" if c > 0.6 else "moderate" if c > 0.3 else "low"
                q = (f"The correlation of daily returns between {a} and {b} {label} was {c:.2f}. "
                     f"How much diversification benefit would holding both provide?")
                rubric = [f"Characterizes the correlation as {level}",
                          "Links lower correlation to greater diversification benefit"]
                truth = {"level": level}
            self.add("interpretation", q, "rubric", truth, [], "small_llm", rubric=rubric)

    # ------------------------------------------------------------------- mixed
    def mixed(self, n: int):
        for i in range(n):
            label, s, e = self.period()
            (t,) = self.pick()
            if i % 2 == 0:
                tr, dd = T.total_return(t, s, e), T.max_drawdown(t, s, e)
                q = (f"Calculate {t}'s total return and maximum drawdown {label}, then assess whether "
                     f"the return adequately compensated investors for the drawdown risk they bore.")
                truth = {"total_return": round(tr, 6), "max_drawdown": round(dd, 6)}
                calls = [_call("total_return", t, s, e), _call("max_drawdown", t, s, e)]
                rubric = ["Reports total return and max drawdown within tolerance",
                          "Compares return to drawdown magnitude (e.g. return/|drawdown|) and draws a reasoned conclusion"]
            else:
                vol, bt = T.annualized_volatility(t, s, e), T.beta(t, s, e)
                q = (f"Compute {t}'s annualized volatility and beta to SPY {label}. Is {t}'s risk mostly "
                     f"market-driven or company-specific? Explain your reasoning.")
                truth = {"annualized_volatility": round(vol, 6), "beta": round(bt, 6)}
                calls = [_call("annualized_volatility", t, s, e), _call("beta", t, s, e)]
                rubric = ["Reports volatility and beta within tolerance",
                          "Reasons about systematic vs idiosyncratic risk using beta relative to total volatility"]
            self.add("mixed", q, "numbers+rubric", truth, calls, "tool_llm",
                     tolerance=tol_for("annualized_volatility"), rubric=rubric)


def _call(metric: str, t: str, s: str, e: str) -> dict:
    return {"tool": metric, "args": {"ticker": t, "start": s, "end": e}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6220)
    ap.add_argument("--n-quant", type=int, default=70)
    ap.add_argument("--n-multi", type=int, default=40)
    ap.add_argument("--n-interp", type=int, default=24)
    ap.add_argument("--n-mixed", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    g = Gen(args.seed)
    g.quantitative(args.n_quant)
    g.multi_step(args.n_multi)
    g.interpretation(args.n_interp)
    g.mixed(args.n_mixed)

    with args.out.open("w", encoding="utf-8") as f:
        for item in g.items:
            f.write(json.dumps(item) + "\n")

    counts: dict[str, int] = {}
    for item in g.items:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"Wrote {len(g.items)} queries to {args.out}")
    for k, v in counts.items():
        print(f"  {k:<15}{v}")


if __name__ == "__main__":
    main()
