"""Offline self-check: exercises every FinAgent component without an API key or network.

    python selfcheck.py

Prints PASS/FAIL per check and exits non-zero if anything fails. Covers:
  data      cached prices load; known 2023 returns match published figures
  tools     every tool runs; conventions hold (drawdown <= 0, vol > 0, |corr| <= 1)
  benchmark regenerating with the same seed reproduces queries.jsonl exactly
  parser    all 80 quantitative questions map to their exact gold tool call; no false parses
  router    benchmark routes match expected routes; held-out set has no under-routing
  scorer    every gold answer passes; wrong numbers / wrong sign / wrong ticker fail
  agent     FinAgent and all 3 baselines run end to end in mock mode
  results   re-scoring the saved full run reproduces its saved correctness exactly
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = {"failed": 0, "passed": 0}


def check(name: str, ok: bool, detail: str = ""):
    RESULTS["passed" if ok else "failed"] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def load(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]


def main():
    from finagent import tools as T
    from finagent.data import load_prices
    from finagent.parser import parse_query
    from finagent.router import ROUTE_COST_RANK, route
    from finagent.scoring import score

    items = load(ROOT / "benchmark" / "queries.jsonl")

    print("data")
    p = load_prices()
    check("price cache loads", p.shape[1] == 26 and len(p) > 1200, f"{p.shape[1]} tickers x {len(p)} days")
    aapl, nvda = T.total_return("AAPL", "2023-01-01", "2023-12-31"), T.total_return("NVDA", "2023-01-01", "2023-12-31")
    check("AAPL 2023 return ~49% (published)", abs(aapl - 0.49) < 0.02, f"{aapl:.1%}")
    check("NVDA 2023 return ~239% (published)", abs(nvda - 2.39) < 0.05, f"{nvda:.1%}")

    print("tools")
    s, e = "2022-01-01", "2022-12-31"
    vals = {
        "annualized_volatility": T.annualized_volatility("TSLA", s, e),
        "max_drawdown": T.max_drawdown("META", s, e),
        "correlation": T.correlation("KO", "PEP", s, e),
        "beta": T.beta("NVDA", s, e),
        "sharpe_ratio": T.sharpe_ratio("XOM", s, e),
        "annualized_return": T.annualized_return("MSFT", s, e),
        "moving_average": T.moving_average("AAPL", 50, "2022-12-30"),
        "price_on": T.price_on("AAPL", "2022-12-30"),
    }
    check("every tool returns a number", all(isinstance(v, float) for v in vals.values()))
    check("volatility > 0, drawdown <= 0, |corr| <= 1",
          vals["annualized_volatility"] > 0 and vals["max_drawdown"] <= 0 and abs(vals["correlation"]) <= 1)
    ranked = T.rank_by_metric(["AAPL", "MSFT", "NVDA"], "total_return", s, e)
    check("rank_by_metric sorts descending", ranked[0][1] >= ranked[1][1] >= ranked[2][1])
    check("TOOL_SPECS cover every tool", {t["name"] for t in T.TOOL_SPECS} == set(T.TOOLS))

    print("benchmark")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "q.jsonl"
        subprocess.run([sys.executable, "-m", "benchmark.generate", "--out", str(out)], cwd=ROOT,
                       check=True, capture_output=True)
        check("regeneration is reproducible (same seed -> same 160 questions)",
              out.read_text(encoding="utf-8") == (ROOT / "benchmark" / "queries.jsonl").read_text(encoding="utf-8"))
    cats = {c: sum(i["category"] == c for i in items) for c in ("quantitative", "multi_step", "interpretation", "mixed")}
    check("160 questions in 4 categories", len(items) == 160, str(cats))

    print("parser")
    quant = [i for i in items if i["category"] == "quantitative"]
    exact = sum(1 for i in quant if (pl := parse_query(i["query"])) and
                pl.tool == i["gold_calls"][0]["tool"] and pl.args == i["gold_calls"][0]["args"])
    false = sum(1 for i in items if i["category"] != "quantitative" and parse_query(i["query"]))
    check("quantitative questions parsed to exact gold call", exact == len(quant), f"{exact}/{len(quant)}")
    check("no false parses on other categories", false == 0, f"{false} false")

    print("router")
    agree = sum(route(i["query"]).route == i["expected_route"] for i in items)
    check("benchmark routes match expected", agree == len(items), f"{agree}/{len(items)}")
    held = load(ROOT / "benchmark" / "heldout_router.jsonl")
    under = sum(ROUTE_COST_RANK[route(h["query"]).route] < ROUTE_COST_RANK[h["expected_route"]] for h in held)
    exact_h = sum(route(h["query"]).route == h["expected_route"] for h in held)
    check("held-out: no under-routing (never too cheap to answer)", under == 0,
          f"{exact_h}/{len(held)} exact, {under} under-routed")

    print("scorer")
    fails = 0
    for it in items:
        gt, t = it["ground_truth"], it["answer_type"]
        if t == "number":
            txt = f"It was {gt * 100:.2f}%."
        elif t == "ticker":
            txt = f"{gt} was higher."
        elif t == "ticker+number":
            txt = f"{gt['ticker']}, with {gt['value']:.3f}."
        elif t == "numbers+rubric":
            txt = " and ".join(f"{v * 100:.2f}%" for v in gt.values()) + "."
        else:
            continue
        fails += not score(it, txt)
    check("every gold answer scores correct", fails == 0, f"{fails} failures")
    q = next(i for i in items if i["answer_type"] == "number" and i["gold_calls"][0]["tool"] == "total_return")
    check("wrong number scores incorrect", score(q, f"It was {(q['ground_truth'] + 0.2) * 100:.2f}%.") is False)
    sp = next(i for i in items if "percentage points" in i["query"] and "drawdown" not in i["query"])
    check("wrong sign scores incorrect", score(sp, f"{-sp['ground_truth'] * 100:.2f} percentage points.") is False)
    tk = next(i for i in items if i["answer_type"] == "ticker")
    other = next(c["args"]["ticker"] for c in tk["gold_calls"] if c["args"]["ticker"] != tk["ground_truth"])
    check("wrong ticker scores incorrect", score(tk, f"{other} was higher.") is False)
    check("lucky number in a bullet list does not count",
          score(q, f"Roughly 999%.\n- maybe {q['ground_truth'] * 100:.2f}%") is False)

    print("agent (mock mode, no API calls)")
    from finagent.agent import SYSTEMS, run
    r = run("finagent", "What was the annualized volatility of TSLA in 2023?", mock=True)
    check("tool-only route answers with zero LLM calls",
          r.route == "tool_only" and r.llm_calls == 0 and "54.05%" in r.answer, r.answer)
    for system in SYSTEMS:
        res = run(system, "Among AAPL, MSFT and NVDA, which had the highest Sharpe ratio in 2024?", mock=True)
        check(f"{system} runs end to end", res.error is None and res.answer != "", f"route {res.route}")

    print("results")
    run_dir = ROOT / "results" / "20261122-103700"
    if run_dir.exists():
        gt = {i["id"]: i for i in items}
        mismatch = 0
        for f in run_dir.glob("*.jsonl"):
            for rec in load(f):
                new = None if rec["error"] else score(gt[rec["id"]], rec["answer"])
                if new is None and rec.get("judge", {}).get("pass") is not None:
                    new = rec["judge"]["pass"]
                mismatch += new != rec["correct"]
        check("saved full run re-scores identically", mismatch == 0, f"{mismatch} differences")
    else:
        print("  SKIP  saved full run not found")

    print(f"\n{RESULTS['passed']} passed, {RESULTS['failed']} failed")
    sys.exit(1 if RESULTS["failed"] else 0)


if __name__ == "__main__":
    main()
