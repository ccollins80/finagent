"""Router accuracy on HELD-OUT, hand-written queries (not generated from benchmark templates).

    python test_router.py

expected_route = the cheapest route that can answer correctly (author's judgment).
Reports exact agreement plus the direction of each miss:
  over-routed  -> sent to a pricier route than needed (costs money, answer still fine)
  under-routed -> sent to a cheaper route than needed (risks a wrong answer)
No API calls.
"""
import json
from pathlib import Path

from finagent.router import ROUTE_COST_RANK, route

items = [json.loads(l) for l in (Path(__file__).parent / "benchmark" / "heldout_router.jsonl").open(encoding="utf-8")]
ok = over = under = 0
for it in items:
    d = route(it["query"])
    exp, got = it["expected_route"], d.route
    if got == exp:
        ok += 1
        mark = "ok   "
    elif ROUTE_COST_RANK[got] > ROUTE_COST_RANK[exp]:
        over += 1
        mark = "OVER "
    else:
        under += 1
        mark = "UNDER"
    print(f"{mark} expected {exp:<9} got {got:<9} | {it['query']}  ({d.reason})")
n = len(items)
print(f"\nHeld-out router accuracy: {ok}/{n} = {ok / n:.0%}  | over-routed {over}  | under-routed {under}")
