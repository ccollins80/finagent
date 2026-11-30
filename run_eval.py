"""Run FinAgent and the fixed baselines over the benchmark and summarise accuracy / latency / cost.

    python run_eval.py --mock                          # pipeline check, no API key, no cost
    python run_eval.py --sample 40                     # stratified 40-query subset, all systems
    python run_eval.py --systems finagent tool_llm_only
    python run_eval.py --categories quantitative multi_step

Outputs go to results/<timestamp>/:
    <system>.jsonl   one record per query (answer, route, latency, tokens, cost, correct)
    summary.csv      one row per system
    summary.md       the same table, ready to paste into slides/report

Accuracy covers auto-gradable items only; the 24 rubric-only interpretation items are
reported as "pending" until an LLM judge or manual grading is added.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from finagent.agent import DEFAULT_SYSTEMS, SYSTEMS, run
from finagent.router import ROUTE_COST_RANK
from finagent.scoring import score

ROOT = Path(__file__).resolve().parent
QUERIES = ROOT / "benchmark" / "queries.jsonl"
CATEGORIES = ("quantitative", "multi_step", "interpretation", "mixed")


def load_items(categories, sample, seed):
    items = [json.loads(l) for l in QUERIES.open(encoding="utf-8")]
    items = [i for i in items if i["category"] in categories]
    if sample and sample < len(items):  # stratified: keep category proportions
        rng = random.Random(seed)
        by_cat = defaultdict(list)
        for i in items:
            by_cat[i["category"]].append(i)
        picked = []
        for cat, group in by_cat.items():
            k = max(1, round(sample * len(group) / len(items)))
            picked += rng.sample(group, min(k, len(group)))
        items = picked
    return items


def evaluate(system, items, mock, workers):
    def one(item):
        r = run(system, item["query"], mock=mock).to_dict()
        r.update(id=item["id"], category=item["category"], answer_type=item["answer_type"],
                 expected_route=item["expected_route"])
        r["correct"] = None if r["error"] else score(item, r["answer"])
        return r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, items))


def summarise(system, records):
    graded = [r for r in records if r["correct"] is not None]
    acc = lambda rs: (sum(r["correct"] for r in rs) / len(rs)) if rs else None
    lat = [r["latency_s"] for r in records]
    row = {
        "system": system,
        "n": len(records),
        "graded": len(graded),
        "accuracy": acc(graded),
        **{f"acc_{c}": acc([r for r in graded if r["category"] == c]) for c in CATEGORIES},
        "rubric_pending": sum(r["answer_type"] == "rubric" and r["correct"] is None for r in records),
        "errors": sum(bool(r["error"]) for r in records),
        "mean_latency_s": statistics.mean(lat) if lat else None,
        "median_latency_s": statistics.median(lat) if lat else None,
        "total_cost_usd": sum(r["cost_usd"] for r in records),
        "cost_per_query_usd": sum(r["cost_usd"] for r in records) / max(1, len(records)),
        "mean_llm_calls": statistics.mean(r["llm_calls"] for r in records) if records else None,
    }
    if any(r.get("web_searches") for r in records):
        row["mean_web_searches"] = statistics.mean(r.get("web_searches", 0) for r in records)
    if system in ("finagent", "finagent_v2"):
        routes = Counter(r["route"] for r in records)
        row["routes"] = dict(routes)
        row["router_accuracy"] = sum(r["route"] == r["expected_route"] for r in records) / len(records)
        cheap = [r for r in graded if ROUTE_COST_RANK.get(r["route"], 9) < ROUTE_COST_RANK["tool_llm"]]
        row["cheap_route_share"] = sum(ROUTE_COST_RANK.get(r["route"], 9) < 2 for r in records) / len(records)
        row["cheap_route_accuracy"] = acc(cheap)  # "routing efficiency" in the proposal
    return row


def fmt(v, kind=""):
    if v is None:
        return "-"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "usd":
        return f"${v:.4f}"
    if kind == "s":
        return f"{v:.2f}s"
    return str(v)


def to_markdown(rows, mock):
    cols = [("system", ""), ("n", ""), ("accuracy", "pct"), ("acc_quantitative", "pct"),
            ("acc_multi_step", "pct"), ("acc_mixed", "pct"), ("acc_interpretation", "pct"),
            ("mean_latency_s", "s"),
            ("cost_per_query_usd", "usd"), ("total_cost_usd", "usd"), ("mean_llm_calls", "")]
    head = "| " + " | ".join(c for c, _ in cols) + " |"
    sep = "|" + "---|" * len(cols)
    lines = [head, sep]
    for r in rows:
        vals = []
        for c, k in cols:
            v = r.get(c)
            vals.append(fmt(round(v, 2) if (c == "mean_llm_calls" and v is not None) else v, k))
        lines.append("| " + " | ".join(vals) + " |")
    out = "\n".join(lines)
    fa = next((r for r in rows if r["system"] == "finagent"), None)
    if fa:
        out += (f"\n\nFinAgent routes: {fa['routes']} | router accuracy {fmt(fa['router_accuracy'], 'pct')}"
                f" | cheap-route share {fmt(fa['cheap_route_share'], 'pct')}"
                f" | cheap-route accuracy {fmt(fa['cheap_route_accuracy'], 'pct')}")
    if mock:
        out = "> MOCK RUN - pipeline check only. Numbers are not results.\n\n" + out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS), choices=SYSTEMS,
                    help="default: the 4 internal systems; add web_llm_only explicitly")
    ap.add_argument("--into", type=Path, default=None,
                    help="write into an existing results folder and re-summarise all its systems")
    ap.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    ap.add_argument("--sample", type=int, default=0, help="stratified subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=6220)
    ap.add_argument("--mock", action="store_true", help="no API calls; placeholder LLM answers")
    ap.add_argument("--workers", type=int, default=4, help="parallel queries per system")
    args = ap.parse_args()

    items = load_items(args.categories, args.sample, args.seed)
    if args.into:
        out_dir = args.into if args.into.is_absolute() else ROOT / args.into
        if not out_dir.is_dir():
            raise SystemExit(f"--into folder not found: {out_dir}")
        clash = [s for s in args.systems if (out_dir / f"{s}.jsonl").exists()]
        if clash:
            raise SystemExit(f"{out_dir.name} already has results for {clash}; refusing to overwrite")
    else:
        out_dir = ROOT / "results" / (time.strftime("%Y%m%d-%H%M%S") + ("-mock" if args.mock else ""))
        out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} queries x {len(args.systems)} systems -> {out_dir}"
          + ("  [MOCK]" if args.mock else "  [LIVE API - this costs money]"))

    rows = []
    for system in args.systems:
        t0 = time.perf_counter()
        records = evaluate(system, items, args.mock, args.workers)
        with (out_dir / f"{system}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        row = summarise(system, records)
        rows.append(row)
        print(f"  {system:<14} acc {fmt(row['accuracy'], 'pct'):>6}  "
              f"cost {fmt(row['total_cost_usd'], 'usd'):>9}  errors {row['errors']}  "
              f"({time.perf_counter() - t0:.0f}s)")

    if args.into:  # re-summarise every system in the folder, not just the ones run now
        import rescore
        print()
        rescore.main(out_dir)
        return

    import csv
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})
    md = to_markdown(rows, args.mock)
    (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
