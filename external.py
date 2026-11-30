"""Bring external baselines (FinGPT, FinRobot) into the same comparison table.

1) Export the shared subset (stratified, same for every external system):
       python external.py export --n 40
   -> benchmark/external_subset.jsonl  (upload this to Colab / FinRobot runner)

2) Each external runner writes answers as JSONL, one line per query:
       {"id": "quan-003", "answer": "...", "latency_s": 3.2,
        "input_tokens": 120, "output_tokens": 85, "cost_usd": 0.0012}   # tokens/cost optional

3) Import and compare against FinAgent + baselines on exactly the same questions:
       python external.py import --from-run results/20261122-103700 \
           --add fingpt=fingpt_answers.jsonl --add finrobot=finrobot_answers.jsonl \
           --gpu-hourly fingpt=0.35
   -> results/external-<timestamp>/  (then optionally: python judge.py <that dir>)

Cost for a self-hosted model (FinGPT) has no per-token price, so it is estimated as
latency x GPU hourly rate (--gpu-hourly, an ASSUMPTION you state in the report; ~$0.35/h is
a typical on-demand T4 price).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rescore
from run_eval import CATEGORIES, ROOT, load_items

SUBSET = ROOT / "benchmark" / "external_subset.jsonl"


def export(n: int, seed: int):
    items = load_items(CATEGORIES, n, seed)
    with SUBSET.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "category": it["category"], "query": it["query"]}) + "\n")
    counts = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
    print(f"Wrote {len(items)} queries to {SUBSET}: {counts}")


def import_(from_run: Path, adds: list[str], gpu_hourly: list[str]):
    subset = {json.loads(l)["id"]: json.loads(l) for l in SUBSET.open(encoding="utf-8")}
    gt = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "benchmark" / "queries.jsonl").open(encoding="utf-8")}
    rates = dict(kv.split("=") for kv in gpu_hourly)
    out = ROOT / "results" / f"external-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)

    # internal systems, restricted to the same subset (keeps their judge verdicts if any)
    for f in sorted(from_run.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.open(encoding="utf-8")]
        recs = [r for r in recs if r["id"] in subset]
        (out / f.name).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

    for spec in adds:
        name, path = spec.split("=", 1)
        answers = {json.loads(l)["id"]: json.loads(l) for l in Path(path).open(encoding="utf-8")}
        missing = set(subset) - set(answers)
        if missing:  # e.g. a runner given --every 4: those questions simply weren't asked
            print(f"  NOTE {name}: answered {len(subset) - len(missing)} of {len(subset)} subset questions; "
                  f"only those are included (paired tests use the overlap)")
        recs = []
        for qid in subset:
            if qid not in answers:
                continue
            a = answers[qid]
            lat = float(a.get("latency_s", 0.0))
            cost = a.get("cost_usd")
            if cost is None and name in rates:
                cost = lat / 3600 * float(rates[name])
            it = gt[qid]
            recs.append({
                "system": name, "query": it["query"], "answer": a.get("answer", ""),
                "route": name, "route_reason": "", "latency_s": lat,
                "llm_calls": a.get("llm_calls", 1 if a else 0),
                "input_tokens": a.get("input_tokens", 0), "output_tokens": a.get("output_tokens", 0),
                "cost_usd": float(cost or 0.0), "models": [a.get("model", name)], "tool_calls": [],
                "error": a.get("error"),  # a runner-side failure (e.g. API error) is excluded, not graded wrong
                "id": qid, "category": it["category"],
                "answer_type": it["answer_type"], "expected_route": it["expected_route"],
                "correct": None,
            })
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    # record which questions were used (.json, not .jsonl: *.jsonl in a run dir = one system)
    (out / "subset.json").write_text(json.dumps(list(subset), indent=0), encoding="utf-8")
    print(f"Imported into {out}\n")
    rescore.main(out)
    print(f"\nNext (optional, grades interpretation answers): python judge.py {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--seed", type=int, default=6220)
    i = sub.add_parser("import")
    i.add_argument("--from-run", type=Path, required=True, help="internal results dir to compare against")
    i.add_argument("--add", action="append", required=True, metavar="NAME=answers.jsonl")
    i.add_argument("--gpu-hourly", action="append", default=[], metavar="NAME=USD_PER_HOUR")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.n, a.seed)
    else:
        import_(a.from_run, a.add, a.gpu_hourly)


if __name__ == "__main__":
    main()
