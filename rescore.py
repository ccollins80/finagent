"""Re-score a saved run with the current scorer and benchmark (no API calls, no cost).

    python rescore.py results/20261122-103700

Rewrites each <system>.jsonl's `correct` field plus summary.csv / summary.md in place.
Use after changing finagent/scoring.py or fixing benchmark ground truth.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

from finagent.scoring import score
from run_eval import QUERIES, summarise, to_markdown

ORDER = ("finagent", "finagent_v2", "tool_llm_only", "small_tool_llm", "web_llm_only", "large_only", "small_only",
         "llama2_base", "fingpt", "fingpt_qa", "finrobot")


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test (binomial on the discordant pairs)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_tests(by_system: dict[str, list[dict]], ref: str = "finagent") -> str:
    """FinAgent vs each other system on the SAME questions (both graded).
    Discordant pairs = questions exactly one of the two got right."""
    if ref not in by_system:
        return ""
    ref_ok = {r["id"]: r["correct"] for r in by_system[ref] if r["correct"] is not None}
    lines = ["", "Paired comparison vs FinAgent (exact McNemar test, same questions):", "",
             "| system | paired n | FinAgent acc | system acc | only FinAgent right | only system right | p-value |",
             "|---|---|---|---|---|---|---|"]
    for name, recs in by_system.items():
        if name == ref:
            continue
        pairs = [(ref_ok[r["id"]], r["correct"]) for r in recs if r["correct"] is not None and r["id"] in ref_ok]
        if not pairs:
            continue
        a_only = sum(a and not b for a, b in pairs)
        b_only = sum(b and not a for a, b in pairs)
        p = mcnemar_exact(a_only, b_only)
        p_txt = "< 0.0001" if p < 1e-4 else f"{p:.4f}"
        lines.append(f"| {name} | {len(pairs)} | {sum(a for a, _ in pairs) / len(pairs):.1%} | "
                     f"{sum(b for _, b in pairs) / len(pairs):.1%} | {a_only} | {b_only} | {p_txt} |")
    lines.append("")
    lines.append("p < 0.05: the accuracy difference is unlikely to be chance. p = 1 with 0/0 discordant "
                 "pairs means the two systems got exactly the same questions right.")
    return "\n".join(lines)


def main(run_dir: Path):
    gt = {json.loads(l)["id"]: json.loads(l) for l in QUERIES.open(encoding="utf-8")}
    files = sorted(run_dir.glob("*.jsonl"), key=lambda p: ORDER.index(p.stem) if p.stem in ORDER else 99)
    rows = []
    by_system = {}
    for f in files:
        records = [json.loads(l) for l in f.open(encoding="utf-8")]
        by_system[f.stem] = records
        for r in records:
            r["correct"] = None if r["error"] else score(gt[r["id"]], r["answer"])
            if r["correct"] is None and r.get("judge", {}).get("pass") is not None:
                r["correct"] = r["judge"]["pass"]  # rubric item graded by judge.py
        f.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        rows.append(summarise(f.stem, records))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})
    md = to_markdown(rows, mock=run_dir.name.endswith("-mock")) + "\n" + paired_tests(by_system)
    (run_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
