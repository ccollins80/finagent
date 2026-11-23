"""LLM-as-judge grading for the rubric-only interpretation items.

    python judge.py results/20261122-103700            # judge every system in the run
    python judge.py results/20261122-103700 --dry-run  # show what would be judged, no API calls

Judge model: Claude Sonnet 5.5 -- deliberately a different model from the ones being graded
(Haiku 5.5 and Opus 5.5). It sees the question, the key fact from ground truth and the rubric,
and returns a structured pass/fail per criterion. An answer passes only if every criterion
passes. Verdicts are cached in each record's "judge" field, so re-running only judges new
answers; rescore.py keeps them. Cost: roughly $0.005 per judged answer.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rescore
from run_eval import QUERIES

JUDGE_MODEL = "claude-sonnet-5-5"

SYSTEM = (
    "You grade answers to financial-analysis questions against a rubric. Judge only what the "
    "answer actually says. A criterion passes if the answer clearly satisfies it, even if worded "
    "differently; it fails if the answer contradicts it, omits it, or is too vague to tell. "
    "Do not reward length or hedging."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["criterion", "passed", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["criteria"],
    "additionalProperties": False,
}


def build_prompt(item: dict, answer: str) -> str:
    rubric = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(item["rubric"]))
    return (f"QUESTION:\n{item['query']}\n\n"
            f"KEY FACT (from ground truth): {json.dumps(item['ground_truth'])}\n\n"
            f"RUBRIC (grade each criterion, in order):\n{rubric}\n\n"
            f"ANSWER TO GRADE:\n{answer}")


def judge_one(client, item: dict, answer: str) -> dict:
    resp = client.beta.messages.create(
        model=JUDGE_MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(item, answer)}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if Sonnet 5.5 declines, the API retries on a fallback model
    )
    if resp.stop_reason == "refusal":
        return {"pass": None, "error": "judge refused", "model": resp.model}
    text = next(b.text for b in resp.content if b.type == "text")
    crit = json.loads(text)["criteria"]
    return {"pass": bool(crit) and len(crit) == len(item["rubric"]) and all(c["passed"] for c in crit),
            "criteria": crit, "model": resp.model,
            "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rejudge", action="store_true", help="ignore cached verdicts")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    gt = {json.loads(l)["id"]: json.loads(l) for l in QUERIES.open(encoding="utf-8")}
    jobs = []  # (file, records, index)
    files = {}
    for f in sorted(args.run_dir.glob("*.jsonl")):
        records = [json.loads(l) for l in f.open(encoding="utf-8")]
        files[f] = records
        for i, r in enumerate(records):
            if gt[r["id"]]["answer_type"] == "rubric" and not r.get("error") \
                    and (args.rejudge or "judge" not in r):
                jobs.append((f, i))
    print(f"{len(jobs)} answers to judge with {JUDGE_MODEL} (~${len(jobs) * 0.005:.2f})")
    if args.dry_run:
        if jobs:
            f, i = jobs[0]
            r = files[f][i]
            print("\n--- example prompt ---\n" + build_prompt(gt[r["id"]], r["answer"]))
        return
    if not jobs:
        rescore.main(args.run_dir)
        return

    import anthropic
    client = anthropic.Anthropic()

    def work(job):
        f, i = job
        r = files[f][i]
        try:
            r["judge"] = judge_one(client, gt[r["id"]], r["answer"])
        except Exception as e:  # leave unjudged; re-run picks it up
            print(f"  {r['id']} ({f.stem}): {type(e).__name__}: {e}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, jobs))
    for f, records in files.items():
        f.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    judged = [files[f][i]["judge"] for f, i in jobs if "judge" in files[f][i]]
    print(f"judged {len(judged)}/{len(jobs)}; passed {sum(bool(j.get('pass')) for j in judged)}\n")
    rescore.main(args.run_dir)


if __name__ == "__main__":
    main()
