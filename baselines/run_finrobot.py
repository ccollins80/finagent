"""FinRobot baseline runner (FinRobot V0 = the AutoGen-based `pip install finrobot` package).

Runs FinRobot's own "Market_Analyst" agent, with its own data tools and its default settings,
on the shared subset and writes finrobot_answers.jsonl for `python external.py import ...`.

SETUP (separate environment: FinRobot needs Python 3.10/3.11, FinAgent's venv is 3.13)
    conda create -n finrobot python=3.11 -y
    conda activate finrobot
    pip install -U finrobot
    # in the folder you run from, create two files:
    #   OAI_CONFIG_LIST   [{"model": "gpt-4o", "api_key": "<your OpenAI key>"}]
    #   config_api_keys   {"FINNHUB_API_KEY": "placeholder"}   (yfinance price tools need no key)

RUN
    python baselines\\run_finrobot.py --subset benchmark\\external_subset.jsonl --model gpt-4o
    python baselines\\run_finrobot.py ... --limit 3      # try 3 questions first

NOTES
  * FinRobot's default AssistantAgent setup lets the model write Python that runs LOCALLY
    (work_dir ./coding, no Docker). That is FinRobot's normal behaviour and is kept so the
    baseline is faithful; pass --no-code to disable it (FinRobot then relies on tools only).
  * Cost comes from AutoGen's ChatResult.cost. AutoGen prices only models it knows; if it
    reports 0, pass --price-in/--price-out (USD per 1M tokens) to compute it from tokens.
  * Unverified against a live install by the FinAgent author: if an attribute name differs in
    your FinRobot version, the error message says which one.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

INSTRUCTION = ("Answer the following question using your tools and data. Lead with the direct "
               "answer: give one specific number (percentages with two decimals) or the ticker, "
               "then a brief explanation if the question asks for one.\n\nQuestion: ")


def _usage_from_cost(cost) -> tuple[float, int, int]:
    """Parse AutoGen 0.2 ChatResult.cost -> (usd, prompt_tokens, completion_tokens)."""
    usd = p = c = 0
    if not isinstance(cost, dict):
        return 0.0, 0, 0
    block = cost.get("usage_including_cached_inference") or cost.get("usage_excluding_cached_inference") or {}
    usd = float(block.get("total_cost", 0) or 0)
    for k, v in block.items():
        if isinstance(v, dict):
            p += int(v.get("prompt_tokens", 0) or 0)
            c += int(v.get("completion_tokens", 0) or 0)
    return usd, p, c


def _final_answer(chat_result) -> str:
    """Last non-empty assistant message, with AutoGen's TERMINATE marker stripped."""
    for msg in reversed(getattr(chat_result, "chat_history", []) or []):
        text = (msg.get("content") or "").replace("TERMINATE", "").strip()
        if text and msg.get("name") != "User_Proxy" and msg.get("role") != "user":
            return text
    return (getattr(chat_result, "summary", "") or "").replace("TERMINATE", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("finrobot_answers.jsonl"))
    ap.add_argument("--model", default="gpt-4o", help="must match a model in OAI_CONFIG_LIST")
    ap.add_argument("--agent", default="Market_Analyst", help="FinRobot library agent")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-code", action="store_true", help="disable local code execution")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    args = ap.parse_args()

    import autogen
    from finrobot.agents.workflow import SingleAssistant
    from finrobot.utils import register_keys_from_json

    register_keys_from_json("config_api_keys")
    llm_config = {
        "config_list": autogen.config_list_from_json("OAI_CONFIG_LIST", filter_dict={"model": [args.model]}),
        "timeout": 120,
        "temperature": 0,
    }
    code_cfg = False if args.no_code else {"work_dir": "coding", "use_docker": False}

    questions = [json.loads(l) for l in args.subset.open(encoding="utf-8")]
    if args.limit:
        questions = questions[: args.limit]
    done = set()
    if args.out.exists():  # resume: skip questions already answered
        done = {json.loads(l)["id"] for l in args.out.open(encoding="utf-8")}

    with args.out.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            # fresh agent per question so no conversation state leaks between questions
            agent = SingleAssistant(args.agent, llm_config, human_input_mode="NEVER",
                                    max_consecutive_auto_reply=10, code_execution_config=code_cfg)
            try:
                proxy, assistant = agent.user_proxy, agent.assistant
            except AttributeError as e:
                raise SystemExit(f"SingleAssistant has no {e.name!r}; available: {sorted(vars(agent))}")
            t0 = time.perf_counter()
            error = None
            try:
                res = proxy.initiate_chat(assistant, message=INSTRUCTION + q["query"], cache=None)
                answer = _final_answer(res)
                usd, p_tok, c_tok = _usage_from_cost(getattr(res, "cost", None))
            except Exception as e:  # record and continue
                answer, usd, p_tok, c_tok, error = "", 0.0, 0, 0, f"{type(e).__name__}: {e}"
            latency = time.perf_counter() - t0
            if usd == 0 and args.price_in is not None and args.price_out is not None:
                usd = (p_tok * args.price_in + c_tok * args.price_out) / 1e6
            rec = {"id": q["id"], "answer": answer, "latency_s": round(latency, 3),
                   "input_tokens": p_tok, "output_tokens": c_tok, "cost_usd": round(usd, 6),
                   "model": f"FinRobot {args.agent} ({args.model})"}
            if error:
                rec["error"] = error
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{i:>2}/{len(questions)} {q['id']} ${usd:.4f} {latency:5.1f}s  {answer[:80]!r}"
                  + (f"  ERROR {error}" if error else ""))


if __name__ == "__main__":
    main()
