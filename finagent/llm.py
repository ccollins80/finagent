"""Thin Claude client used by every LLM execution path, with per-call cost/latency accounting.

Models (swap in config.py-style constants below; everything else reads from here):
    SMALL = Claude Haiku 5.5   ($0.10 / $0.50 per 1M input/output tokens)
    LARGE = Claude Opus 5.5    ($4.00 / $20.00 per 1M input/output tokens)

Mock mode (no API key needed): set FINAGENT_MOCK=1 or pass mock=True. Mock calls return
canned text with estimated token counts so the router, logging and eval pipeline can be
exercised end to end. Mock numbers are NOT results -- never report them.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

SMALL_MODEL = "claude-haiku-5-5"
LARGE_MODEL = "claude-opus-5-5"

# USD per 1M tokens (input, output). Haiku price applies to prompts <= 100K tokens.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-4-8": (5.00, 25.00),  # possible server-side fallback target
}
EFFORT = {SMALL_MODEL: "low", LARGE_MODEL: "medium"}  # set explicitly; tune later
MAX_TOOL_ROUNDS = 8
WEB_SEARCH_USD = 0.01          # Claude web search: $10 per 1,000 searches, plus tokens
MAX_PAUSE_CONTINUATIONS = 5    # server-side tool loops can pause; resume at most this many times
# Per-question budget for the web baseline. Uncapped, one pilot question ran 27 searches and read
# 864K tokens ($3.87). A cap of 5 searches + 5 page fetches is a realistic assistant budget;
# state it in the report. (Pilot without the cap: results/20261122-224234.)
WEB_MAX_USES = 5
WEB_TOOLS = [
    {"type": "web_search_20260209", "name": "web_search", "max_uses": WEB_MAX_USES},
    {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": WEB_MAX_USES},
]


def is_mock() -> bool:
    return os.environ.get("FINAGENT_MOCK", "").lower() in ("1", "true", "yes")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, PRICES[LARGE_MODEL])  # unknown -> price conservatively
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@dataclass
class LLMUsage:
    """Accumulated usage across every model call made while answering one query."""
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    models: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    web_searches: int = 0

    def add(self, model: str, inp: int, out: int):
        self.llm_calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cost += cost_usd(model, inp, out)
        self.models.append(model)

    def add_searches(self, n: int):
        self.web_searches += n
        self.cost += n * WEB_SEARCH_USD


_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an `ant auth login` profile)
    return _client


def _create(model: str, system: str, messages: list, tools: list | None):
    """One Messages API call. Opus gets server-side refusal fallbacks (routes a declined
    request to a fallback model inside the same call); Haiku has no server-side fallback."""
    kwargs = dict(model=model, max_tokens=8000, system=system, messages=messages,
                  output_config={"effort": EFFORT.get(model, "medium")})
    if tools:
        kwargs["tools"] = tools
    client = _get_client()
    if model == LARGE_MODEL:
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **kwargs)
    return client.messages.create(**kwargs)


def _text(response) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()


def chat(model: str, system: str, user: str, usage: LLMUsage, mock: bool | None = None) -> str:
    """Single-turn call with no tools."""
    if mock if mock is not None else is_mock():
        return _mock_reply(model, system, user, usage)
    resp = _create(model, system, [{"role": "user", "content": user}], None)
    usage.add(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
    if resp.stop_reason == "refusal":
        return "[refused]"
    return _text(resp)


def chat_with_tools(model: str, system: str, user: str, tool_specs: list, call_tool,
                    usage: LLMUsage, mock: bool | None = None) -> str:
    """Manual tool loop: the model calls our deterministic tools until it can answer."""
    if mock if mock is not None else is_mock():
        return _mock_tool_reply(model, system, user, usage, call_tool)

    messages = [{"role": "user", "content": user}]
    for _ in range(MAX_TOOL_ROUNDS):
        resp = _create(model, system, messages, tool_specs)
        usage.add(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
        if resp.stop_reason == "refusal":
            return "[refused]"
        if resp.stop_reason != "tool_use":
            return _text(resp)

        messages.append({"role": "assistant", "content": resp.content})  # keep full content
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            usage.tool_calls.append({"tool": block.name, "args": block.input})
            try:
                out = call_tool(block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out, default=float)})
            except Exception as e:  # bad ticker/date etc. -> let the model recover
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})  # all results in ONE message
    return "[stopped: too many tool rounds]"


def _final_text(content) -> str:
    """The answer the model wrote AFTER its last search/fetch result.

    With server-side web tools, one response interleaves text ("Let me search for..."),
    tool calls and tool results. Only the text after the last result is the answer;
    grading the preamble would be unfair. Citation-bearing text arrives split into
    several consecutive blocks, so they are joined without separators."""
    last_result = max((i for i, b in enumerate(content) if b.type.endswith("tool_result")), default=-1)
    tail = "".join(b.text for b in content[last_result + 1:] if b.type == "text").strip()
    return tail or "".join(b.text for b in content if b.type == "text").strip()


def _searches_in(resp) -> int:
    stu = getattr(resp.usage, "server_tool_use", None)
    return int(getattr(stu, "web_search_requests", 0) or 0) if stu else 0


def chat_with_web(model: str, system: str, user: str, usage: LLMUsage, mock: bool | None = None) -> str:
    """Single question answered with Claude's built-in web search + web fetch (no FinAgent tools).

    The search loop runs on Anthropic's side. If it hits its iteration limit the response
    stops with `pause_turn`; we re-send the conversation and the server resumes."""
    if mock if mock is not None else is_mock():
        out = "MOCK ANSWER: placeholder web-search answer."
        usage.add(model, _est_tokens(system, user) + 15000, 400)  # search results are token-heavy
        usage.add_searches(2)
        return out

    messages = [{"role": "user", "content": user}]
    assistant_content = []  # everything the model produced so far, across pauses
    for _ in range(MAX_PAUSE_CONTINUATIONS + 1):
        resp = _create(model, system, messages, WEB_TOOLS)
        usage.add(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
        usage.add_searches(_searches_in(resp))
        if resp.stop_reason == "refusal":
            return "[refused]"
        assistant_content += list(resp.content)
        if resp.stop_reason != "pause_turn":
            return _final_text(assistant_content)
        # resume: re-send the question plus all prior assistant output; the server continues
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant_content}]
    return _final_text(assistant_content) or "[stopped: too many pauses]"


# ----------------------------------------------------------------------- mock

def _est_tokens(*texts: str) -> int:
    return max(1, sum(len(t) for t in texts) // 4)


def _mock_reply(model, system, user, usage) -> str:
    out = "MOCK ANSWER: this is placeholder text from mock mode."
    usage.add(model, _est_tokens(system, user), _est_tokens(out) + 150)  # + simulated thinking
    return out


def _mock_tool_reply(model, system, user, usage, call_tool) -> str:
    """Simulate a tool-using model: reuse the deterministic parser to pick a call."""
    from .parser import parse_query
    plan = parse_query(user)
    usage.add(model, _est_tokens(system, user) + 1200, 120)  # call 1: decide on tools
    if plan is None:
        return "MOCK ANSWER: (mock could not plan tool calls for this query)"
    usage.tool_calls.append({"tool": plan.tool, "args": plan.args})
    val = call_tool(plan.tool, plan.args)
    usage.add(model, _est_tokens(system, user) + 1400, 200)  # call 2: write the answer
    return f"MOCK ANSWER: {plan.tool} = {val}"
