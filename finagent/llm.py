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

    def add(self, model: str, inp: int, out: int):
        self.llm_calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cost += cost_usd(model, inp, out)
        self.models.append(model)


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
