"""Score a free-text answer against a benchmark item.

The same scorer is applied to FinAgent, the fixed baselines, FinGPT and FinRobot, so every
system is graded identically from its raw text output.

Headline rule: only the answer's HEADLINE is graded -- its first paragraph, stopping at the
first bullet list or table. Every system is told to lead with the direct answer. Without this
rule, a hedged answer that lists many candidate prices, dates and ranges can pass by luck
(no-tools baselines averaged ~17 numbers per answer).

Numeric answers: numbers in the headline are extracted (percentages -> fractions; loss words
like "lost 8.82%" or "20 points lower" make them negative); correct if any is within tolerance.
Sign must match, except for a single drawdown value ("fell 35%" == -35%).
Ticker answers: correct if the expected ticker is the only candidate in the headline, or the
first one mentioned.
Rubric answers: return None -- grade with an LLM judge or by hand.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![A-Za-z])(-|−)?\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*"
                  r"(%|percentage points?|percent|pp)?", re.IGNORECASE)  # longest first: "percent" must not eat "percentage"

# Direction stated in words right before an unsigned number: "lost 8.82%", "fell by 12%".
_NEG_BEFORE = re.compile(r"\b(lost|lose|loss|fell|fall|falling|declined?|decline of|dropped|drop of|"
                         r"down|decreased?|negative)\b[^.\d\-−]{0,20}$", re.IGNORECASE)
# ... or right after a percentage-point figure: "20.02 percentage points lower".
_NEG_AFTER_PP = re.compile(r"^\W{0,3}(lower|less|smaller|below|behind|worse)\b", re.IGNORECASE)
# ... or shortly before one: "was lower than V's by about 20.02 percentage points".
# Only applied to percentage-point figures, so "lower volatility of 25%" can't flip a sign.
_NEG_BEFORE_PP = re.compile(r"\b(lower|less|smaller|below|behind|worse|trailed|underperformed)\b[^.\d]{0,40}$",
                            re.IGNORECASE)
_LIST_LINE = re.compile(r"^\s*([-*•|]|\d+[.)]\s|#)")


def headline(text: str) -> str:
    """First non-empty paragraph, cut at the first bullet/table/heading line after line one."""
    text = text.replace("**", "").replace("__", "").strip()
    for para in re.split(r"\n\s*\n", text):
        lines = [l for l in para.strip().splitlines() if l.strip()]
        if not lines:
            continue
        kept = [lines[0]]
        for l in lines[1:]:
            if _LIST_LINE.match(l):
                break
            kept.append(l)
        return " ".join(kept)
    return text


def extract_numbers(text: str, unitless_is_pp: bool = False) -> list[float]:
    """All numbers in `text`. Percent / percentage-point values yield both x/100 and x.
    unitless_is_pp: the question asked for percentage points, so a bare "-20.02" also
    counts as -0.2002."""
    out: list[float] = []
    for m in _NUM.finditer(text):
        sign, whole, frac, unit = m.groups()
        val = float(whole.replace(",", "") + ("." + frac if frac else ""))
        negative = bool(sign) or bool(_NEG_BEFORE.search(text[max(0, m.start() - 30):m.start()]))
        is_pp = bool(unit) and unit.lower().startswith(("pp", "percentage"))
        if not negative and is_pp and (_NEG_AFTER_PP.search(text[m.end():m.end() + 15])
                                       or _NEG_BEFORE_PP.search(text[max(0, m.start() - 60):m.start()])):
            negative = True
        if negative:
            val = -val
        if unit or unitless_is_pp:
            out.append(val / 100)  # "34.5%" -> 0.345
        out.append(val)            # keep raw too: "0.345", "Sharpe of 1.2"
    return out


def within(pred: float, truth: float, tol: dict) -> bool:
    err = abs(pred - truth)
    return err <= tol.get("abs", 0) or err <= tol.get("rel", 0) * abs(truth)


def _number_ok(text: str, truth: float, tol: dict, sign_flip: bool = False,
               unitless_is_pp: bool = False) -> bool:
    nums = extract_numbers(text, unitless_is_pp)
    return any(within(n, truth, tol) or (sign_flip and within(-n, truth, tol)) for n in nums)


def _is_single_drawdown(item: dict) -> bool:
    calls = item.get("gold_calls", [])
    return len(calls) == 1 and calls[0]["tool"] == "max_drawdown"


def _ticker_ok(text: str, ticker: str, candidates: list[str]) -> bool:
    found = {c for c in candidates if re.search(rf"\b{re.escape(c)}\b", text.upper())}
    return (ticker in found and len(found) <= 1) or _first_mentioned(text, candidates) == ticker


def _first_mentioned(text: str, candidates: list[str]) -> str | None:
    hits = [(m.start(), c) for c in candidates
            for m in [re.search(rf"\b{re.escape(c)}\b", text.upper())] if m]
    return min(hits)[1] if hits else None


def score(item: dict, answer: str, full_text: bool = False) -> bool | None:
    """full_text=True grades the whole answer (the old, lenient behaviour) -- for comparison only."""
    t, truth, tol = item["answer_type"], item["ground_truth"], item.get("tolerance") or {}
    candidates = sorted({c["args"].get("ticker") for c in item.get("gold_calls", [])} - {None})
    text = answer if full_text else headline(answer)
    pp = "percentage points" in item["query"].lower()

    if t == "number":
        return _number_ok(text, truth, tol, sign_flip=_is_single_drawdown(item), unitless_is_pp=pp)
    if t == "ticker":
        return _ticker_ok(text, truth, candidates)
    if t == "ticker+number":
        return _ticker_ok(text, truth["ticker"], candidates) and _number_ok(text, truth["value"], tol)
    if t == "numbers+rubric":  # numeric part only; rubric part needs a judge
        return all(_number_ok(text, v, tol if k != "beta" else {"abs": 0.02, "rel": 0.03},
                              sign_flip=(k == "max_drawdown"))
                   for k, v in truth.items())
    return None  # rubric-only
