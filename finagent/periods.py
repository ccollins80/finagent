"""Natural-language date windows -> inclusive (start, end) ISO dates.

Shared by the benchmark generator (which phrases queries with PERIODS) and the
tool-only parser (which must recognise those phrasings and common variants).
"""
from __future__ import annotations

import calendar
import re

PERIODS = {
    "in 2021": ("2021-01-01", "2021-12-31"),
    "in 2022": ("2022-01-01", "2022-12-31"),
    "in 2023": ("2023-01-01", "2023-12-31"),
    "in 2024": ("2024-01-01", "2024-12-31"),
    "in 2025": ("2025-01-01", "2025-12-31"),
    "in the first half of 2022": ("2022-01-01", "2022-06-30"),
    "in the second half of 2023": ("2023-07-01", "2023-12-31"),
    "in the first half of 2025": ("2025-01-01", "2025-06-30"),
    "from January 2021 to December 2023": ("2021-01-01", "2023-12-31"),
    "from January 2023 to December 2025": ("2023-01-01", "2025-12-31"),
    "over the full 2021-2025 period": ("2021-01-01", "2025-12-31"),
}

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_YEAR = r"(20\d\d)"


def _month_end(y: int, m: int) -> str:
    return f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


def parse_period(text: str) -> tuple[str, str] | None:
    """Return (start, end) for the first date window found in `text`, else None."""
    t = text.lower()

    for label, rng in PERIODS.items():  # exact benchmark phrasings first
        if label.lower() in t:
            return rng

    if m := re.search(r"(\d{4}-\d\d-\d\d)\s*(?:to|and|through|-|–)\s*(\d{4}-\d\d-\d\d)", t):
        return m.group(1), m.group(2)

    if m := re.search(rf"({_MON})\.?\s+{_YEAR}\s*(?:to|through|until|-|–)\s*({_MON})\.?\s+{_YEAR}", t):
        m1, y1, m2, y2 = _MONTHS[m.group(1)], int(m.group(2)), _MONTHS[m.group(3)], int(m.group(4))
        return f"{y1}-{m1:02d}-01", _month_end(y2, m2)

    if m := re.search(rf"(first|second|1st|2nd)\s+half\s+(?:of\s+)?{_YEAR}", t):
        y = m.group(2)
        return (f"{y}-01-01", f"{y}-06-30") if m.group(1) in ("first", "1st") else (f"{y}-07-01", f"{y}-12-31")

    if m := re.search(rf"\bq([1-4])\s*(?:of\s+)?{_YEAR}", t):
        q, y = int(m.group(1)), int(m.group(2))
        return f"{y}-{3 * q - 2:02d}-01", _month_end(y, 3 * q)

    if m := re.search(rf"{_YEAR}\s*(?:-|–|to|through)\s*{_YEAR}", t):
        return f"{m.group(1)}-01-01", f"{m.group(2)}-12-31"

    if m := re.search(rf"\b(?:in|during|for|over)\s+{_YEAR}\b", t):
        y = m.group(1)
        return f"{y}-01-01", f"{y}-12-31"

    return None
