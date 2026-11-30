"""Accuracy vs cost-per-query chart for a results run (for slides / the report).

    python plot_results.py results/20261122-103700
    -> results/20261122-103700/accuracy_vs_cost.png

One point per system. FinAgent is highlighted; every other system is neutral gray and
identified by a direct label (no legend needed). Cost axis is log-scale because costs span
two orders of magnitude. The table version of the same data is summary.md in the run folder.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
HIGHLIGHT = "#2a78d6"   # palette series-1 (blue)
NEUTRAL = "#8a8984"

LABELS = {
    "finagent": "FinAgent (routed)",
    "finagent_v2": "FinAgent v2 (Haiku on route 3)",
    "tool_llm_only": "Opus + tools, every query",
    "web_llm_only": "Opus + web search (20-q subset)",
    "small_tool_llm": "Haiku + tools, every query",
    "large_only": "Opus, no tools",
    "small_only": "Haiku, no tools",
    "fingpt": "FinGPT (default prompt)",
    "fingpt_qa": "FinGPT (Q&A prompt)",
    "llama2_base": "Llama-2-7B base (FinGPT adapter off)",
    "finrobot": "FinRobot",
}


LABEL_POS = {  # (offset in points, horizontal align, vertical align)
    "finagent": ((-12, -4), "right", "center"),
    # the 100% row is crowded once the Haiku variants are added: put those labels below their points
    "finagent_v2": ((-4, -10), "left", "top"),
    "small_tool_llm": ((4, -30), "left", "top"),
    "large_only": ((-12, -4), "right", "center"),
    "fingpt": ((-6, 9), "left", "bottom"),
    "web_llm_only": ((-12, -4), "right", "center"),  # label left: the right edge is the axis limit
}
SELF_HOSTED = {"fingpt", "fingpt_qa", "llama2_base"}


def main(run_dir: Path):
    rows = list(csv.DictReader((run_dir / "summary.csv").open(encoding="utf-8")))
    pts = [(r["system"], float(r["cost_per_query_usd"]), float(r["accuracy"]))
           for r in rows if r.get("accuracy") not in ("", None)]
    pts = [(s, max(c, 1e-5), a) for s, c, a in pts]  # log axis: floor zero-cost points
    names = {s for s, _, _ in pts}

    # Times New Roman to match the workshop deck; falls back to other serif faces if missing
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 12})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for s, c, a in sorted(pts, key=lambda p: p[0] == "finagent"):  # FinAgent drawn last (on top)
        hi = s == "finagent"
        ax.scatter(c, a, s=140 if hi else 90, color=HIGHLIGHT if hi else NEUTRAL,
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        # FinAgent's label sits to the LEFT (it shares the 100% row with the Opus + tools point);
        # FinGPT's default-prompt label sits ABOVE (it shares the 0% row with the Q&A-prompt point).
        offset, ha, va = LABEL_POS.get(s, ((10, -4), "left", "center"))
        if s == "finagent" and names & {"finagent_v2", "small_tool_llm"}:
            offset, ha, va = (-4, -12), "left", "top"
        cost_txt = f"${c:.4f}" if c >= 0.001 else f"${c:.5f}"
        label = LABELS.get(s, s)
        if s == "fingpt_qa" and "fingpt" in names:
            continue  # shares one label with the default-prompt point (both 0%)
        if s == "fingpt" and "fingpt_qa" in names:
            label, cost_txt = "FinGPT (2 prompts)", "≤$0.00014"
        per = "" if s == "fingpt" and "fingpt_qa" in names else "/query"
        ax.annotate(f"{label}\n{a:.0%} · {cost_txt}{per}",
                    (c, a), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=10, color=TEXT if hi else TEXT_2,
                    fontweight="bold" if hi else "normal")

    by = {s: (c, a) for s, c, a in pts}
    if "finagent" in by and "tool_llm_only" in by:  # bracket showing the saving at equal accuracy
        (c1, a1), (c2, a2) = by["finagent"], by["tool_llm_only"]
        y = max(a1, a2) + 0.045
        ax.annotate("", xy=(c1, y), xytext=(c2, y),
                    arrowprops=dict(arrowstyle="<->", color=TEXT_2, linewidth=1.2, shrinkA=0, shrinkB=0))
        ax.text((c1 * c2) ** 0.5, y + 0.012, f"{1 - c1 / c2:.0%} cheaper", ha="center", va="bottom",
                fontsize=10, color=TEXT)

    ax.set_xscale("log")
    costs = [c for _, c, _ in pts]
    ax.set_xlim(min(costs) / 2.5, max(costs) * 12)  # room for labels on the right
    ax.set_ylim(-0.03, 1.14)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlabel("Cost per query (USD, log scale)", color=TEXT_2)
    ax.set_ylabel("Accuracy (graded questions)", color=TEXT_2)
    ax.set_title("Accuracy vs cost per query", loc="left", color=TEXT, fontsize=14, fontweight="bold", pad=14)
    ax.text(0, 1.015, "Up and to the left is better", transform=ax.transAxes, color=TEXT_2, fontsize=10)

    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.grid(False, which="minor")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, which="both")

    if SELF_HOSTED & set(by):
        fig.text(0.01, 0.01, "FinGPT / Llama-2 cost = T4 GPU time × $0.35/h (assumed on-demand rate); "
                 "Claude cost = API token pricing.", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = run_dir / "accuracy_vs_cost.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
