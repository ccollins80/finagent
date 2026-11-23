"""FinAgent live demo.

    .venv\\Scripts\\streamlit run app.py

Tab 1 "Ask": type a question, see which route the router picked and why, the answer, and
its latency / model calls / cost. Optionally run the always-Opus-with-tools baseline on the
same question side by side, and keep a running cost tally for the session.
Tab 2 "Results": the latest benchmark run (table + accuracy-vs-cost chart if generated).

Without ANTHROPIC_API_KEY the app runs in mock mode (tool-only answers are still real).
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from finagent.agent import run
from finagent.router import route

ROOT = Path(__file__).resolve().parent
ROUTE_LABEL = {
    "tool_only": "Tool only (no LLM)",
    "small_llm": "Small LLM (Claude Haiku 5.5)",
    "tool_llm": "Tool-augmented LLM (Claude Opus 5.5)",
}
EXAMPLES = [
    "What was the annualized volatility of TSLA in 2023?",
    "What was NVDA's maximum drawdown in 2022?",
    "AAPL had a Sharpe ratio of 1.45 in 2023 while MSFT had 1.95. What does that tell an investor?",
    "Among AAPL, MSFT and NVDA, which had the highest Sharpe ratio in 2024?",
    "Compute CAT's beta and volatility for 2023 and say whether its risk was mostly market-driven.",
]

st.set_page_config(page_title="FinAgent", page_icon="📈", layout="wide")
has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

st.title("FinAgent")
st.caption("Resource-aware routing: answer each financial question with the cheapest path that gets it right.")

with st.sidebar:
    st.subheader("Settings")
    mock = st.toggle("Mock LLM calls", value=not has_key,
                     help="Tool-only answers are always real. Mock replaces model calls with placeholders.")
    if not has_key:
        st.warning("ANTHROPIC_API_KEY is not set: LLM routes run in mock mode.")
    compare = st.toggle("Also run baseline (Opus + tools on every query)", value=True)
    st.divider()
    tally = st.session_state.setdefault("tally", {"finagent": 0.0, "baseline": 0.0, "n": 0})
    tally_box = st.empty()  # filled at the end of the script, after this run's costs are added


def render_tally():
    with tally_box.container():
        st.subheader("Session cost")
        st.metric("FinAgent", f"${tally['finagent']:.4f}")
        if tally["baseline"]:
            st.metric("Baseline", f"${tally['baseline']:.4f}",
                      delta=f"FinAgent saves {1 - tally['finagent'] / tally['baseline']:.0%}", delta_color="off")
        st.caption(f"{tally['n']} question{'s' if tally['n'] != 1 else ''} this session")

ask_tab, results_tab = st.tabs(["Ask", "Results"])

with ask_tab:
    cols = st.columns(len(EXAMPLES))
    for c, ex in zip(cols, EXAMPLES):
        if c.button(ex[:38] + "…", help=ex, use_container_width=True):
            st.session_state["q"] = ex
    query = st.text_input("Question", key="q", placeholder=EXAMPLES[0])

    if st.button("Ask", type="primary", disabled=not query):
        decision = route(query)
        st.subheader(f"Route: {ROUTE_LABEL[decision.route]}")
        st.caption(f"Why: {decision.reason}")
        with st.expander("Router features"):
            st.json(decision.features)

        left, right = st.columns(2) if compare else (st.container(), None)
        with left:
            st.markdown("**FinAgent**")
            with st.spinner("Answering…"):
                r = run("finagent", query, mock=mock)
            if r.route != decision.route:
                st.info(f"Escalated to {ROUTE_LABEL.get(r.route, r.route)}: {r.route_reason}")
            st.write(r.answer or f"Error: {r.error}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Latency", f"{r.latency_s:.2f}s")
            m2.metric("LLM calls", r.llm_calls)
            m3.metric("Cost", f"${r.cost_usd:.4f}")
            if r.tool_calls:
                with st.expander(f"Tool calls ({len(r.tool_calls)})"):
                    st.json(r.tool_calls)
            tally["finagent"] += r.cost_usd
            tally["n"] += 1

        if compare:
            with right:
                st.markdown("**Baseline: Opus + tools**")
                with st.spinner("Answering…"):
                    b = run("tool_llm_only", query, mock=mock)
                st.write(b.answer or f"Error: {b.error}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Latency", f"{b.latency_s:.2f}s")
                m2.metric("LLM calls", b.llm_calls)
                m3.metric("Cost", f"${b.cost_usd:.4f}")
                tally["baseline"] += b.cost_usd
        if mock:
            st.caption("Mock mode: LLM answers, costs and latencies are placeholders.")

render_tally()

with results_tab:
    runs = sorted([p for p in (ROOT / "results").glob("*") if p.is_dir() and not p.name.endswith("-mock")],
                  key=lambda p: p.name, reverse=True) if (ROOT / "results").exists() else []
    if not runs:
        st.info("No benchmark runs yet. Run `python run_eval.py`.")
    else:
        pick = st.selectbox("Run", [p.name for p in runs])
        run_dir = ROOT / "results" / pick
        if (run_dir / "summary.md").exists():
            st.markdown((run_dir / "summary.md").read_text(encoding="utf-8"))
        chart = run_dir / "accuracy_vs_cost.png"
        if chart.exists():
            st.image(str(chart))
        else:
            st.caption(f"No chart yet. Run `python plot_results.py results/{pick}`.")
