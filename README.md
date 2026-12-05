# FinAgent — Resource-Aware Agentic AI for Financial Analytics

CS 6220 project. FinAgent routes each financial query to the cheapest execution path that can
answer it correctly (deterministic tool → small LLM → tool-augmented LLM), and is evaluated
against FinGPT and FinRobot on accuracy, latency and inference cost.

## Results (all 160 questions, graded)

| System | Accuracy | Cost / query | Latency |
|---|---|---|---|
| **FinAgent** | **100%** | **$0.0118** | **2.2 s** |
| Opus 5.5 + tools, every query | 100% | $0.0311 | 4.9 s |
| Opus 5.5 + web search (20-question subset, ≤5 searches + 5 fetches) | 65% | $0.1783 | 21.4 s |
| Opus 5.5, no tools | 51.2% | $0.0131 | 6.6 s |
| Haiku 5.5, no tools | 31.9% | $0.0003 | 3.0 s |
| Llama-2-7B base (FinGPT adapter off) | 8.8% | ~$0.0006* | 6.1 s |
| FinGPT `fingpt-mt_llama2-7b_lora` (2 prompt formats) | 0% | ~$0.0001* | 0.3–1.4 s |

\* GPU time on a Colab T4 × an assumed $0.35/h. Source: `results/external-20261122-204059/`.
FinAgent matches the accuracy ceiling at 62% lower cost; it beats every other system at p < 0.0001
(exact McNemar test). FinGPT answered only with classification labels ("Yes", "No", "neutral").

Web search: 18 of 20 answers said they were estimates (daily price series couldn't be downloaded);
on the same 17 auto-graded questions it scored 11 vs 9 for Opus with no tools, at ~15x the cost.
Uncapped pilot (5 questions, $1.05/question): `results/20261122-224234/`.

**Verify everything offline:** `.venv\Scripts\python selfcheck.py` (25 checks, no API key needed).
Web baseline (opt-in, expensive): `run_eval.py --systems web_llm_only --sample 20 --into results\<run>`.

## Extra baselines (opt-in)

**Haiku + tools** (`small_tool_llm`): Claude Haiku 5.5 with the same 10 tools and prompt as
Opus + tools, on every question. Tests whether the cheap model is usable for the tool route.

```powershell
.venv\Scripts\python run_eval.py --systems small_tool_llm --into results\external-20261122-204059
```

**FinRobot** (V0, AutoGen `Market_Analyst` agent with its own yfinance tool, OpenAI models).
It needs Python 3.10/3.11, so it has its own environment at `C:\Users\Cameron Collins\.venvs\finrobot`
(built from conda-forge; only the runtime packages FinRobot imports were installed). Put your OpenAI
key in `OAI_CONFIG_LIST` (git-ignored), then from this folder:

```powershell
& "C:\Users\Cameron Collins\.venvs\finrobot\python.exe" baselines\run_finrobot.py --subset benchmark\external_subset.jsonl --model gpt-4o --limit 3
& "C:\Users\Cameron Collins\.venvs\finrobot\python.exe" baselines\run_finrobot.py --subset benchmark\external_subset.jsonl --model gpt-4o --every 4
.venv\Scripts\python external.py import --from-run results\external-20261122-204059 --add finrobot=finrobot_answers.jsonl
```

`--every 4` runs a proportional 40-question sample (drop it for all 160); the runner resumes if interrupted and retries questions that
hit OpenAI rate limits.

**FinAgent v2** (`finagent_v2`): the same router, but route 3 (tool-augmented LLM) uses Haiku
instead of Opus -- motivated by Haiku + tools matching Opus + tools on computation.

```powershell
.venv\Scripts\python run_eval.py --systems finagent_v2 --into results\external-20261130-115640
```

Results (`results/external-20261130-115640`, all systems on the same 160 questions; web search on 20):

| system | accuracy | cost / query | latency |
|---|---|---|---|
| FinAgent (Opus on route 3) | 100.0% | $0.0118 | 2.21s |
| FinAgent v2 (Haiku on route 3) | 98.8% (2 judge misses on interpretation) | $0.0003 | 0.94s |
| Haiku + tools, every query | 97.5% | $0.0007 | 1.98s |
| Opus + tools, every query | 100.0% | $0.0311 | 4.91s |
| FinRobot (GPT-4o) | 35.0% (11 context overflows) | $0.1011 | 5.14s |

## Code deliverable (G18.Code)

| Item | Where |
|---|---|
| Source code | `finagent/` (agent), `benchmark/` (generator + question sets), `baselines/` (FinGPT notebook, FinRobot runner), top-level scripts (`run_eval.py`, `judge.py`, `rescore.py`, `external.py`, `plot_results.py`, `test_router.py`, `selfcheck.py`, `app.py`). About 2,400 lines of Python. |
| Executable code | Python, run from source after `pip install -r requirements.txt` (see Setup). Entry points: `python -m finagent.agent "<question>"`, `python run_eval.py`, `streamlit run app.py`, `python selfcheck.py` (offline, no API key). Price data is included (`data/prices.parquet`), so nothing needs downloading. |
| Read me | This file |
| Repository | https://github.com/ccollins80/finagent |

## Open-source packages, datasets and measurement tools

Size = lines in the package's installed Python files (blank lines and comments included), measured on the
installed versions below. Compiled C/C++/Cython parts are not counted, so NumPy, pandas and pyarrow are
much larger than shown.

† FinGPT and the Hugging Face libraries ran on Colab and are not installed locally, so their size is an
estimate: GitHub's per-language byte count for the whole repository (December 2026) divided by 36 bytes per
line, the average measured across the installed packages above (range 34.5–41.3). These counts cover the whole
repository, including tests and examples, so they are not directly comparable to the installed-package counts.

| Package | URL | Language | Size (Python lines) | Used for |
|---|---|---|---|---|
| yfinance 1.8.0 | https://github.com/ranaroussi/yfinance | Python | 14,575 | Download adjusted daily closes (once; cached) |
| pandas 3.1.1 | https://github.com/pandas-dev/pandas | Python, C, Cython | 710,334 | Price tables, returns, rolling windows |
| NumPy 2.5.5 | https://github.com/numpy/numpy | Python, C | 244,305 | Statistics in the tools |
| pyarrow 26.0.1 | https://github.com/apache/arrow | Python, C++ | 79,865 | Parquet cache |
| matplotlib 3.11.2 | https://github.com/matplotlib/matplotlib | Python, C++ | 200,599 | Accuracy-vs-cost chart |
| Streamlit 1.67.0 | https://github.com/streamlit/streamlit | Python, TypeScript | 140,219 | Demo app |
| Anthropic Python SDK 2.12.0 | https://github.com/anthropics/anthropic-sdk-python | Python | 199,920 | Claude Haiku / Opus (agent) and Sonnet (judge) |
| FinRobot 0.1.5 | https://github.com/AI4Finance-Foundation/FinRobot | Python | 3,207 | Baseline agent (Market_Analyst) |
| AutoGen (pyautogen 0.2.35) | https://github.com/microsoft/autogen | Python | 26,470 | Agent framework FinRobot runs on |
| OpenAI Python SDK 3.60.0 | https://github.com/openai/openai-python | Python | 246,576 | GPT-4o calls made by FinRobot |
| FinGPT (`fingpt-mt_llama2-7b_lora`) | https://github.com/AI4Finance-Foundation/FinGPT | Python, Jupyter | ≈ 37,000 Python (estimate†), plus 4.9 MB of notebooks | Baseline fine-tuned financial LLM |
| Llama-2-7B | https://huggingface.co/meta-llama/Llama-2-7b-hf | model weights | n/a | FinGPT's base model |
| transformers | https://github.com/huggingface/transformers | Python | ≈ 2,300,000 (estimate†) | Loading Llama-2 and FinGPT on Colab |
| PEFT | https://github.com/huggingface/peft | Python | ≈ 170,000 (estimate†) | Applying FinGPT's LoRA adapter |
| bitsandbytes | https://github.com/bitsandbytes-foundation/bitsandbytes | Python, CUDA, C++ | ≈ 21,000 Python + ≈ 11,000 CUDA/C++ (estimate†) | 4-bit quantization on the Colab T4 |

**Datasets**

| Dataset | Size | Description |
|---|---|---|
| `data/prices.parquet` | 1,255 trading days × 26 tickers, 255 KB | Adjusted daily closes, 2021-01-04 to 2025-12-31, 25 large-cap stocks + SPY, from Yahoo Finance via yfinance |
| `benchmark/queries.jsonl` | 160 questions, 76 KB | 80 quantitative, 40 multi-step, 24 interpretation, 16 mixed; ground truth computed by `tools.py`; fields described under Layout |
| `benchmark/heldout_router.jsonl` | 20 questions | Hand-written questions not from the templates, for testing the router |
| `benchmark/external_subset.jsonl` | 160 questions | Export of the benchmark used to run FinGPT and FinRobot on identical questions |
| `results/out_of_scope_examples.json` | 2 questions | Live tests outside the data (a ticker not in the cache, a date after 2025) |

**Measurement tools**

| Tool | What it measures |
|---|---|
| `run_eval.py` | Runs systems over the benchmark; logs answer, route, latency, LLM calls, tokens and cost per question |
| `finagent/llm.py` | Per-call token, latency and cost accounting at API list prices |
| `finagent/scoring.py` | Auto-grades numeric and ticker answers (headline only, with tolerances) |
| `judge.py` | Claude Sonnet 5.5 grades interpretation answers against a two-criterion rubric |
| `rescore.py` | Re-grades saved runs for free; exact McNemar test between systems |
| `test_router.py` | Router accuracy on the held-out questions |
| `plot_results.py` | Accuracy vs cost chart |
| `selfcheck.py` | Offline checks of data, tools, parser, router and scorer |

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m finagent.data          # download 25 stocks + SPY, 2021–2025, to data/prices.parquet
.venv\Scripts\python -m benchmark.generate     # write benchmark/queries.jsonl (160 queries)
```

> If pip fails with "No such file or directory" on a deep path, the folder path is too long for
> Windows. Put the project (or the venv) somewhere shorter, or enable Windows long paths.

## Layout

| Path | What it does |
|---|---|
| `finagent/data.py` | Downloads adjusted closes once with yfinance, caches to parquet; everything else reads the cache (offline + reproducible). |
| `finagent/tools.py` | Deterministic tools: total/annualized return, volatility, Sharpe, max drawdown, moving average, price, correlation, beta, ranking. Also `TOOL_SPECS` (JSON schemas for LLM function calling) and `call_tool()`. |
| `finagent/scoring.py` | Grades **raw text answers** against ground truth (number extraction with % handling, tolerances, ticker matching). The same scorer is used for every system. |
| `benchmark/generate.py` | Templated benchmark; ground truth computed by `tools.py`. Seeded, so it's reproducible. |
| `benchmark/queries.jsonl` | 160 queries: 80 quantitative, 40 multi-step, 24 interpretation, 16 mixed. |

Each benchmark item has `query`, `answer_type`, `ground_truth`, `tolerance`, `gold_calls`
(the tool calls that produce the truth, for failure analysis) and `expected_route`
(the cheapest route that should succeed, for measuring router accuracy).

## Conventions (state these in the report)

- Adjusted daily closes (dividends included → total return). Windows inclusive, anchored on the
  prior close (so "return in 2023" = 2022-12-30 close → 2023-12-29 close).
- Simple daily returns; 252 trading days/year; vol = std(ddof=1)·√252; Sharpe with rf = 0 unless stated.
- Max drawdown is a negative fraction; the scorer accepts either sign.
- Tolerances: returns/vol/drawdown ±0.5 pp or 2%; Sharpe/beta/correlation ±0.02 or 3%.

## Evaluation story (from proposal feedback)

| System | Expected weakness on this benchmark |
|---|---|
| FinGPT (finance-tuned LLM, no tools) | Accuracy — cannot compute statistics over real price data |
| FinRobot (multi-agent, GPT + tools) | Cost/latency — many LLM calls even for simple queries |
| FinAgent | Goal: FinRobot-level accuracy at a fraction of the cost |

Report all four categories, including any where a baseline wins — the scope is
computation-heavy financial analytics, and that is stated up front.

## Running FinAgent (Day 2)

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."                       # current terminal only
.venv\Scripts\python -m finagent.agent "What was the annualized volatility of TSLA in 2023?"
.venv\Scripts\python run_eval.py --mock                      # full pipeline, no key, no cost
.venv\Scripts\python run_eval.py --sample 20 --systems finagent tool_llm_only   # cheap live check
.venv\Scripts\python run_eval.py                             # all 160 queries x 4 systems
```

| Path | What it does |
|---|---|
| `finagent/llm.py` | Claude client: model choice, per-call token/latency/cost accounting, manual tool loop, mock mode. Small = Claude Haiku 5.5, large = Claude Opus 5.5 (prices in `PRICES`). |
| `finagent/periods.py` | Natural-language date windows ("first half of 2022", "Q2 2024", "March 2022 to Sept 2023"). |
| `finagent/parser.py` | Deterministic query → single tool call for the tool-only path; returns None when the query needs reasoning. |
| `finagent/router.py` | Rule-based router (interpretable features → `tool_only` / `small_llm` / `tool_llm`), framed as a cheap estimate of the proposal's J(r\|q). |
| `finagent/agent.py` | `run(system, query)` for FinAgent and the three fixed baselines; tool-only failures escalate to the tool LLM. |
| `run_eval.py` | Runs systems over the benchmark → `results/<timestamp>/` with per-query JSONL, `summary.csv`, `summary.md`. |
| `rescore.py` | Re-grades a saved run with the current scorer/benchmark, free (`python rescore.py results/<run>`). |

Systems compared: `finagent`, `large_only` (Opus, no tools), `small_only` (Haiku, no tools),
`tool_llm_only` (Opus with tools on every query — the accuracy ceiling and FinAgent's main cost comparison).

Notes:
- Opus calls use server-side refusal fallbacks (`fallbacks="default"`); `response.model` is logged so a
  fallback is priced at the model that actually answered.
- The parser and router were developed against the benchmark templates (80/80 quantitative parsed,
  0 false parses, 100% router agreement). Before reporting router accuracy, test on a few
  hand-written paraphrases so the result isn't just template-matching.
- Mock-mode numbers are pipeline checks only — never report them.

## Day 3: grading, external baselines, demo

```powershell
.venv\Scripts\python test_router.py                              # held-out router test (free)
.venv\Scripts\python judge.py results\20261122-103700            # grade 24 interpretation answers/system (~$0.50)
.venv\Scripts\python plot_results.py results\20261122-103700     # accuracy_vs_cost.png
.venv\Scripts\streamlit run app.py                               # live demo
```

| Path | What it does |
|---|---|
| `test_router.py` + `benchmark/heldout_router.jsonl` | 20 hand-written queries NOT from the templates. Result: 16/20 exact, 4 over-routed (pricier route, still correct), 0 under-routed. |
| `judge.py` | Claude Sonnet 5.5 grades rubric items criterion by criterion (structured output); verdicts cached in the run files and kept by `rescore.py`. |
| `external.py` | `export` the shared 40-question subset; `import` FinGPT/FinRobot answers and compare on exactly the same questions. |
| `baselines/fingpt_colab.ipynb` | FinGPT `fingpt-mt_llama2-7b_lora` on Llama-2-7B (4-bit, free Colab T4). Needs Meta's Llama-2 license accepted on Hugging Face. |
| `baselines/run_finrobot.py` | FinRobot V0 `Market_Analyst` agent with its own tools; captures answer + AutoGen cost. Needs Python 3.10/3.11 and an OpenAI key. |
| `plot_results.py` | Accuracy vs cost-per-query chart (FinAgent highlighted, log-scale cost). |
| `app.py` | Streamlit demo: route + reason, answer, latency/calls/cost, optional side-by-side Opus+tools baseline, session savings tally, results tab. |

Scoring rule (stated in the report): only an answer's **headline** (first paragraph, before
any list/table) is graded, so hedged answers that list many candidate numbers cannot pass by luck.

FinGPT/FinRobot latency and cost are not directly comparable to API models: FinGPT runs
4-bit on a T4 (cost = latency x an assumed GPU hourly rate), FinRobot uses OpenAI pricing.
