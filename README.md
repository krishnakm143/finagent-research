# FinAgent Research

**A production-grade LangGraph multi-agent equity research analyst that refuses to state a number it cannot trace to a tool output.**

[![CI](https://github.com/krishnakm143/finagent-research/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/finagent-research/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-purple.svg)](https://github.com/langchain-ai/langgraph)

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

LLM-written financial research has one failure mode that matters more than any other: **a confident number
that came from nowhere**. A made-up margin or price target in a research note is a compliance incident, not a typo.

FinAgent treats this as an engineering problem. Specialised agents call deterministic finance tools
(ratios, DCF, peers, risk rules, news sentiment). Every tool output goes into an **evidence registry**, and a
**Critic** agent parses every number in the draft report and matches it, within a tolerance, against the evidence
the claim *cites*. Unsupported or mis-cited numbers send the draft back to the Synthesizer, at most twice, and
anything still unresolved is listed in the final report rather than hidden.

## Features

- **Real LangGraph `StateGraph`**: Planner, then three analysts running as **parallel branches** in one superstep (fan-out and fan-in), then Synthesizer, then Critic, with a **conditional edge back for revision** (capped at 2 rounds), then Finalize.
- **Checkpointing per run**: `SqliteSaver` when `langgraph-checkpoint-sqlite` is installed (file or in-memory), `MemorySaver` otherwise. Every run is a checkpoint thread keyed by its run id. `/trace/{run_id}` is rebuilt **from the checkpointer**, not from a side cache.
- **Per-node timing trace** collected through a state reducer: node, revision round, start offset, duration.
- **Deterministic finance tools**:
  - ratios: gross, operating and net margin, ROE on average equity, debt/equity, interest coverage, FCF, FCF yield, revenue CAGR, P/E, EV/EBIT
  - two-stage **DCF** with fading growth, normalised 3-year FCF, and a 5x5 WACC x terminal-growth **sensitivity table**; the target range comes from the inner 3x3
  - **peer comparison**: rank and peer median per metric
  - rule-based **risk flags** with explicit thresholds
  - lexicon-based **news sentiment** with negation, intensifiers, phrase rules, recency decay and event tagging
- **Structured Pydantic report**: buy/hold/sell rating, target price range, thesis bullets each citing evidence ids, risk factors, news themes, critic notes, revision count, groundedness breakdown and any unresolved issues.
- **Groundedness checker**: unit-aware number extraction (`$7.93B`, `-$674M`, `30.5%`, `1.6x`, `+0.19`, `1st`). The tolerance comes from the precision the text states, plus a 1% relative band. Fiscal years are ignored.
- **Evaluator** reports groundedness rate, rating consistency against an independent rule-based reference, revision-loop frequency, **fault-injection** detection and repair, loop-cap compliance, and latency per node.
- **Claude (`claude-opus-5-5`) with strict structured outputs** when `ANTHROPIC_API_KEY` is set. Every LLM call site has a real heuristic fallback, so the project runs and tests fully **offline**.
- FastAPI service, a CLI, Docker (non-root, healthcheck), CI on Python 3.11 and 3.12, and a 20-test offline suite.

## Architecture

```mermaid
flowchart TD
    START([request: ticker]) --> P[Planner<br/>focus areas + DCF assumptions<br/><i>LLM + CAPM fallback</i>]
    P --> F[Fundamentals analyst<br/>ratios, DCF + sensitivity, peers]
    P --> R[Risk analyst<br/>risk metrics, rule-based flags]
    P --> N[News analyst<br/>lexicon sentiment, themes]
    F --> EV[(Evidence registry<br/>id → tool output)]
    R --> EV
    N --> EV
    F & R & N --> S[Synthesizer<br/>draft report citing evidence ids]
    S --> C{Critic<br/>groundedness + rating + target checks}
    C -- "issues and rounds < 2" --> S
    C -- "clean or cap reached" --> FIN[Finalize<br/>ResearchReport]
    FIN --> END([report + trace])
    CP[(Checkpointer<br/>SqliteSaver / MemorySaver<br/>thread_id = run_id)] -.- S
```

The compiled graph, as emitted by `GET /graph` (`graph.get_graph().draw_mermaid()`):

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	fundamentals(fundamentals)
	risk(risk)
	news(news)
	synthesizer(synthesizer)
	critic(critic)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	critic -.-> finalize;
	critic -.-> synthesizer;
	fundamentals --> synthesizer;
	news --> synthesizer;
	planner --> fundamentals;
	planner --> news;
	planner --> risk;
	risk --> synthesizer;
	synthesizer --> critic;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Quickstart

### Offline (no API key, fully deterministic)

```bash
pip install -e ".[dev]"
LLM_OFFLINE=1 finagent companies
LLM_OFFLINE=1 finagent research BRMB --trace
LLM_OFFLINE=1 finagent eval
make test
```

### With Claude

```bash
cp .env.example .env            # set ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=...
finagent research NOVQ          # Planner, News, Synthesizer and Critic notes now use claude-opus-5-5
```

If the model call fails (network, refusal or schema drift), that node falls back to its heuristic and the
run still completes. The Critic's groundedness check is deterministic in both modes, so an LLM draft is held to
exactly the same evidence contract.

### Persistent checkpoints

```bash
pip install -e ".[sqlite]"
FINAGENT_CHECKPOINT_DB=./checkpoints.sqlite uvicorn finagent.api:app
```

### Docker

```bash
docker build -t finagent-research .
docker run --rm -p 8000:8000 finagent-research
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/research` | `{"ticker": "NOVQ"}` runs the graph and returns a `ResearchReport` |
| `GET` | `/companies` | the covered universe |
| `GET` | `/trace/{run_id}` | node path, per-node timings and critique history, read from the checkpointer |
| `GET` | `/graph` | Mermaid source of the compiled graph |
| `GET` | `/health` | status, LLM mode, checkpointer kind |

```bash
curl -s localhost:8000/companies | jq '.[].ticker'
curl -s -X POST localhost:8000/research -H 'content-type: application/json' -d '{"ticker":"BRMB"}' \
  | jq '{run_id, rating, target_low, target_high, groundedness: .groundedness.rate, revision_rounds}'
curl -s localhost:8000/trace/<run_id> | jq '.path, .spans[] | {node, round, duration_ms}'
curl -s localhost:8000/graph
```

## Sample output

`finagent research BRMB` (offline mode):

```markdown
# Bramble Machinery (BRMB) - BUY

| Price | Target range | DCF value | Implied return | Groundedness | Revisions |
|---|---|---|---|---|---|
| $30.00 | $31.95 - $49.43 | $38.74 | 29.1% | 23/23 (100%) | 0 |

BUY: Bramble Machinery trades at $30.00 against a DCF range of $31.95 to $49.43, with no high-severity
risk flags and constructive news flow.

## Investment thesis
- DCF intrinsic value of $38.74 per share versus a $30.00 share price implies a 29.1% return; the
  WACC/terminal-growth sensitivity range is $31.95 to $49.43.
  sources: dcf.value_per_share, market.price, dcf.upside, dcf.target_low, dcf.target_high
- Revenue compounded at 11.1% to $5.19B, against a peer median of 4.3%.
  sources: ratios.revenue_cagr, ratios.revenue, peers.revenue_cagr.median
- Operating margin of 10.9%, ranking 1st in its peer group (peer median 7.9%), with ROE of 13.5%.
  sources: ratios.operating_margin, peers.operating_margin.rank, peers.operating_margin.median, ratios.roe
- FCF yield of 8.8% on $383M of free cash flow; the DCF capitalises a normalised $298M base at a WACC of 9.2%.
- News flow is constructive: recency-weighted sentiment of +0.19 across 6 headlines (4 positive, 1 negative).

## Critic notes
- All numeric claims trace to cited tool outputs.
```

A levered name produces risk factors with their thresholds. From `finagent research GRWD`:

```markdown
- **Net debt relative to earnings** (high): Net debt / EBIT of 7.7x breaches the 3.5x threshold.
- **Thin interest coverage** (high): Interest coverage (EBIT / interest) of 1.9x breaches the 3.0x threshold.
- **Operating margin compression** (high): Operating-margin change of -7.2% breaches the -5.0% threshold.
```

## Evaluation

`python -m finagent.evaluate` runs on all 6 companies. Each company gets one clean run, one run with injected
hallucinations, and one run with persistent hallucinations. The numbers below were measured in offline mode on
this repo; latency varies a little between machines and runs.

| Metric | Result |
|---|---|
| Groundedness rate (numeric claims matching a **cited** tool output) | **100.0%** (164 claims) |
| Rating consistency vs independent rule-based reference | **83.3%** (5/6; KSTL: agent `buy`, reference `hold`) |
| Revision-loop frequency on clean runs | 0.0% |
| Fault injection: critic detection rate on first pass | **100%** |
| Fault injection: repaired within the loop | **100%** (mean 1.0 revision round) |
| Post-revision groundedness on fault-injected runs | 100.0% |
| Loop-cap compliance (persistent faults stop after 2 revisions, issues surfaced) | 100% |
| Sentiment scorer vs hand-written headline labels | 97.5% (39/40) |
| End-to-end latency, offline (mean) | ~25 ms |

Latency per node, offline (ms):

| Node | Mean | p95 |
|---|---|---|
| planner | 3.09 | 8.17 |
| fundamentals | 6.81 | 9.33 |
| risk | 1.81 | 2.33 |
| news | 0.37 | 0.65 |
| synthesizer | 0.29 | 0.33 |
| critic | 0.50 | 0.65 |
| finalize | 0.27 | 0.37 |

| Ticker | Rating | Reference | Price | Target range |
|---|---|---|---|---|
| NOVQ | buy | buy | 25.00 | 26.97-37.15 |
| CRSN | hold | hold | 24.50 | 20.37-28.54 |
| PXLR | sell | sell | 1.60 | 0.71-1.63 |
| KSTL | buy | hold | 10.50 | 8.55-15.93 |
| GRWD | sell | sell | 3.20 | 0.00-0.43 |
| BRMB | buy | buy | 30.00 | 31.95-49.43 |

**How to read this.** In offline mode the heuristic Synthesizer only writes numbers from the registry, so
100% groundedness on clean runs is the expected floor, not the headline. The fault-injection rows are the real
test of the system. They inject the three typical LLM failures: a fabricated number, a real number cited
against the wrong evidence, and a non-existent evidence id. They then measure whether the Critic catches them
and whether the revision loop repairs them. With `ANTHROPIC_API_KEY` set, the same harness measures Claude's
drafts. The KSTL disagreement is deliberate: the Synthesizer's composite score lets a modest 9% DCF upside plus
positive news reach `buy`, while the stricter reference needs more than 15% upside.

## Design decisions and trade-offs

- **Evidence registry as the contract.** Analysts emit `Evidence(id, tool, label, value, unit)` and the Synthesizer must cite ids. This makes groundedness a mechanical check instead of an LLM-judge opinion. The cost is that the report can only say what the tools compute, which is the point.
- **Precision-aware tolerance.** `31%` is accepted for 30.54% because the text claims 0-decimal precision. `31.5%` is rejected. This tolerates natural LLM rounding without letting perturbed numbers through.
- **Strict citation semantics.** A number that matches *some* evidence, but not the evidence the bullet cites, counts as ungrounded (`miscited_number`). Loose matching would hide citation errors.
- **Deterministic critic with an LLM only for notes.** Rule checks (numbers, rating vs DCF upside, target vs DCF range) decide routing. The LLM adds qualitative reviewer notes but cannot approve an ungrounded draft.
- **Bounded loop with a visible failure.** After 2 revisions the graph finalises anyway and lists `unresolved_issues`. Failure stays visible instead of looping until timeout.
- **Plain-dict state.** Graph state holds JSON-compatible dicts, so any LangGraph checkpointer can persist it, and traces survive process restarts with SQLite.
- **Guard-railed LLM assumptions.** Planner-proposed WACC and growth rates are clamped to sane ranges before the DCF, so a bad generation cannot produce a meaningless valuation.
- **Normalised FCF.** The DCF capitalises a 3-year average FCF, because capex lumpiness in a single year (KSTL, GRWD) would otherwise swing the target range.
- **Synthetic data.** Six fictional companies (two sector peer groups) with 5 years of statements are generated deterministically by `finagent.data_gen` (byte-identical on re-run), plus 40 hand-written, hand-labelled headlines. No real issuers, prices or people.

## Project structure

```
finagent-research/
├── src/finagent/
│   ├── graph.py        # StateGraph wiring, reducers, checkpointer, ResearchService facade
│   ├── agents.py       # Planner, analysts, Synthesizer, Critic, Finalize + heuristic fallbacks
│   ├── grounding.py    # number extraction + tolerance matching + draft checks
│   ├── evidence.py     # tool outputs -> evidence registry
│   ├── reference.py    # rule-based reference rating, rating/valuation guard
│   ├── faults.py       # hallucination injection for evaluating the critic loop
│   ├── evaluate.py     # metrics harness (python -m finagent.evaluate)
│   ├── models.py       # Pydantic contracts (LLM schemas use extra="forbid")
│   ├── render.py       # markdown report
│   ├── api.py          # FastAPI app
│   ├── cli.py          # `finagent` entry point
│   ├── llm.py          # Claude client with strict structured outputs + offline fallback
│   ├── data.py         # universe loader
│   ├── data_gen.py     # deterministic synthetic data generator
│   └── tools/          # ratios, dcf, peers, risk, sentiment
├── data/               # financials.csv, companies.json, news.json
├── tests/              # 20 offline tests: tools math, grounding, graph routing, API, CLI
├── Dockerfile  Makefile  pyproject.toml  .github/workflows/ci.yml
```

## Roadmap

- Async graph execution (`ainvoke`) with true concurrent LLM calls in the analyst fan-out
- Replace the synthetic universe with an adapter for filings data (XBRL), keeping the evidence contract
- LLM-judge pass for qualitative claims (non-numeric groundedness) alongside the numeric checker
- Scenario DCF (bull/base/bear) feeding the target range, with the scenario table as evidence
- Postgres checkpointer and a Redis cache for tool outputs in multi-worker deployments
- Streaming node events to the API (`astream_events`) for a live research UI

## License

MIT, see [LICENSE](LICENSE). All companies, figures and headlines are fictional.
