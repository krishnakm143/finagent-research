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
- **Async graph execution**: `ResearchService.arun` runs the same topology with `ainvoke`. LLM nodes await `AsyncAnthropic` / `httpx.AsyncClient`, the CPU-bound analysts run in worker threads, and `arun_many` multiplexes many runs on one event loop with a concurrency cap.
- **Live node streaming**: `POST /research/stream` (Server-Sent Events) and `finagent research TICKR --stream`, built on `astream_events(version="v2")`.
- **Failure handling**: unusable data is rejected up front (`422`). A failing or hanging `risk`/`news` analyst degrades the report (listed in `failed_analysts`, never rated buy). A failing `fundamentals` analyst ends the run with a clean `503`.
- **Prompt-injection guards**: third-party text (headlines, descriptions) is sanitised and fenced in prompts. LLM free text that the numeric critic does not check (news themes, reviewer notes) is rejected if it carries numbers or links.
- FastAPI service, a CLI, Docker (non-root, healthcheck), CI on Python 3.11 and 3.12 (both checkpointer backends), and a 133-test offline suite including negative and adversarial cases.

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
LLM_OFFLINE=1 finagent research BRMB --stream    # async graph, node events printed live to stderr
LLM_OFFLINE=1 finagent eval
python -m finagent.bench --llm-ms 100             # sync vs async latency, simulated LLM latency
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
| `POST` | `/research` | `{"ticker": "NOVQ"}` runs the async graph (`ainvoke`) and returns a `ResearchReport` |
| `POST` | `/research/stream` | same body; Server-Sent Events: `run_start`, `node_start`/`node_end` per node (timing plus a small summary), then `report` (or `error`) |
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
curl -sN -X POST localhost:8000/research/stream -H 'content-type: application/json' -d '{"ticker":"GRWD"}'
```

Errors: `404` unknown ticker; `422` malformed ticker (letters, digits, `.` and `-`, at most 10 characters) or data that cannot
support a valuation (the body lists the problems, for example `no financial statements on file`); `503` when the
required fundamentals analyst fails (no internal details are returned). For the stream, `404`/`422` are returned before
the stream opens; a failure mid-run arrives as an `error` event.

Environment: `FINAGENT_ANALYST_TIMEOUT_S` (default 30) bounds each analyst in the async graph;
`FINAGENT_SIMULATED_LLM_MS` adds a fixed sleep to every offline LLM call, for benchmarking only.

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

## Sync vs async execution (measured)

`python -m finagent.bench --llm-ms 100 --repeats 5`, offline. Every LLM call sleeps 100 ms to stand in for network
latency; outputs are identical to plain offline mode. A run makes 4 LLM calls (planner, news, synthesizer, critic),
and only `news` sits in the analyst fan-out. Median of 5 repeats on a 4-core Linux VM, Python 3.12:

| Scenario | Median ms |
|---|---|
| single run, sync `invoke` | 425.6 |
| single run, async `ainvoke` | 428.5 |
| single run, async `astream_events` | 435.0 |
| 6 tickers, sync, one after another | 2586.8 |
| 6 tickers, sync, 6-thread pool | 531.2 |
| 6 tickers, async `arun_many` (one event loop) | 511.2 |

With `--llm-ms 0` (pure CPU), the same 6-ticker batch took 131.7 ms sequential, 181.9 ms on a 6-thread pool and
125.0 ms with `arun_many`. A single run was 32.0 ms sync and 38.1 ms async (event-loop and thread hand-off overhead).

**How to read this.** Async does **not** make a single run faster. LangGraph's sync runner already executes one
superstep's branches on a thread pool, and the chain planner → analysts → synthesizer → critic is sequential. Async
pays off when many runs are in flight: it matches a thread pool on a batch (about 5x faster than running the 6
tickers one by one) on a single event loop, without one thread per in-flight LLM call. It also enables the live
stream, which added 6.5 ms per run over `ainvoke` at 100 ms latency and 3.7 ms at 0 ms. The real-provider numbers will depend on the provider's latency
and rate limits; these were measured offline only.

## Robustness and adversarial testing

The suite (`tests/test_negative_data.py`, `tests/test_adversarial.py`, `tests/test_async_stream.py`) runs offline.
A `FakeLLM` plays the model so that injected or hallucinated outputs are reproducible. It covers:

- **Bad input**: unknown and garbage tickers (`../../etc/passwd`, `<script>`, null bytes, wrong JSON types), reused
  or malformed run ids.
- **Missing fundamentals and divide-by-zero**: no statements, one fiscal year, zero or NaN shares, zero price, zero
  revenue, zero interest expense, zero or negative equity, negative EBIT, no headlines.
- **Prompt injection** in a headline (fake closing tags, control and zero-width characters, URLs). A model that
  obeys the injection on every round is still caught and surfaced, not approved.
- **Hallucinated numbers** in many disguises: `6.2 billion`, `45 percent`, `150bps`, `US$99`, `$383k`, fullwidth
  digits, a zero-width space inside a number, `2,050` and `2050 million`, a sign flip, a true number cited against
  the wrong evidence, an empty thesis, an inverted or NaN target range.
- **Failing analysts**: risk or news raising (sync and async), fundamentals raising, a news analyst hanging past the
  async timeout.
- **Async parity**: the async graph produces exactly the same report as the sync graph for every ticker.

Bugs these tests exposed, all fixed:

- A missing revenue CAGR (one fiscal year of data) became the 15% growth cap, because `min(0.15, nan)` is `0.15`. That inflated BRMB's DCF value from $38.82 to $53.85.
- Zero shares or a zero price crashed with `ZeroDivisionError`. Zero revenue crashed in `statistics.pstdev`. A ticker with no statements crashed with `ValueError` (HTTP 500). These now return a clean `422`.
- Zero or negative shareholders' equity produced **no** leverage flag. It is now a high-severity flag.
- The checker missed numbers whose unit was written as a word, and skipped `2,050` and `2050 million` as fiscal years.
  Fullwidth digits and zero-width characters could split a fabricated number into harmless-looking fragments.
- A draft with an empty thesis scored as 100% grounded (zero claims).
- Re-running with an existing `run_id` appended to the old checkpoint thread and treated the new run as a revision.
- LLM news themes and reviewer notes reached the report without any check.
- Unfilled clauses rendered as `Revenue compounded at n/a ... peer median of GRWD, KSTL`.

Known limits: numbers spelled out in words (`thirty percent`) are not extracted. The injection defences are tested
against a scripted fake model, not a real one. How Claude or a Groq model actually responds to injected headlines needs
an API key to verify.

## Design decisions and trade-offs

- **Evidence registry as the contract.** Analysts emit `Evidence(id, tool, label, value, unit)` and the Synthesizer must cite ids. This makes groundedness a mechanical check instead of an LLM-judge opinion. The cost is that the report can only say what the tools compute, which is the point.
- **Precision-aware tolerance.** `31%` is accepted for 30.54% because the text claims 0-decimal precision. `31.5%` is rejected. This tolerates natural LLM rounding without letting perturbed numbers through.
- **Strict citation semantics.** A number that matches *some* evidence, but not the evidence the bullet cites, counts as ungrounded (`miscited_number`). Loose matching would hide citation errors.
- **Deterministic critic with an LLM only for notes.** Rule checks (numbers, rating vs DCF upside, target vs DCF range) decide routing. The LLM adds qualitative reviewer notes but cannot approve an ungrounded draft.
- **Bounded loop with a visible failure.** After 2 revisions the graph finalises anyway and lists `unresolved_issues`. Failure stays visible instead of looping until timeout.
- **One business-logic path, two runtimes.** Each LLM node is written once as an `LLMCall` (request plus continuation); the sync and async graphs only differ in which client method awaits it, so they cannot drift (a parity test checks every ticker).
- **Degrade optional analysts, fail on required ones.** Risk and news gaps are visible in the report and block a buy rating; without fundamentals there is no valuation, so the run fails cleanly instead of guessing.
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
│   ├── bench.py        # sync vs async latency benchmark (python -m finagent.bench)
│   ├── models.py       # Pydantic contracts (LLM schemas use extra="forbid")
│   ├── render.py       # markdown report
│   ├── api.py          # FastAPI app
│   ├── cli.py          # `finagent` entry point
│   ├── llm.py          # Claude client with strict structured outputs + offline fallback
│   ├── data.py         # universe loader
│   ├── data_gen.py     # deterministic synthetic data generator
│   └── tools/          # ratios, dcf, peers, risk, sentiment
├── data/               # financials.csv, companies.json, news.json
├── tests/              # 133 offline tests: tools, grounding, graph, API, CLI, negative/adversarial, async/streaming
├── Dockerfile  Makefile  pyproject.toml  .github/workflows/ci.yml
```

## Roadmap

- Replace the synthetic universe with an adapter for filings data (XBRL), keeping the evidence contract
- LLM-judge pass for qualitative claims (non-numeric groundedness) alongside the numeric checker
- Scenario DCF (bull/base/bear) feeding the target range, with the scenario table as evidence
- Postgres checkpointer and a Redis cache for tool outputs in multi-worker deployments
- A live research UI on top of `/research/stream`
- Token-level streaming of the synthesizer's draft (the stream currently carries node events)

Done: async graph execution (`ainvoke`, `arun_many`) and streaming node events to the API (`astream_events`).

## License

MIT, see [LICENSE](LICENSE). All companies, figures and headlines are fictional.
