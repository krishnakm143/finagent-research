"""Latency benchmark: sync graph (`invoke`) vs async graph (`ainvoke`), single runs and a batch.

`python -m finagent.bench --llm-ms 100` runs offline with every LLM call sleeping `--llm-ms` milliseconds
(time.sleep in the sync client, asyncio.sleep in the async one), which stands in for network latency without
an API key. Outputs are identical to plain offline mode; only timings change. Each run makes 4 LLM calls
(planner, news, synthesizer, critic), and only `news` sits in the parallel analyst fan-out.

Note on what this measures: LangGraph's sync runner already executes one superstep's branches on a thread
pool, so a single sync run is not slower than a single async run. The async graph's gains are a batch of
runs multiplexed on one event loop (no thread per in-flight LLM call) and live streaming.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from .graph import ResearchService
from .llm import LLMClient


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def bench(llm_ms: float = 100.0, repeats: int = 3) -> dict:
    svc = ResearchService(llm=LLMClient(offline=True, simulated_latency_ms=llm_ms), analyst_timeout=None)
    tickers = list(svc.universe.companies)
    svc.run(tickers[0])  # warm caches / imports
    asyncio.run(svc.arun(tickers[0]))

    sync_single, async_single, stream_single = [], [], []
    for _ in range(repeats):
        for t in tickers:
            t0 = time.perf_counter()
            svc.run(t)
            sync_single.append(_ms(t0))
            t0 = time.perf_counter()
            asyncio.run(svc.arun(t))
            async_single.append(_ms(t0))

            async def consume(ticker: str = t) -> None:
                async for _ in svc.astream(ticker):
                    pass

            t0 = time.perf_counter()
            asyncio.run(consume())
            stream_single.append(_ms(t0))

    batch_seq, batch_threads, batch_async = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for t in tickers:
            svc.run(t)
        batch_seq.append(_ms(t0))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(tickers)) as pool:
            list(pool.map(svc.run, tickers))
        batch_threads.append(_ms(t0))
        t0 = time.perf_counter()
        asyncio.run(svc.arun_many(tickers, concurrency=len(tickers)))
        batch_async.append(_ms(t0))

    med = lambda xs: round(statistics.median(xs), 1)  # noqa: E731
    return {
        "simulated_llm_ms": llm_ms, "llm_calls_per_run": 4, "tickers": len(tickers), "repeats": repeats,
        "single_run_ms": {"sync_invoke": med(sync_single), "async_ainvoke": med(async_single),
                          "async_astream_events": med(stream_single)},
        "batch_of_all_tickers_ms": {"sync_sequential": med(batch_seq),
                                    f"sync_threadpool_{len(tickers)}": med(batch_threads),
                                    "async_gather": med(batch_async)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark sync vs async graph execution offline")
    p.add_argument("--llm-ms", type=float, default=100.0, help="simulated latency per LLM call (ms)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    r = bench(a.llm_ms, max(1, a.repeats))
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    print(f"Simulated LLM latency {r['simulated_llm_ms']:.0f} ms x {r['llm_calls_per_run']} calls/run, "
          f"{r['tickers']} tickers, median of {r['repeats']} repeats")
    for section in ("single_run_ms", "batch_of_all_tickers_ms"):
        print(f"  {section}")
        for k, v in r[section].items():
            print(f"    {k:<24}{v:>10.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
