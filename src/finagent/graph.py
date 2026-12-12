"""LangGraph wiring: Planner -> {Fundamentals | Risk | News} (parallel) -> Synthesizer <-> Critic -> Finalize.

State is kept JSON-serialisable (plain dicts) so any checkpointer can persist it. Each run is a
checkpoint thread keyed by its run id; per-node timings are accumulated in state via a reducer, so the
trace of any past run can be rebuilt from the checkpointer alone.

The same topology is compiled twice over one checkpointer: a sync graph (`run` -> `invoke`) and an async
graph (`arun` -> `ainvoke`, `astream` -> `astream_events`) whose LLM nodes await the async client. Both
write identical state, so `/trace` works for either.

Analyst failures: `risk` and `news` are optional. If one raises (or, in the async graph, exceeds
FINAGENT_ANALYST_TIMEOUT_S) the run continues without it, the report lists it in `failed_analysts`, and the
critic refuses a buy rating. `fundamentals` is required (no valuation without it): its failure ends the run
with `AnalystError`.
"""
from __future__ import annotations

import asyncio
import logging
import math
import operator
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agents import Agents, route_after_critic
from .data import Universe, load_universe
from .llm import LLMClient
from .models import NodeSpan, ResearchReport, RunTrace

log = logging.getLogger(__name__)

ANALYSTS = ("fundamentals", "risk", "news")
OPTIONAL_ANALYSTS = ("risk", "news")
NODES = ("planner", *ANALYSTS, "synthesizer", "critic", "finalize")
_FROM_ENV: Any = object()
RUN_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


class AnalystError(RuntimeError):
    """A required analyst failed, so no report can be produced."""

    def __init__(self, node: str, cause: BaseException):
        self.node, self.cause = node, cause
        super().__init__(f"{node} analyst failed: {type(cause).__name__}")


class RunIdError(ValueError):
    pass


def analyst_timeout_s() -> float | None:
    try:
        v = float(os.getenv("FINAGENT_ANALYST_TIMEOUT_S", "30") or 0)
    except ValueError:
        return 30.0
    return v if math.isfinite(v) and v > 0 else None


def degraded_update(name: str) -> dict:
    """State written in place of an optional analyst's output when it fails."""
    if name == "risk":
        return {"risk_flags": [], "failed": [name]}
    if name == "news":
        return {"news": {"score": 0.0, "events": [], "themes": ["news analysis unavailable"],
                         "narrative": "News analysis was unavailable for this run."}, "failed": [name]}
    raise ValueError(name)


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


class ResearchState(TypedDict, total=False):
    run_id: str
    ticker: str
    started_at: float
    fault_rounds: int
    plan: dict
    evidence: Annotated[dict, merge_dicts]
    fundamentals: dict
    risk_flags: list
    news: dict
    draft: dict
    drafts: int
    critique: dict
    critiques: Annotated[list, operator.add]
    spans: Annotated[list, operator.add]
    path: Annotated[list, operator.add]
    failed: Annotated[list, operator.add]
    report: dict


def _on_failure(name: str, exc: BaseException) -> dict:
    if name in OPTIONAL_ANALYSTS:
        log.warning("%s analyst failed (%s: %s); continuing without it", name, type(exc).__name__, exc)
        return degraded_update(name)
    if name in ANALYSTS:
        raise AnalystError(name, exc) from exc
    raise exc


def _span(name: str, state: dict, t0: float, t1: float, note: str = "") -> dict:
    return NodeSpan(node=name, round=state.get("drafts", 0),
                    started_ms=round((time.time() - (t1 - t0) - state["started_at"]) * 1000, 3),
                    duration_ms=round((t1 - t0) * 1000, 3), note=note).model_dump()


def _timed(name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
    def node(state: dict) -> dict:
        t0, note = time.perf_counter(), ""
        try:
            update = fn(state)
        except Exception as exc:
            update, note = _on_failure(name, exc), f"failed: {type(exc).__name__}"
        t1 = time.perf_counter()
        return {**update, "spans": [_span(name, state, t0, t1, note)], "path": [name]}

    node.__name__ = name
    return node


def _atimed(name: str, fn: Callable[[dict], Awaitable[dict]], timeout: float | None = None
            ) -> Callable[[dict], Awaitable[dict]]:
    async def node(state: dict) -> dict:
        t0, note = time.perf_counter(), ""
        try:
            update = await (asyncio.wait_for(fn(state), timeout) if timeout else fn(state))
        except Exception as exc:  # includes TimeoutError from wait_for; CancelledError propagates
            update, note = _on_failure(name, exc), f"failed: {type(exc).__name__}"
        t1 = time.perf_counter()
        return {**update, "spans": [_span(name, state, t0, t1, note)], "path": [name]}

    node.__name__ = name
    return node


def _threaded_sqlite_saver_cls():
    """SqliteSaver whose async methods run the sync ones in a worker thread.

    The stock SqliteSaver raises NotImplementedError from every async method, and AsyncSqliteSaver binds an
    aiosqlite connection to one event loop. Delegating keeps ONE connection and ONE database for the sync
    and async graphs, so a run started with `ainvoke` can be traced with `get_state` and vice versa."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    class ThreadedSqliteSaver(SqliteSaver):
        async def aget_tuple(self, config):
            return await asyncio.to_thread(self.get_tuple, config)

        async def alist(self, config, *, filter=None, before=None, limit=None):
            items = await asyncio.to_thread(
                lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
            for item in items:
                yield item

        async def aput(self, config, checkpoint, metadata, new_versions):
            return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

        async def aput_writes(self, config, writes: Sequence, task_id: str, task_path: str = ""):
            return await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

        async def adelete_thread(self, thread_id: str) -> None:
            return await asyncio.to_thread(self.delete_thread, thread_id)

    return ThreadedSqliteSaver


def make_checkpointer(path: str | Path | None = None) -> tuple[Any, str]:
    """SqliteSaver (sync + async) when langgraph-checkpoint-sqlite is importable (file at `path`, else an
    in-memory DB), otherwise LangGraph's MemorySaver (which supports both natively)."""
    try:
        import sqlite3

        saver_cls = _threaded_sqlite_saver_cls()
    except ImportError:
        return MemorySaver(), "memory"
    conn = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
    return saver_cls(conn), "sqlite"


def build_graph(agents: Agents, checkpointer: Any | None = None, *, use_async: bool = False,
                analyst_timeout: float | None = None):
    """Compile the research graph. `use_async=True` wires the async node twins (for ainvoke/astream_events);
    `analyst_timeout` (seconds) bounds each analyst in the async graph."""
    g = StateGraph(ResearchState)
    if use_async:
        for name in NODES:
            fn = getattr(agents, "a" + name, None)
            if fn is None:  # finalize is pure and fast: run it inline
                sync_fn = getattr(agents, name)

                async def fn(state, _f=sync_fn):
                    return _f(state)
            g.add_node(name, _atimed(name, fn, analyst_timeout if name in ANALYSTS else None))
    else:
        for name in NODES:
            g.add_node(name, _timed(name, getattr(agents, name)))

    g.add_edge(START, "planner")
    for name in ANALYSTS:  # fan-out: the three analysts run in the same superstep
        g.add_edge("planner", name)
    g.add_edge(list(ANALYSTS), "synthesizer")  # fan-in: waits for all analysts
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"synthesizer": "synthesizer", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


class ResearchService:
    """Facade used by the API, CLI and evaluator."""

    def __init__(self, universe: Universe | None = None, llm: LLMClient | None = None,
                 checkpoint_path: str | Path | None = None, agents: Agents | None = None,
                 analyst_timeout: float | None = _FROM_ENV):
        self.universe = universe or load_universe()
        self.llm = llm or LLMClient()
        self.checkpointer, self.checkpointer_kind = make_checkpointer(checkpoint_path)
        self.agents = agents or Agents(self.universe, self.llm)
        self.analyst_timeout = analyst_timeout_s() if analyst_timeout is _FROM_ENV else analyst_timeout
        self.graph = build_graph(self.agents, self.checkpointer)
        self.agraph = build_graph(self.agents, self.checkpointer, use_async=True,
                                  analyst_timeout=self.analyst_timeout)

    def _prepare(self, ticker: str, run_id: str | None, fault_rounds: int) -> tuple[dict, dict]:
        """Validate before any graph work: unknown ticker, unusable data, malformed or reused run id."""
        company = self.universe.require_valuable(ticker)  # UnknownTickerError / InsufficientDataError
        if run_id is None:
            run_id = uuid.uuid4().hex[:12]
        elif not RUN_ID.match(run_id):
            raise RunIdError(f"run_id must match {RUN_ID.pattern}")
        elif self.state(run_id):
            # the reducers would append to the old thread's spans/critiques and `drafts` would carry over,
            # silently turning a fresh run into a "revision" of the previous one
            raise RunIdError(f"run_id {run_id!r} already exists")
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 25}
        inputs = {"run_id": run_id, "ticker": company.ticker, "started_at": time.time(),
                  "fault_rounds": max(0, int(fault_rounds))}
        return inputs, config

    def run(self, ticker: str, run_id: str | None = None, fault_rounds: int = 0) -> ResearchReport:
        inputs, config = self._prepare(ticker, run_id, fault_rounds)
        final = self.graph.invoke(inputs, config)
        return ResearchReport.model_validate(final["report"])

    async def arun(self, ticker: str, run_id: str | None = None, fault_rounds: int = 0) -> ResearchReport:
        """Async run: the analyst fan-out awaits its LLM call while the CPU analysts run in threads."""
        inputs, config = self._prepare(ticker, run_id, fault_rounds)
        final = await self.agraph.ainvoke(inputs, config)
        return ResearchReport.model_validate(final["report"])

    async def arun_many(self, tickers: Sequence[str], concurrency: int = 8, **kw) -> list[ResearchReport]:
        """Several runs on one event loop, at most `concurrency` in flight (LLM rate limits)."""
        sem = asyncio.Semaphore(max(1, concurrency))

        async def one(t: str) -> ResearchReport:
            async with sem:
                return await self.arun(t, **kw)

        return list(await asyncio.gather(*(one(t) for t in tickers)))

    async def astream(self, ticker: str, run_id: str | None = None, fault_rounds: int = 0
                      ) -> AsyncIterator[dict]:
        """Node lifecycle events from `astream_events(version="v2")`, then the final report.

        Yields {"event": "run_start" | "node_start" | "node_end" | "report", ...}. Only events whose name is a
        graph node are forwarded (LangGraph's internal channel writers are dropped), and node_end carries a
        small summary instead of the whole state update."""
        inputs, config = self._prepare(ticker, run_id, fault_rounds)
        rid = inputs["run_id"]
        yield {"event": "run_start", "run_id": rid, "ticker": inputs["ticker"], "llm_mode": self.llm.mode}
        final: dict | None = None
        async for ev in self.agraph.astream_events(inputs, config, version="v2"):
            name, kind = ev.get("name"), ev.get("event")
            if name == "LangGraph" and kind == "on_chain_end" and not ev.get("parent_ids"):
                final = ev["data"].get("output")
                continue
            if name not in NODES or ev.get("metadata", {}).get("langgraph_node") != name:
                continue
            if kind == "on_chain_start":
                yield {"event": "node_start", "node": name, "run_id": rid}
            elif kind == "on_chain_end":
                yield {"event": "node_end", "node": name, "run_id": rid,
                       **node_summary(name, ev["data"].get("output") or {})}
        if not final or "report" not in final:
            values = self.state(rid) or {}
            final = values
        yield {"event": "report", "run_id": rid, "report": final["report"]}

    def state(self, run_id: str) -> dict | None:
        snap = self.graph.get_state({"configurable": {"thread_id": run_id}})
        return snap.values or None

    def trace(self, run_id: str) -> RunTrace | None:
        values = self.state(run_id)
        if not values or "report" not in values:
            return None
        spans = [NodeSpan.model_validate(s) for s in values.get("spans", [])]
        total = max((s.started_ms + s.duration_ms for s in spans), default=0.0)
        return RunTrace(run_id=run_id, ticker=values["ticker"], llm_mode=self.llm.mode, total_ms=round(total, 3),
                        revision_rounds=values.get("drafts", 1) - 1, path=values.get("path", []), spans=spans,
                        critiques=values.get("critiques", []))

    def supersteps(self, run_id: str) -> list[tuple[str, ...]]:
        """Pending node sets per checkpoint, oldest first (shows the parallel fan-out)."""
        hist = list(self.graph.get_state_history({"configurable": {"thread_id": run_id}}))
        return [tuple(sorted(s.next)) for s in reversed(hist) if s.next]

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


def node_summary(name: str, update: dict) -> dict:
    """Compact, UI-friendly view of a node's state update (no evidence dumps, no prompts)."""
    span = (update.get("spans") or [{}])[-1]
    out: dict[str, Any] = {"round": span.get("round", 0), "duration_ms": span.get("duration_ms")}
    if span.get("note"):
        out["note"] = span["note"]
    if update.get("failed"):
        out["failed"] = True
    if name == "planner" and "plan" in update:
        out.update({k: update["plan"][k] for k in ("wacc", "terminal_growth", "near_term_growth")})
    elif name in ANALYSTS:
        out["evidence_items"] = len(update.get("evidence", {}))
        if name == "fundamentals" and "fundamentals" in update:
            out["upside"] = update["fundamentals"]["upside"]
        elif name == "risk":
            out["flags"] = [f["code"] for f in update.get("risk_flags", [])]
        elif name == "news" and "news" in update:
            out["sentiment"] = update["news"]["score"]
    elif name == "synthesizer" and "draft" in update:
        out.update({"draft": update.get("drafts"), "rating": update["draft"]["rating"]})
    elif name == "critic" and "critique" in update:
        c = update["critique"]
        out.update({"issues": len(c["issues"]), "groundedness": c["groundedness"]["rate"]})
    elif name == "finalize" and "report" in update:
        out.update({"rating": update["report"]["rating"]})
    return out
