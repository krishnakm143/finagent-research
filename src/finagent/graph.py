"""LangGraph wiring: Planner -> {Fundamentals | Risk | News} (parallel) -> Synthesizer <-> Critic -> Finalize.

State is kept JSON-serialisable (plain dicts) so any checkpointer can persist it. Each run is a
checkpoint thread keyed by its run id; per-node timings are accumulated in state via a reducer, so the
trace of any past run can be rebuilt from the checkpointer alone.
"""
from __future__ import annotations

import operator
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agents import Agents, route_after_critic
from .data import Universe, load_universe
from .llm import LLMClient
from .models import NodeSpan, ResearchReport, RunTrace

ANALYSTS = ("fundamentals", "risk", "news")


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
    report: dict


def _timed(name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
    def node(state: dict) -> dict:
        t0 = time.perf_counter()
        update = fn(state)
        t1 = time.perf_counter()
        span = NodeSpan(node=name, round=state.get("drafts", 0),
                        started_ms=round((time.time() - (t1 - t0) - state["started_at"]) * 1000, 3),
                        duration_ms=round((t1 - t0) * 1000, 3))
        return {**update, "spans": [span.model_dump()], "path": [name]}

    node.__name__ = name
    return node


def make_checkpointer(path: str | Path | None = None) -> tuple[Any, str]:
    """SqliteSaver when langgraph-checkpoint-sqlite is importable (file at `path`, else in-memory DB),
    otherwise LangGraph's MemorySaver."""
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        return MemorySaver(), "memory"
    conn = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
    return SqliteSaver(conn), "sqlite"


def build_graph(agents: Agents, checkpointer: Any | None = None):
    g = StateGraph(ResearchState)
    g.add_node("planner", _timed("planner", agents.planner))
    for name in ANALYSTS:
        g.add_node(name, _timed(name, getattr(agents, name)))
    g.add_node("synthesizer", _timed("synthesizer", agents.synthesizer))
    g.add_node("critic", _timed("critic", agents.critic))
    g.add_node("finalize", _timed("finalize", agents.finalize))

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
                 checkpoint_path: str | Path | None = None):
        self.universe = universe or load_universe()
        self.llm = llm or LLMClient()
        self.checkpointer, self.checkpointer_kind = make_checkpointer(checkpoint_path)
        self.graph = build_graph(Agents(self.universe, self.llm), self.checkpointer)

    def run(self, ticker: str, run_id: str | None = None, fault_rounds: int = 0) -> ResearchReport:
        company = self.universe.company(ticker)  # raises UnknownTickerError early
        run_id = run_id or uuid.uuid4().hex[:12]
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 25}
        final = self.graph.invoke(
            {"run_id": run_id, "ticker": company.ticker, "started_at": time.time(), "fault_rounds": fault_rounds},
            config,
        )
        return ResearchReport.model_validate(final["report"])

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
