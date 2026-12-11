"""FastAPI service: run research (blocking or streamed), inspect traces and the agent graph."""
from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .data import InsufficientDataError, UnknownTickerError
from .graph import AnalystError, ResearchService
from .models import ResearchReport, RunTrace

log = logging.getLogger(__name__)


class ResearchRequest(BaseModel):
    # letters, digits, '.' and '-' only (e.g. BRK.B); anything else is rejected with 422 before any work
    ticker: str = Field(min_length=1, max_length=10, pattern=r"^\s*[A-Za-z0-9][A-Za-z0-9.\-]{0,9}\s*$",
                        examples=["NOVQ"])


@lru_cache(maxsize=1)
def get_service() -> ResearchService:
    return ResearchService(checkpoint_path=os.getenv("FINAGENT_CHECKPOINT_DB") or None)


app = FastAPI(title="FinAgent Research", version=__version__,
              description="LangGraph multi-agent equity research with grounded, citation-checked reports.")


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, UnknownTickerError):
        return HTTPException(status_code=404, detail=f"unknown ticker {exc.args[0]}")
    if isinstance(exc, InsufficientDataError):
        return HTTPException(status_code=422, detail={"ticker": exc.ticker, "problems": exc.problems})
    if isinstance(exc, AnalystError):
        log.error("run failed in %s: %r", exc.node, exc.cause)
        return HTTPException(status_code=503, detail=f"{exc.node} analysis failed; try again later")
    raise exc


@app.get("/health")
def health() -> dict:
    svc = get_service()
    return {"status": "ok", "version": __version__, "llm_mode": svc.llm.mode,
            "checkpointer": svc.checkpointer_kind, "companies": len(svc.universe.companies)}


@app.get("/companies")
def companies() -> list[dict]:
    svc = get_service()
    return [{"ticker": c.ticker, "name": c.name, "sector": c.sector, "industry": c.industry,
             "price": c.price, "peers": list(c.peers)} for c in svc.universe.companies.values()]


@app.post("/research", response_model=ResearchReport)
async def research(req: ResearchRequest) -> ResearchReport:
    """Runs the async graph (`ainvoke`): the request does not hold a worker thread while LLM calls are in
    flight, and the analyst fan-out awaits them concurrently."""
    try:
        return await get_service().arun(req.ticker)
    except (UnknownTickerError, InsufficientDataError, AnalystError) as exc:
        raise _http_error(exc) from exc


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@app.post("/research/stream")
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """Server-Sent Events from `astream_events`: run_start, node_start/node_end per graph node (with timings
    and a compact summary), then `report` with the full ResearchReport, or `error`. Bad tickers and
    unusable data fail with a normal 404/422 before the stream opens."""
    svc = get_service()
    try:
        svc.universe.require_valuable(req.ticker)
    except (UnknownTickerError, InsufficientDataError) as exc:
        raise _http_error(exc) from exc

    async def events() -> AsyncIterator[str]:
        try:
            async for ev in svc.astream(req.ticker):
                yield _sse(ev["event"], ev)
        except AnalystError as exc:
            log.error("streamed run failed in %s: %r", exc.node, exc.cause)
            yield _sse("error", {"event": "error", "detail": f"{exc.node} analysis failed"})
        except Exception:  # never leak a traceback into the stream
            log.exception("streamed run failed")
            yield _sse("error", {"event": "error", "detail": "internal error"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/trace/{run_id}", response_model=RunTrace)
def trace(run_id: str) -> RunTrace:
    t = get_service().trace(run_id)
    if t is None:
        raise HTTPException(status_code=404, detail=f"no completed run {run_id}")
    return t


@app.get("/graph", response_class=PlainTextResponse)
def graph() -> str:
    return get_service().mermaid()
