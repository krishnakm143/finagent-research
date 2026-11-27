"""FastAPI service: run research, inspect traces and the agent graph."""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .data import UnknownTickerError
from .graph import ResearchService
from .models import ResearchReport, RunTrace


class ResearchRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, examples=["NOVQ"])


@lru_cache(maxsize=1)
def get_service() -> ResearchService:
    return ResearchService(checkpoint_path=os.getenv("FINAGENT_CHECKPOINT_DB") or None)


app = FastAPI(title="FinAgent Research", version=__version__,
              description="LangGraph multi-agent equity research with grounded, citation-checked reports.")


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
def research(req: ResearchRequest) -> ResearchReport:
    try:
        return get_service().run(req.ticker)
    except UnknownTickerError as exc:
        raise HTTPException(status_code=404, detail=f"unknown ticker {exc.args[0]}") from exc


@app.get("/trace/{run_id}", response_model=RunTrace)
def trace(run_id: str) -> RunTrace:
    t = get_service().trace(run_id)
    if t is None:
        raise HTTPException(status_code=404, detail=f"no completed run {run_id}")
    return t


@app.get("/graph", response_class=PlainTextResponse)
def graph() -> str:
    return get_service().mermaid()
