"""Async graph (ainvoke), concurrent analyst fan-out, astream_events streaming, SSE API, async LLM client."""
import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from finagent.agents import Agents
from finagent.api import app
from finagent.data import load_universe
from finagent.graph import ANALYSTS, NODES, ResearchService
from finagent.llm import LLMClient
from finagent.models import CriticReview

client = TestClient(app)


def _strip(report) -> dict:
    d = report.model_dump()
    d.pop("run_id")
    return d


def test_async_graph_matches_sync_graph_for_every_ticker(service):
    for t in service.universe.companies:
        assert _strip(asyncio.run(service.arun(t))) == _strip(service.run(t)), t
    r = asyncio.run(service.arun("CRSN", fault_rounds=1))  # the revision loop behaves the same too
    assert r.revision_rounds == 1 and not r.unresolved_issues


class SlowAnalysts(Agents):
    """Every analyst takes 0.3 s: CPU-style (blocking) for fundamentals/risk, I/O-style (await) for news."""

    def fundamentals(self, state):
        time.sleep(0.3)
        return super().fundamentals(state)

    def risk(self, state):
        time.sleep(0.3)
        return super().risk(state)

    async def anews(self, state):
        await asyncio.sleep(0.3)
        return await super().anews(state)


def test_analyst_fan_out_runs_concurrently_in_the_async_graph():
    u, llm = load_universe(), LLMClient(offline=True)
    svc = ResearchService(universe=u, llm=llm, agents=SlowAnalysts(u, llm))
    t0 = time.perf_counter()
    r = asyncio.run(svc.arun("NOVQ", run_id="async-fanout"))
    wall = time.perf_counter() - t0
    spans = {s.node: s for s in svc.trace(r.run_id).spans if s.node in ANALYSTS}
    starts = [s.started_ms for s in spans.values()]
    ends = [s.started_ms + s.duration_ms for s in spans.values()]
    assert max(starts) < min(ends)  # all three analyst windows overlap
    assert wall < 0.75, wall  # ~0.3 s concurrent, not ~0.9 s sequential


def test_arun_many_overlaps_llm_latency_across_runs():
    svc = ResearchService(llm=LLMClient(offline=True, simulated_latency_ms=50))
    tickers = list(svc.universe.companies)
    t0 = time.perf_counter()
    reports = asyncio.run(svc.arun_many(tickers, concurrency=len(tickers)))
    wall = time.perf_counter() - t0
    assert [r.ticker for r in reports] == tickers
    # 6 runs x 4 sequential LLM calls x 50 ms = 1.2 s if run one after another
    assert wall < 0.8, wall


def test_astream_emits_ordered_node_events_and_the_final_report(service):
    async def collect():
        return [e async for e in service.astream("BRMB", run_id="stream-1")]

    events = asyncio.run(collect())
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "report" and kinds.count("report") == 1
    started = [e["node"] for e in events if e["event"] == "node_start"]
    ended = [e["node"] for e in events if e["event"] == "node_end"]
    assert set(started) == set(ended) == set(NODES)
    def at(kind, node):
        return next(i for i, e in enumerate(events) if e["event"] == kind and e.get("node") == node)

    for node in NODES:  # every node starts before it ends
        assert at("node_start", node) < at("node_end", node)
    synth_start = next(i for i, e in enumerate(events) if e == {"event": "node_start", "node": "synthesizer",
                                                                 "run_id": "stream-1"})
    for a in ANALYSTS:  # fan-in: all analysts finish before the synthesizer starts
        assert next(i for i, e in enumerate(events) if e["event"] == "node_end" and e["node"] == a) < synth_start
    critic = next(e for e in events if e["event"] == "node_end" and e["node"] == "critic")
    assert critic["groundedness"] == 1.0 and critic["issues"] == 0 and critic["duration_ms"] >= 0
    report = events[-1]["report"]
    assert report["ticker"] == "BRMB" and report["run_id"] == "stream-1"
    assert service.trace("stream-1").path[-1] == "finalize"  # the streamed run is checkpointed like any other
    assert '"evidence":' not in json.dumps(events[:-1])  # node events stay small: no evidence dumps


# ---------------------------------------------------------------- API


def _sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_endpoint_sends_sse_events_then_report():
    with client.stream("POST", "/research/stream", json={"ticker": "kstl"}) as resp:
        assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    events = _sse(body)
    assert events[0][0] == "run_start" and events[-1][0] == "report"
    assert {d["node"] for e, d in events if e == "node_end"} == set(NODES)
    rep = events[-1][1]["report"]
    assert rep["ticker"] == "KSTL" and client.get(f"/trace/{rep['run_id']}").status_code == 200


@pytest.mark.parametrize("path", ["/research", "/research/stream"])
@pytest.mark.parametrize("body,status", [
    ({"ticker": "ZZZZ"}, 404),
    ({"ticker": ""}, 422),
    ({"ticker": "   "}, 422),
    ({"ticker": "A" * 11}, 422),
    ({"ticker": "../etc"}, 422),
    ({"ticker": "<script>"}, 422),
    ({"ticker": 123}, 422),
    ({"ticker": None}, 422),
    ({}, 422),
    ({"ticker": "NOVQ\nX"}, 422),
])
def test_bad_requests_fail_before_any_stream_opens(path, body, status):
    resp = client.post(path, json=body)
    assert resp.status_code == status, (body, resp.text)
    assert "text/event-stream" not in resp.headers.get("content-type", "")


def test_unusable_data_maps_to_422(monkeypatch, tmp_path):
    from helpers import make_universe

    import finagent.api as api
    svc = ResearchService(universe=make_universe(tmp_path, financials=lambda df: df[df.ticker != "BRMB"]),
                          llm=LLMClient(offline=True))
    monkeypatch.setattr(api, "get_service", lambda: svc)
    resp = client.post("/research", json={"ticker": "BRMB"})
    assert resp.status_code == 422 and "no financial statements" in str(resp.json()["detail"])


def test_required_analyst_failure_maps_to_503_without_leaking_internals(monkeypatch):
    import finagent.api as api

    class Boom(Agents):
        def fundamentals(self, state):
            raise RuntimeError("secret connection string")

    u, llm = load_universe(), LLMClient(offline=True)
    svc = ResearchService(universe=u, llm=llm, agents=Boom(u, llm))
    monkeypatch.setattr(api, "get_service", lambda: svc)
    resp = client.post("/research", json={"ticker": "BRMB"})
    assert resp.status_code == 503 and "secret" not in resp.text
    with client.stream("POST", "/research/stream", json={"ticker": "BRMB"}) as s:
        events = _sse("".join(s.iter_text()))
    assert events[-1][0] == "error" and "secret" not in json.dumps(events)


# ---------------------------------------------------------------- async LLM client (offline, mocked transport)


def _groq_client(monkeypatch, handler) -> LLMClient:
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")

    async def no_sleep(_):
        return None

    monkeypatch.setattr("finagent.llm.asyncio.sleep", no_sleep)
    return LLMClient(provider="groq", http_transport=httpx.MockTransport(handler))


def _ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


FALLBACK = CriticReview(notes=["fallback"])


def test_async_groq_retries_429_then_parses(monkeypatch):
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        return httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}) if len(seen) == 1 \
            else _ok('{"notes": ["from model"]}')

    llm = _groq_client(monkeypatch, handler)
    out = asyncio.run(llm.astructured("s", "p", CriticReview, lambda: FALLBACK))
    assert out.notes == ["from model"] and len(seen) == 2 and llm.stats.fallbacks == 0
    assert seen[0].headers["authorization"] == "Bearer test-key-not-real"


def test_async_groq_400_retries_with_json_object_mode(monkeypatch):
    modes = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        modes.append(body["response_format"]["type"])
        return httpx.Response(400) if len(modes) == 1 else _ok('{"notes": ["ok"]}')

    out = asyncio.run(_groq_client(monkeypatch, handler).astructured("s", "p", CriticReview, lambda: FALLBACK))
    assert modes == ["json_schema", "json_object"] and out.notes == ["ok"]


@pytest.mark.parametrize("handler", [
    lambda req: httpx.Response(503),                                  # persistent outage
    lambda req: _ok("not json at all"),                               # malformed output
    lambda req: _ok('{"notes": ["x"], "extra": 1}'),                  # schema drift (extra="forbid")
    lambda req: _ok('{"wrong": true}'),                               # missing field
])
def test_async_groq_failures_fall_back_instead_of_crashing(monkeypatch, handler):
    llm = _groq_client(monkeypatch, handler)
    assert asyncio.run(llm.astructured("s", "p", CriticReview, lambda: FALLBACK)) is FALLBACK
    assert llm.stats.fallbacks == 1


def test_async_llm_call_is_cancellable_not_swallowed():
    llm = LLMClient(offline=True, simulated_latency_ms=2000)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(llm.astructured("s", "p", CriticReview, lambda: FALLBACK), 0.05))


@pytest.mark.parametrize("raw,expected", [("250", 250.0), ("-5", 0.0), ("abc", 0.0), ("nan", 0.0), ("", 0.0)])
def test_simulated_latency_env_is_parsed_defensively(monkeypatch, raw, expected):
    monkeypatch.setenv("FINAGENT_SIMULATED_LLM_MS", raw)
    assert LLMClient(offline=True).simulated_latency_ms == expected


def test_async_runs_persist_to_sqlite_and_survive_a_restart(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    db = tmp_path / "ck.sqlite"
    first = ResearchService(llm=LLMClient(offline=True), checkpoint_path=db)
    assert first.checkpointer_kind == "sqlite"
    r = asyncio.run(first.arun("PXLR", run_id="persisted-async"))
    sync_r = first.run("PXLR", run_id="persisted-sync")
    restarted = ResearchService(llm=LLMClient(offline=True), checkpoint_path=db)
    for rid, rep in (("persisted-async", r), ("persisted-sync", sync_r)):
        t = restarted.trace(rid)
        assert t is not None and t.path[-1] == "finalize" and t.ticker == rep.ticker
