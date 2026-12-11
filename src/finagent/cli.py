"""Command-line interface: `finagent research TICKR`, `finagent eval`, `finagent companies`, `finagent serve`."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .data import InsufficientDataError, UnknownTickerError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finagent", description="FinAgent Research - multi-agent equity research")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("research", help="run the agent graph for one ticker and print a markdown report")
    r.add_argument("ticker")
    r.add_argument("--json", action="store_true", help="print the structured report as JSON")
    r.add_argument("--trace", action="store_true", help="append per-node timings")
    r.add_argument("--stream", action="store_true",
                   help="run the async graph and print node events live (astream_events) before the report")
    e = sub.add_parser("eval", help="run the evaluation suite on the sample universe")
    e.add_argument("--json", action="store_true")
    sub.add_parser("companies", help="list the covered universe")
    sub.add_parser("graph", help="print the agent graph as mermaid")
    s = sub.add_parser("serve", help="run the FastAPI server")
    s.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "eval":
        from .evaluate import main as eval_main

        return eval_main(["--json"] if args.json else [])
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("finagent.api:app", host="0.0.0.0", port=args.port)
        return 0

    from .graph import ResearchService

    svc = ResearchService()
    if args.cmd == "companies":
        for c in svc.universe.companies.values():
            print(f"{c.ticker:<6} {c.name:<28} {c.sector:<12} ${c.price:,.2f}")
        return 0
    if args.cmd == "graph":
        print(svc.mermaid())
        return 0
    from .graph import AnalystError
    from .models import ResearchReport

    try:
        if args.stream:
            report = ResearchReport.model_validate(asyncio.run(_stream(svc, args.ticker)))
        else:
            report = svc.run(args.ticker)
    except UnknownTickerError as exc:
        print(f"unknown ticker: {exc.args[0]} (try `finagent companies`)", file=sys.stderr)
        return 2
    except InsufficientDataError as exc:
        print(f"cannot value {exc.ticker}: " + "; ".join(exc.problems), file=sys.stderr)
        return 3
    except AnalystError as exc:
        print(f"research failed: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        from .render import to_markdown

        print(to_markdown(report))
    if args.trace:
        t = svc.trace(report.run_id)
        print(f"## Trace ({t.total_ms:.1f} ms, path: {' -> '.join(t.path)})")
        for sp in t.spans:
            print(f"- {sp.node:<12} round {sp.round}  start {sp.started_ms:8.2f} ms  took {sp.duration_ms:7.2f} ms")
    return 0


async def _stream(svc, ticker: str) -> dict:
    report: dict = {}
    async for ev in svc.astream(ticker):
        if ev["event"] == "node_end":
            extra = ", ".join(f"{k}={v}" for k, v in ev.items() if k not in {"event", "node", "run_id", "duration_ms"})
            print(f"[{ev['node']:<12}] done in {ev['duration_ms']:7.2f} ms  {extra}", file=sys.stderr)
        elif ev["event"] == "report":
            report = ev["report"]
    return report


if __name__ == "__main__":
    raise SystemExit(main())
