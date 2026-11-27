"""Evaluation harness: `python -m finagent.evaluate` (or `finagent eval`).

Metrics, computed on the full synthetic universe:
  * groundedness rate   - share of numeric claims in final reports that match a *cited* tool output
  * rating consistency  - agreement of the agent's rating with an independent rule-based reference
  * revision-loop frequency on clean runs, and on fault-injected runs (simulated hallucinations)
  * critic detection rate - injected faults the critic flags on the first pass
  * loop-cap compliance - persistent faults must stop after MAX_REVISIONS rounds
  * latency per node (mean / p95 over all runs)
  * sentiment scorer accuracy vs the hand-written headline labels
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from .agents import MAX_REVISIONS
from .graph import ResearchService
from .reference import reference_rating
from .tools.sentiment import label_for, score_text


def _p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else 0.0


def evaluate(service: ResearchService | None = None) -> dict:
    svc = service or ResearchService()
    tickers = list(svc.universe.companies)
    per_ticker, node_ms = [], defaultdict(list)
    claims = grounded = agree = clean_loops = 0
    fault_detected = fault_repaired = fault_rounds = 0
    fault_claims = fault_grounded = 0
    cap_ok = 0
    totals = []

    for t in tickers:
        report = svc.run(t)
        state = svc.state(report.run_id)
        trace = svc.trace(report.run_id)
        high = sum(1 for f in state["risk_flags"] if f["severity"] == "high")
        ref = reference_rating(state["fundamentals"]["upside"], high, state["news"]["score"])
        claims += report.groundedness.numeric_claims
        grounded += report.groundedness.grounded_claims
        agree += report.rating == ref
        clean_loops += report.revision_rounds > 0
        totals.append(trace.total_ms)
        for sp in trace.spans:
            node_ms[sp.node].append(sp.duration_ms)
        per_ticker.append({"ticker": t, "rating": report.rating, "reference": ref,
                           "target": f"{report.target_low:.2f}-{report.target_high:.2f}",
                           "price": report.current_price, "groundedness": report.groundedness.rate,
                           "claims": report.groundedness.numeric_claims, "revisions": report.revision_rounds})

        faulty = svc.run(t, fault_rounds=1)
        first = svc.trace(faulty.run_id).critiques[0]
        fault_detected += first["issues"] > 0
        fault_repaired += not faulty.unresolved_issues
        fault_rounds += faulty.revision_rounds
        fault_claims += faulty.groundedness.numeric_claims
        fault_grounded += faulty.groundedness.grounded_claims

        stuck = svc.run(t, fault_rounds=99)
        cap_ok += stuck.revision_rounds == MAX_REVISIONS and bool(stuck.unresolved_issues)

    news = svc.universe.news
    sent_acc = sum(label_for(score_text(n["headline"])[0]) == n["label"] for n in news) / len(news)
    n = len(tickers)
    return {
        "llm_mode": svc.llm.mode,
        "companies": n,
        "groundedness_rate": round(grounded / claims, 4) if claims else 1.0,
        "numeric_claims": claims,
        "rating_consistency": round(agree / n, 4),
        "revision_loop_frequency_clean": round(clean_loops / n, 4),
        "fault_injection": {
            "critic_detection_rate": round(fault_detected / n, 4),
            "repaired_rate": round(fault_repaired / n, 4),
            "mean_revision_rounds": round(fault_rounds / n, 3),
            "post_revision_groundedness": round(fault_grounded / fault_claims, 4) if fault_claims else 1.0,
        },
        "loop_cap_compliance": round(cap_ok / n, 4),
        "sentiment_label_accuracy": round(sent_acc, 4),
        "latency_ms": {
            "end_to_end_mean": round(statistics.mean(totals), 2),
            "per_node": {k: {"mean": round(statistics.mean(v), 2), "p95": round(_p95(v), 2), "calls": len(v)}
                         for k, v in node_ms.items()},
        },
        "per_ticker": per_ticker,
    }


def format_report(m: dict) -> str:
    fi = m["fault_injection"]
    out = [
        f"FinAgent evaluation ({m['companies']} companies, llm={m['llm_mode']})",
        f"  groundedness rate            {m['groundedness_rate']:.1%}  ({m['numeric_claims']} numeric claims)",
        f"  rating consistency vs rules  {m['rating_consistency']:.1%}",
        f"  revision loop freq (clean)   {m['revision_loop_frequency_clean']:.1%}",
        f"  fault injection: detected {fi['critic_detection_rate']:.0%}, repaired {fi['repaired_rate']:.0%}, "
        f"mean rounds {fi['mean_revision_rounds']}, post-revision groundedness {fi['post_revision_groundedness']:.1%}",
        f"  loop-cap compliance          {m['loop_cap_compliance']:.0%}",
        f"  sentiment label accuracy     {m['sentiment_label_accuracy']:.1%}",
        f"  end-to-end latency (mean)    {m['latency_ms']['end_to_end_mean']:.1f} ms",
        "",
        f"  {'node':<13}{'mean ms':>9}{'p95 ms':>9}{'calls':>7}",
    ]
    for k, v in m["latency_ms"]["per_node"].items():
        out.append(f"  {k:<13}{v['mean']:>9.2f}{v['p95']:>9.2f}{v['calls']:>7}")
    out += ["", f"  {'ticker':<7}{'rating':<7}{'ref':<6}{'price':>8}  {'target':<14}{'grounded':>9}{'rev':>5}"]
    for r in m["per_ticker"]:
        out.append(f"  {r['ticker']:<7}{r['rating']:<7}{r['reference']:<6}{r['price']:>8.2f}  {r['target']:<14}"
                   f"{r['groundedness']:>9.0%}{r['revisions']:>5}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FinAgent on the synthetic universe")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    metrics = evaluate()
    print(json.dumps(metrics, indent=2) if args.json else format_report(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
