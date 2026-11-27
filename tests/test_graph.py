from finagent.agents import MAX_REVISIONS, heuristic_rating, route_after_critic
from finagent.graph import ANALYSTS
from finagent.reference import rating_consistent_with_valuation


def test_clean_run_is_fully_grounded_and_no_revision(service):
    r = service.run("BRMB")
    assert r.groundedness.rate == 1.0 and r.groundedness.numeric_claims > 10
    assert r.revision_rounds == 0 and not r.unresolved_issues
    assert r.target_low <= r.target_high
    assert all(t.evidence_ids for t in r.thesis)
    assert rating_consistent_with_valuation(r.rating, r.evidence["dcf.upside"].value)


def test_parallel_analysts_share_one_superstep_and_all_ran(service):
    r = service.run("NOVQ", run_id="par-test")
    steps = service.supersteps("par-test")
    assert tuple(sorted(ANALYSTS)) in steps  # fan-out: pending together in one checkpoint
    trace = service.trace("par-test")
    for name in ANALYSTS:
        assert trace.path.count(name) == 1
    assert trace.path.index("synthesizer") > max(trace.path.index(a) for a in ANALYSTS)  # fan-in
    tools = {e.tool for e in r.evidence.values()}
    assert {"ratios", "dcf", "peers", "risk", "risk_flags", "sentiment"} <= tools


def test_critic_loop_repairs_injected_hallucinations(service):
    r = service.run("CRSN", run_id="fault-1", fault_rounds=1)
    crit = service.trace("fault-1").critiques
    assert crit[0]["issues"] >= 3
    assert {"unsupported_number", "miscited_number", "unknown_evidence"} <= set(crit[0]["kinds"])
    assert r.revision_rounds == 1 and not r.unresolved_issues and r.groundedness.rate == 1.0


def test_critic_loop_is_capped(service):
    r = service.run("PXLR", run_id="fault-cap", fault_rounds=99)
    t = service.trace("fault-cap")
    assert r.revision_rounds == MAX_REVISIONS
    assert t.path.count("synthesizer") == MAX_REVISIONS + 1 and t.path.count("critic") == MAX_REVISIONS + 1
    assert t.path[-1] == "finalize" and r.unresolved_issues


def test_router_and_rating_rules():
    issue = {"issues": [{"kind": "unsupported_number"}]}
    assert route_after_critic({"critique": issue, "drafts": 1}) == "synthesizer"
    assert route_after_critic({"critique": issue, "drafts": MAX_REVISIONS + 1}) == "finalize"
    assert route_after_critic({"critique": {"issues": []}, "drafts": 1}) == "finalize"
    assert heuristic_rating(0.30, 0.2, 0, 4) == "buy"
    assert heuristic_rating(-0.30, -0.2, 2, 1) == "sell"
    assert heuristic_rating(-0.05, 0.9, 0, 7) != "buy"  # never buy below intrinsic value


def test_trace_from_checkpointer_has_timings(service):
    r = service.run("KSTL")
    t = service.trace(r.run_id)
    assert t.total_ms > 0 and all(s.duration_ms >= 0 for s in t.spans)
    assert [s.node for s in t.spans][0] == "planner"
    assert service.trace("does-not-exist") is None


def test_evaluator_metrics(service):
    from finagent.evaluate import evaluate
    m = evaluate(service)
    assert m["groundedness_rate"] == 1.0
    assert m["fault_injection"]["critic_detection_rate"] == 1.0
    assert m["loop_cap_compliance"] == 1.0
    assert 0.5 <= m["rating_consistency"] <= 1.0
    assert set(m["latency_ms"]["per_node"]) == {"planner", *ANALYSTS, "synthesizer", "critic", "finalize"}
