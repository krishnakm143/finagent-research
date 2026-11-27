"""Specialised agents (graph nodes). Each one calls deterministic tools, then (optionally) the LLM.

Every LLM call passes a heuristic `fallback` producing the same schema, so the graph runs end to end
offline. Nodes return partial state updates; parallel analysts write disjoint keys plus the shared
`evidence` registry (merged by a reducer in graph.py).
"""
from __future__ import annotations

import re
from typing import Any

from .data import Universe
from .evidence import fundamentals_evidence, risk_evidence, sentiment_evidence
from .faults import inject_faults
from .grounding import NumberMention, check_draft, matches
from .llm import LLMClient
from .models import (
    CriticReview,
    DraftReport,
    Evidence,
    Issue,
    NewsDigest,
    Rating,
    ResearchPlan,
    ResearchReport,
    RiskFactor,
    ThesisPoint,
)
from .reference import rating_consistent_with_valuation
from .tools.dcf import dcf_valuation, normalized_fcf
from .tools.peers import compare_peers
from .tools.ratios import compute_ratios
from .tools.risk import risk_flags, risk_metrics
from .tools.sentiment import score_headlines, score_text

MAX_REVISIONS = 2
RISK_FREE = 0.04
EQUITY_RISK_PREMIUM = 0.055


def _evidence(state: dict) -> dict[str, Evidence]:
    return {k: Evidence.model_validate(v) for k, v in state.get("evidence", {}).items()}


def _dump(evidence: dict[str, Evidence]) -> dict[str, dict]:
    return {k: v.model_dump() for k, v in evidence.items()}


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class Agents:
    def __init__(self, universe: Universe, llm: LLMClient):
        self.u = universe
        self.llm = llm

    # ------------------------------------------------------------------ planner
    def planner(self, state: dict) -> dict:
        c = self.u.company(state["ticker"])
        r = compute_ratios(self.u.statements(c.ticker), c.price)

        def fallback() -> ResearchPlan:
            focus = ["Is the current price supported by normalised free cash flow?"]
            if r.revenue_cagr > 0.10:
                focus.append("Can high revenue growth persist, and is it converting to cash?")
            elif r.revenue_cagr < 0.02:
                focus.append("Is the revenue base stabilising or in structural decline?")
            if r.debt_to_equity > 0.5:
                focus.append("Does leverage threaten the equity under a downside case?")
            focus += ["How does profitability compare with sector peers?", "What is the news flow signalling?"]
            return ResearchPlan(
                focus_areas=focus[:5],
                wacc=round(_clamp(RISK_FREE + c.beta * EQUITY_RISK_PREMIUM, 0.075, 0.14), 4),
                terminal_growth=0.025,
                near_term_growth=round(_clamp(r.revenue_cagr, -0.03, 0.15), 4),
                rationale=f"CAPM discount rate from beta; near-term growth anchored on {r.first_year}-{r.year} "
                          "revenue CAGR, capped; terminal growth at long-run nominal GDP.",
            )

        plan = self.llm.structured(
            system="You are the lead equity research analyst planning a coverage report. Be conservative.",
            prompt=(f"Company: {c.name} ({c.ticker}), {c.industry}. {c.description}\nBeta {c.beta:.2f}; "
                    f"revenue CAGR {r.revenue_cagr:.3f}; operating margin {r.operating_margin:.3f}; "
                    f"debt/equity {r.debt_to_equity:.2f}.\nPropose focus areas and DCF assumptions "
                    "(fractions, WACC 7.5-14%, terminal growth 1.5-3.5%, near-term growth -5% to 15%)."),
            schema=ResearchPlan, fallback=fallback,
        )
        # guardrails: never let a model-proposed assumption break the DCF
        plan.wacc = round(_clamp(plan.wacc, 0.075, 0.14), 4)
        plan.terminal_growth = round(_clamp(plan.terminal_growth, 0.015, 0.035), 4)
        plan.near_term_growth = round(_clamp(plan.near_term_growth, -0.05, 0.15), 4)
        return {"plan": plan.model_dump()}

    # ------------------------------------------------------------------ analysts (parallel)
    def fundamentals(self, state: dict) -> dict:
        c = self.u.company(state["ticker"])
        plan = ResearchPlan.model_validate(state["plan"])
        st = self.u.statements(c.ticker)
        r = compute_ratios(st, c.price)
        peers = {p: compute_ratios(self.u.statements(p), self.u.company(p).price) for p in c.peers}
        d = dcf_valuation(
            base_fcf=normalized_fcf([h.fcf for h in r.history]), net_debt=r.net_debt,
            shares=float(st.iloc[-1].shares_outstanding), price=c.price, wacc=plan.wacc,
            terminal_growth=plan.terminal_growth, near_term_growth=plan.near_term_growth,
        )
        pc = compare_peers(r, peers)
        better = sum(1 for m in pc.metrics.values() if m.better_than_median)
        return {
            "evidence": _dump(fundamentals_evidence(r, d, pc)),
            "fundamentals": {"upside": d.upside, "value_per_share": d.value_per_share,
                             "target_low": d.target_low, "target_high": d.target_high,
                             "peer_wins": better, "sensitivity": d.sensitivity.model_dump()},
        }

    def risk(self, state: dict) -> dict:
        c = self.u.company(state["ticker"])
        m = risk_metrics(self.u.statements(c.ticker), c.beta)
        events = sorted({e for h in self.u.headlines(c.ticker) for e in score_text(h["headline"])[2]})
        flags = risk_flags(m, events)
        return {"evidence": _dump(risk_evidence(m, flags)), "risk_flags": [f.model_dump() for f in flags]}

    def news(self, state: dict) -> dict:
        c = self.u.company(state["ticker"])
        s = score_headlines(self.u.headlines(c.ticker), self.u.as_of)

        def fallback() -> NewsDigest:
            pos = [h for h in s.headlines if h.label == "positive"]
            neg = [h for h in s.headlines if h.label == "negative"]
            themes = []
            if pos:
                themes.append("positive catalysts: " + ", ".join(sorted({m.split("(")[0] for h in pos
                                                                          for m in h.matched})[:4]))
            if neg:
                themes.append("negative catalysts: " + ", ".join(sorted({m.split("(")[0] for h in neg
                                                                          for m in h.matched})[:4]))
            if s.events:
                themes.append("event risk: " + ", ".join(s.events))
            tone = "constructive" if s.score > 0.1 else "negative" if s.score < -0.1 else "mixed"
            return NewsDigest(themes=themes or ["no material news flow"],
                              narrative=f"Recent news flow on {c.name} is {tone}, with recency weighting "
                                        "emphasising the latest quarter.")

        digest = self.llm.structured(
            system="You summarise equity news flow for a research report. Never state numbers.",
            prompt=f"Company: {c.name}. Headlines (date, scorer label):\n"
                   + "\n".join(f"- {h.date} [{h.label}] {h.headline}" for h in s.headlines),
            schema=NewsDigest, fallback=fallback,
        )
        return {"evidence": _dump(sentiment_evidence(s)),
                "news": {"score": s.score, "events": s.events, **digest.model_dump()}}

    # ------------------------------------------------------------------ synthesizer
    def synthesizer(self, state: dict) -> dict:
        ev = _evidence(state)
        drafts = state.get("drafts", 0)
        if drafts == 0:
            draft = self._first_draft(state, ev)
        else:
            draft = self._revise(state, ev)
        if drafts < state.get("fault_rounds", 0):
            draft = inject_faults(draft, ev)
        return {"draft": draft.model_dump(), "drafts": drafts + 1}

    def _first_draft(self, state: dict, ev: dict[str, Evidence]) -> DraftReport:
        c = self.u.company(state["ticker"])
        lines = "\n".join(f"{e.id} | {e.label} | {e.display()}" for e in ev.values()
                          if not e.id.startswith("news.N"))
        prompt = (
            f"Write a research draft for {c.name} ({c.ticker}). Plan: {state['plan']['focus_areas']}\n"
            f"News: {state['news']['narrative']} Themes: {state['news']['themes']}\n"
            f"Tool outputs (id | label | value):\n{lines}\n\n"
            "Rules: every number you write must be copied exactly as shown in a tool output AND that output's id "
            "must be in the claim's evidence_ids. Do not invent numbers or ids. target_low/target_high must equal "
            "dcf.target_low/dcf.target_high. Never rate buy with negative DCF upside, never sell with upside "
            "above 10%. 3-5 thesis points, 1-4 risks."
        )
        return self.llm.structured(
            system="You are a sell-side equity analyst. You are precise and cite every number.",
            prompt=prompt, schema=DraftReport, fallback=lambda: heuristic_draft(c.name, state, ev),
        )

    def _revise(self, state: dict, ev: dict[str, Evidence]) -> DraftReport:
        prev = DraftReport.model_validate(state["draft"])
        issues = [Issue.model_validate(i) for i in state["critique"]["issues"]]
        prompt = (
            "Revise this draft so every issue is fixed. Remove or correct unsupported numbers, add the correct "
            "evidence ids for mis-cited numbers, drop unknown ids. Do not add new numbers.\n"
            f"Draft: {prev.model_dump_json()}\nIssues: {[i.model_dump() for i in issues]}\n"
            f"Valid evidence ids: {sorted(ev)}"
        )
        return self.llm.structured(
            system="You are a sell-side equity analyst revising a draft after compliance review.",
            prompt=prompt, schema=DraftReport,
            fallback=lambda: repair_draft(prev, issues, ev, state["fundamentals"]),
        )

    # ------------------------------------------------------------------ critic
    def critic(self, state: dict) -> dict:
        ev = _evidence(state)
        draft = DraftReport.model_validate(state["draft"])
        g, issues = check_draft(draft, ev)
        upside = state["fundamentals"]["upside"]
        if not rating_consistent_with_valuation(draft.rating, upside):
            issues.append(Issue(kind="rating_inconsistent", location="rating", value=draft.rating,
                                message=f"rating {draft.rating!r} contradicts DCF upside {ev['dcf.upside'].display()}"))
        anchors = [ev[k] for k in ("dcf.target_low", "dcf.target_high", "dcf.value_per_share") if k in ev]
        for name, value in (("target_low", draft.target_low), ("target_high", draft.target_high)):
            mention = NumberMention(text=f"${value:.2f}", value=value, kind="usd", decimals=2)
            if not any(matches(mention, a) for a in anchors):
                issues.append(Issue(kind="target_ungrounded", location="target", value=f"{value:.2f}",
                                    message=f"{name} ${value:.2f} does not match the DCF sensitivity range"))

        def fallback() -> CriticReview:
            if not issues:
                notes = ["All numeric claims trace to cited tool outputs."]
            else:
                kinds = sorted({i.kind.replace("_", " ") for i in issues})
                notes = [f"Revision requested: {', '.join(kinds)}."]
            tv = ev.get("dcf.terminal_share_of_ev")
            if tv and tv.value and tv.value > 0.75:
                notes.append("Valuation is terminal-value heavy; the range is sensitive to WACC.")
            if any(f["severity"] == "high" for f in state.get("risk_flags", [])) and draft.rating == "buy":
                notes.append("Buy rating carries high-severity risk flags; position sizing should reflect this.")
            return CriticReview(notes=notes)

        review = self.llm.structured(
            system="You are a senior research reviewer. Comment on reasoning quality only; do not add numbers.",
            prompt=f"Draft: {draft.model_dump_json()}\nAutomated issues: {[i.message for i in issues]}",
            schema=CriticReview, fallback=fallback,
        )
        critique = {"issues": [i.model_dump() for i in issues], "groundedness": g.model_dump(),
                    "notes": review.notes}
        summary = {"draft": state.get("drafts", 1), "issues": len(issues), "groundedness": g.rate,
                   "kinds": sorted({i.kind for i in issues})}
        return {"critique": critique, "critiques": [summary]}

    # ------------------------------------------------------------------ finalize
    def finalize(self, state: dict) -> dict:
        c = self.u.company(state["ticker"])
        ev = _evidence(state)
        draft = DraftReport.model_validate(state["draft"])
        crit = state["critique"]
        report = ResearchReport(
            run_id=state["run_id"], ticker=c.ticker, company=c.name, sector=c.sector, as_of=self.u.as_of,
            rating=draft.rating, current_price=c.price, target_low=draft.target_low, target_high=draft.target_high,
            target_evidence_ids=["dcf.target_low", "dcf.target_high", "dcf.value_per_share"],
            summary=draft.summary, thesis=draft.thesis, risks=draft.risks,
            news_themes=state["news"]["themes"], groundedness=crit["groundedness"],
            revision_rounds=state["drafts"] - 1, critic_notes=crit.get("notes", []),
            unresolved_issues=crit["issues"], evidence=ev, llm_mode=self.llm.mode,
        )
        return {"report": report.model_dump()}


def route_after_critic(state: dict) -> str:
    """Loop back for revision while the critic finds issues, at most MAX_REVISIONS times."""
    if state["critique"]["issues"] and state.get("drafts", 1) - 1 < MAX_REVISIONS:
        return "synthesizer"
    return "finalize"


# ---------------------------------------------------------------------- heuristic synthesis


def heuristic_rating(upside: float, sentiment: float, high_flags: int, peer_wins: int) -> Rating:
    """Weighted composite: valuation dominates, news/quality/risk tilt it."""
    score = _clamp(upside, -0.5, 0.5) + 0.25 * sentiment + 0.02 * (peer_wins - 3) - 0.05 * high_flags
    if score > 0.12 and upside > 0:
        return "buy"
    if score < -0.12 and upside < 0.10:
        return "sell"
    return "hold"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def heuristic_draft(name: str, state: dict, ev: dict[str, Evidence]) -> DraftReport:
    f, news, flags = state["fundamentals"], state["news"], state.get("risk_flags", [])
    d = lambda k: ev[k].display()  # noqa: E731
    high = [x for x in flags if x["severity"] == "high"]
    rating = heuristic_rating(f["upside"], news["score"], len(high), f["peer_wins"])
    thesis: list[ThesisPoint] = [
        ThesisPoint(
            claim=(f"DCF intrinsic value of {d('dcf.value_per_share')} per share versus a {d('market.price')} share "
                   f"price implies a {d('dcf.upside')} return; the WACC/terminal-growth sensitivity range is "
                   f"{d('dcf.target_low')} to {d('dcf.target_high')}."),
            evidence_ids=["dcf.value_per_share", "market.price", "dcf.upside", "dcf.target_low", "dcf.target_high"],
        ),
        ThesisPoint(
            claim=(f"Revenue compounded at {d('ratios.revenue_cagr')} to {d('ratios.revenue')}, against a peer "
                   f"median of {d('peers.revenue_cagr.median')}."),
            evidence_ids=["ratios.revenue_cagr", "ratios.revenue", "peers.revenue_cagr.median"],
        ),
    ]
    rank = ev["peers.operating_margin.rank"].value
    rank_txt = f", ranking {_ordinal(int(rank))} in its peer group" if rank else ""
    thesis.append(ThesisPoint(
        claim=(f"Operating margin of {d('ratios.operating_margin')}{rank_txt} (peer median "
               f"{d('peers.operating_margin.median')}), with ROE of {d('ratios.roe')}."),
        evidence_ids=["ratios.operating_margin", "peers.operating_margin.rank", "peers.operating_margin.median",
                      "ratios.roe"],
    ))
    thesis.append(ThesisPoint(
        claim=(f"FCF yield of {d('ratios.fcf_yield')} on {d('ratios.fcf')} of free cash flow; the DCF capitalises "
               f"a normalised {d('dcf.base_fcf')} base at a WACC of {d('dcf.wacc')}."),
        evidence_ids=["ratios.fcf_yield", "ratios.fcf", "dcf.base_fcf", "dcf.wacc"],
    ))
    tone = "constructive" if news["score"] > 0.1 else "negative" if news["score"] < -0.1 else "mixed"
    thesis.append(ThesisPoint(
        claim=(f"News flow is {tone}: recency-weighted sentiment of {d('news.score')} across "
               f"{d('news.headline_count')} headlines ({d('news.positive')} positive, {d('news.negative')} negative)."),
        evidence_ids=["news.score", "news.headline_count", "news.positive", "news.negative"],
    ))
    risks: list[RiskFactor] = []
    for x in flags[:4]:
        code, metric = x["code"], x["metric"]
        ids = [f"risk.flag.{code}"]
        if metric == "news_events":
            detail = f"Recent headlines carry event risk: {x['detail']}."
        else:
            ids += [f"risk.{metric}", f"risk.threshold.{code}"]
            detail = (f"{ev[f'risk.{metric}'].label} of {d(f'risk.{metric}')} breaches the "
                      f"{d(f'risk.threshold.{code}')} threshold.")
        risks.append(RiskFactor(title=x["title"], detail=detail, severity=x["severity"], evidence_ids=ids))
    if not risks:
        risks.append(RiskFactor(title="No rule-based risk flags", severity="low", evidence_ids=[],
                                detail="Leverage, coverage, margin and cash-flow checks are all within thresholds."))
    flag_txt = ("high-severity flags on " + ", ".join(x["title"].lower() for x in high)) if high \
        else "no high-severity risk flags"
    summary = (f"{rating.upper()}: {name} trades at {d('market.price')} against a DCF range of "
               f"{d('dcf.target_low')} to {d('dcf.target_high')}, with {flag_txt} and {tone} news flow.")
    return DraftReport(rating=rating, target_low=f["target_low"], target_high=f["target_high"], summary=summary,
                       thesis=thesis, risks=risks)


_SENTENCE = re.compile(r"(?<=[.;])\s+")
_MATCHED_ID = re.compile(r"matches (\S+), which")


def repair_draft(draft: DraftReport, issues: list[Issue], ev: dict[str, Evidence], fundamentals: dict[str, Any]
                 ) -> DraftReport:
    """Deterministic revision: fix exactly what the critic flagged, never add new numbers."""
    out = draft.model_copy(deep=True)

    def target(loc: str):
        kind, _, idx = loc.partition("[")
        if kind == "thesis":
            return out.thesis[int(idx[:-1])]
        if kind == "risks":
            return out.risks[int(idx[:-1])]
        return None

    for issue in issues:
        obj = target(issue.location)
        if issue.kind == "unsupported_number" and issue.value:
            if issue.location == "summary":
                out.summary = " ".join(s for s in _SENTENCE.split(out.summary) if issue.value not in s)
            elif isinstance(obj, ThesisPoint):
                obj.claim = " ".join(s for s in _SENTENCE.split(obj.claim) if issue.value not in s)
            elif isinstance(obj, RiskFactor):
                obj.detail = " ".join(s for s in _SENTENCE.split(obj.detail) if issue.value not in s)
        elif issue.kind == "miscited_number" and obj is not None:
            m = _MATCHED_ID.search(issue.message)
            if m and m.group(1) not in obj.evidence_ids:
                obj.evidence_ids.append(m.group(1))
        elif issue.kind == "unknown_evidence" and obj is not None:
            obj.evidence_ids = [e for e in obj.evidence_ids if e != issue.value]
        elif issue.kind == "rating_inconsistent":
            up = fundamentals["upside"]
            out.rating = "buy" if up > 0.15 else "sell" if up < -0.15 else "hold"
        elif issue.kind == "target_ungrounded":
            out.target_low, out.target_high = fundamentals["target_low"], fundamentals["target_high"]
    out.thesis = [t for t in out.thesis if t.claim.strip() and t.evidence_ids]
    return out
