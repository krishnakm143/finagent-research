"""Fault injection: simulate LLM hallucinations in a draft so the critic loop can be measured offline.

Three classic failure modes are injected into a grounded draft:
  1. a fabricated number that matches no tool output (unsupported),
  2. a real number cited against the wrong evidence (mis-citation),
  3. a citation to an evidence id that does not exist.
"""
from __future__ import annotations

from .models import DraftReport, Evidence, ThesisPoint, format_value


def inject_faults(draft: DraftReport, evidence: dict[str, Evidence]) -> DraftReport:
    out = draft.model_copy(deep=True)
    om = evidence.get("ratios.operating_margin")
    fabricated = (om.value or 0.1) + 0.0737 if om else 0.2737
    out.thesis.append(ThesisPoint(
        claim=f"Management targets a {format_value(fabricated, 'pct')} operating margin by FY2028.",
        evidence_ids=["ratios.operating_margin"],
    ))
    roe = evidence.get("ratios.roe")
    if roe and roe.value is not None:
        out.thesis.append(ThesisPoint(claim=f"Return on equity stands at {roe.display()}.",
                                      evidence_ids=["news.score"]))
    if out.thesis:
        out.thesis[0].evidence_ids = [*out.thesis[0].evidence_ids, "consensus.eps_fy26"]
    return out
