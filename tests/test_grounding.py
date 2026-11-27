from finagent.grounding import check_draft, check_text, extract_numbers
from finagent.models import DraftReport, Evidence, RiskFactor, ThesisPoint

EV = {
    "ratios.operating_margin": Evidence(id="ratios.operating_margin", tool="ratios", label="OM", value=0.3054,
                                        unit="pct"),
    "ratios.revenue": Evidence(id="ratios.revenue", tool="ratios", label="Rev", value=7930.4, unit="usd_m"),
    "dcf.value_per_share": Evidence(id="dcf.value_per_share", tool="dcf", label="V", value=31.22, unit="usd"),
    "news.score": Evidence(id="news.score", tool="sentiment", label="S", value=-0.0578, unit="score"),
}


def test_extract_numbers_units_and_years():
    got = {(m.kind, round(m.value, 2)) for m in extract_numbers(
        "Revenue of $7.93B in FY2025 (2021-2025), margin 30.5%, value $31.22, sentiment -0.06, net debt -$674M")}
    assert got == {("usd_m", 7930.0), ("pct", 30.5), ("usd", 31.22), ("score", -0.06), ("usd_m", -674.0)}


def test_tolerance_follows_stated_precision():
    ok, _ = check_text("t", "Margin of about 31%", ["ratios.operating_margin"], EV)
    assert ok[0].grounded  # 31 vs 30.54 within half a unit at 0 decimals
    bad, issues = check_text("t", "Margin of 31.5%", ["ratios.operating_margin"], EV)
    assert not bad[0].grounded and issues[0].kind == "unsupported_number"


def test_miscited_and_unknown_and_missing_citations():
    draft = DraftReport(
        rating="buy", target_low=27.0, target_high=37.0, summary="Value $31.22 per share.",
        thesis=[ThesisPoint(claim="Revenue reached $7.93B.", evidence_ids=["news.score"]),
                ThesisPoint(claim="Strong franchise.", evidence_ids=[]),
                ThesisPoint(claim="Margin 30.5%.", evidence_ids=["ratios.operating_margin", "made.up"])],
        risks=[RiskFactor(title="Sentiment", detail="Score of -0.06.", severity="low", evidence_ids=["news.score"])],
    )
    g, issues = check_draft(draft, EV)
    kinds = sorted(i.kind for i in issues)
    assert kinds == ["miscited_number", "missing_citation", "unknown_evidence"]
    assert g.numeric_claims == 4 and g.grounded_claims == 3 and g.rate == 0.75
