"""Pydantic contracts shared by agents, the API and the evaluator."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Unit = Literal["pct", "usd", "usd_m", "x", "num", "score", "count", "text"]
Rating = Literal["buy", "hold", "sell"]
Severity = Literal["low", "medium", "high"]


class Evidence(BaseModel):
    """One tool output. Every number a report states must trace back to one of these."""

    id: str
    tool: str
    label: str
    value: float | None = None
    unit: Unit
    detail: str = ""

    def display(self) -> str:
        return format_value(self.value, self.unit, self.detail)


def format_value(value: float | None, unit: Unit, detail: str = "") -> str:
    """Canonical rendering used by the synthesizer, so the groundedness checker can parse it back."""
    if unit == "text" or value is None:
        return detail
    if unit == "pct":
        return f"{value * 100:.1f}%"
    sign = "-" if value < 0 else ""
    if unit == "usd":
        return f"{sign}${abs(value):,.2f}"
    if unit == "usd_m":
        return f"{sign}${abs(value) / 1000:,.2f}B" if abs(value) >= 1000 else f"{sign}${abs(value):,.0f}M"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "num":
        return f"{value:.2f}"
    if unit == "score":
        return f"{value:+.2f}"
    return f"{value:.0f}"


# ---------------------------------------------------------------- LLM-facing schemas (strict)


class CriticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    notes: list[str] = Field(description="1-4 short reviewer notes on reasoning quality; no new numbers")


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    focus_areas: list[str] = Field(description="3-5 questions the analysts should answer")
    wacc: float = Field(description="Discount rate as a fraction, e.g. 0.095")
    terminal_growth: float = Field(description="Perpetual growth rate as a fraction, e.g. 0.025")
    near_term_growth: float = Field(description="Year-1 FCF growth as a fraction; fades linearly to terminal")
    rationale: str


class NewsDigest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    themes: list[str] = Field(description="2-4 short themes from the headlines, no numbers")
    narrative: str = Field(description="One sentence on the news flow, no numbers")


class ThesisPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    evidence_ids: list[str] = Field(description="ids of the tool outputs this claim is grounded in")


class RiskFactor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    detail: str
    severity: Severity
    evidence_ids: list[str]


class DraftReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rating: Rating
    target_low: float
    target_high: float
    summary: str
    thesis: list[ThesisPoint]
    risks: list[RiskFactor]


# ---------------------------------------------------------------- outputs


class Issue(BaseModel):
    kind: Literal[
        "unsupported_number", "miscited_number", "missing_citation", "unknown_evidence",
        "rating_inconsistent", "target_ungrounded",
    ]
    location: str  # e.g. "thesis[2]", "risks[0]", "summary", "target"
    message: str
    value: str | None = None


class NumericClaim(BaseModel):
    location: str
    text: str
    grounded: bool
    matched_evidence: str | None = None


class Groundedness(BaseModel):
    numeric_claims: int
    grounded_claims: int
    rate: float
    claims: list[NumericClaim] = Field(default_factory=list)


class Critique(BaseModel):
    issues: list[Issue] = Field(default_factory=list)
    groundedness: Groundedness

    @property
    def passed(self) -> bool:
        return not self.issues


class NodeSpan(BaseModel):
    node: str
    round: int
    started_ms: float  # offset from run start
    duration_ms: float
    note: str = ""


class RunTrace(BaseModel):
    run_id: str
    ticker: str
    llm_mode: str
    total_ms: float
    revision_rounds: int
    path: list[str]
    spans: list[NodeSpan]
    critiques: list[dict] = Field(default_factory=list)


class ResearchReport(BaseModel):
    run_id: str
    ticker: str
    company: str
    sector: str
    as_of: str
    rating: Rating
    current_price: float
    target_low: float
    target_high: float
    target_evidence_ids: list[str]
    summary: str
    thesis: list[ThesisPoint]
    risks: list[RiskFactor]
    news_themes: list[str] = Field(default_factory=list)
    groundedness: Groundedness
    revision_rounds: int
    critic_notes: list[str] = Field(default_factory=list)
    unresolved_issues: list[Issue] = Field(default_factory=list)
    evidence: dict[str, Evidence]
    llm_mode: str
    failed_analysts: list[str] = Field(default_factory=list)  # analysts that errored or timed out (degraded run)
