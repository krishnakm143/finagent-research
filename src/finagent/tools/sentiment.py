"""Lexicon-based financial news sentiment scorer with negation, intensifiers and phrase rules.

Deliberately transparent: every score can be explained by the matched terms it returns.
The lexicon follows the spirit of Loughran-McDonald (finance-specific polarity), hand-sized.
"""
from __future__ import annotations

import math
import re
from datetime import date

from pydantic import BaseModel

POSITIVE = {
    "beat": 1.0, "beats": 1.0, "raise": 1.0, "raises": 1.0, "raised": 1.0, "record": 1.0, "strong": 0.8,
    "win": 1.0, "wins": 1.0, "won": 1.0, "surge": 1.0, "surges": 1.0, "growth": 0.6, "expand": 0.8,
    "expands": 0.8, "upgraded": 1.0, "upgrade": 0.6, "outperform": 1.0, "improving": 0.8, "improves": 0.8,
    "secures": 1.0, "secure": 0.8, "lifts": 1.0, "gains": 0.8, "rebound": 0.8, "buyback": 1.0,
    "accelerate": 0.8, "exceeds": 1.0, "steady": 0.5, "profitability": 0.3, "momentum": 0.6,
}
NEGATIVE = {
    "miss": 1.0, "misses": 1.0, "missed": 1.0, "cut": 1.0, "cuts": 1.0, "weak": 0.8, "weakens": 0.8,
    "falls": 1.0, "fall": 1.0, "slip": 1.0, "slips": 1.0, "tumble": 1.0, "tumbles": 1.0, "recall": 1.0,
    "recalls": 1.0, "lawsuit": 1.0, "probe": 1.0, "investigation": 1.0, "downgrade": 1.0, "downgraded": 1.0,
    "underperform": 1.0, "pressure": 0.8, "pressures": 0.8, "headwind": 1.0, "shortage": 1.0,
    "restrictions": 0.8, "delay": 1.0, "delays": 1.0, "disruption": 0.8, "layoffs": 1.0, "churn": 0.8,
    "warn": 0.8, "warns": 0.8, "weigh": 0.6, "decline": 1.0, "declines": 1.0, "loss": 1.0, "losses": 1.0,
    "restructuring": 0.8, "soft": 0.5, "spike": 0.3, "default": 1.0, "fraud": 1.0, "risk": 0.3,
}
# Multi-word rules are applied first and their tokens consumed.
PHRASES = {
    "cut costs": 0.5, "reduce leverage": 1.0, "reduce debt": 1.0, "guidance cut": -1.2, "cuts outlook": -1.2,
    "beats estimates": 1.2, "lifts full-year outlook": 1.2, "watch for downgrade": -1.2,
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "unable"}
INTENSIFIERS = {"sharply": 1.5, "significantly": 1.4, "strongly": 1.3, "sharp": 1.4, "deeply": 1.4}
RISK_EVENTS = {
    "lawsuit": "litigation", "probe": "regulatory", "investigation": "regulatory", "recall": "product recall",
    "recalls": "product recall", "downgrade": "credit/analyst downgrade", "downgraded": "credit/analyst downgrade",
    "restrictions": "export controls", "layoffs": "restructuring", "restructuring": "restructuring",
    "delays": "execution", "shortage": "supply chain", "disruption": "supply chain",
}
THRESHOLD = 0.2
_TOKEN = re.compile(r"[a-z][a-z'\-]*")


class HeadlineScore(BaseModel):
    id: str
    date: str
    headline: str
    score: float
    label: str
    matched: list[str]
    events: list[str]


class SentimentSummary(BaseModel):
    score: float  # recency-weighted mean in [-1, 1]
    headline_count: int
    positive: int
    negative: int
    neutral: int
    half_life_days: float
    headlines: list[HeadlineScore]
    events: list[str]


def score_text(text: str) -> tuple[float, list[str], list[str]]:
    """Return (score in [-1,1], matched terms, risk-event tags) for a single headline."""
    lowered = text.lower()
    raw, matched, events = 0.0, [], []
    for phrase, weight in PHRASES.items():
        if phrase in lowered:
            raw += weight
            matched.append(f"{phrase}({weight:+.1f})")
            lowered = lowered.replace(phrase, " ")
    tokens = _TOKEN.findall(lowered)
    negate_until, boost = -1, 1.0
    for i, tok in enumerate(tokens):
        if tok in NEGATORS:
            negate_until = i + 3
            continue
        if tok in INTENSIFIERS:
            boost = INTENSIFIERS[tok]
            continue
        weight = POSITIVE.get(tok, 0.0) - NEGATIVE.get(tok, 0.0)
        if tok in RISK_EVENTS:
            events.append(RISK_EVENTS[tok])
        if weight:
            if i <= negate_until:
                weight = -weight
            weight *= boost
            raw += weight
            matched.append(f"{tok}({weight:+.1f})")
        boost = 1.0
    score = raw / (abs(raw) + 1.0)  # squash to (-1, 1): one strong term ~ 0.5
    return round(score, 4), matched, sorted(set(events))


def label_for(score: float) -> str:
    if score > THRESHOLD:
        return "positive"
    if score < -THRESHOLD:
        return "negative"
    return "neutral"


def score_headlines(headlines: list[dict], as_of: str, half_life_days: float = 60.0) -> SentimentSummary:
    """Score each headline, then aggregate with exponential recency decay relative to `as_of`."""
    ref = date.fromisoformat(as_of)
    scored, num, den = [], 0.0, 0.0
    for h in sorted(headlines, key=lambda x: x["date"]):
        s, matched, events = score_text(h["headline"])
        scored.append(HeadlineScore(id=h["id"], date=h["date"], headline=h["headline"], score=s,
                                    label=label_for(s), matched=matched, events=events))
        age = max((ref - date.fromisoformat(h["date"])).days, 0)
        w = math.exp(-math.log(2) * age / half_life_days)
        num += w * s
        den += w
    labels = [s.label for s in scored]
    return SentimentSummary(
        score=round(num / den, 4) if den else 0.0,
        headline_count=len(scored),
        positive=labels.count("positive"), negative=labels.count("negative"), neutral=labels.count("neutral"),
        half_life_days=half_life_days, headlines=scored,
        events=sorted({e for s in scored for e in s.events}),
    )
