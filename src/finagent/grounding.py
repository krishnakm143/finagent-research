"""Groundedness checker: every number in a report must trace to a tool output.

Numbers are extracted from free text with their unit cue ($, B/M, %, x, sign), then matched against
the evidence registry with a tolerance derived from the precision the text states (``31%`` matches
30.6%, ``30.6%`` must be within 0.05pp) plus a 1% relative band. A number is *grounded* only when it
matches evidence the claim actually cites; matching uncited evidence is reported as a mis-citation.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .models import DraftReport, Evidence, Groundedness, Issue, NumericClaim

# Unit cues, longest first. Word forms ("5.19 billion", "30 percent", "150bps") are parsed into the same
# kinds as the symbol forms, so a model cannot slip a number past the checker by spelling its unit out.
_NUM = re.compile(
    r"(?<![A-Za-z0-9.])(?P<sign>[+\-−])?(?P<dollar>(?:US)?\$|USD\s?)?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suffix>\s?%|\s?(?:percent|per\s+cent|pct)\b|\s?(?:basis\s+points?|bps|bp)\b|\s?(?:billion|bn)\b|B\b"
    r"|\s?(?:million|mn|mm)\b|M\b|\s?thousand\b|k\b|x\b|st\b|nd\b|rd\b|th\b|pp\b)?",
    re.IGNORECASE,
)
_ZERO_WIDTH = {"\u00ad"}  # soft hyphen is category Cf too; listed for clarity


def normalize_text(text: str) -> str:
    """NFKC (fullwidth digits, '＄', '％' -> ASCII) and drop format characters such as zero-width spaces,
    which could otherwise split one number into two harmless-looking fragments."""
    t = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in t if unicodedata.category(ch) != "Cf" and ch not in _ZERO_WIDTH)
_UNIT_KINDS: dict[str, set[str]] = {
    "pct": {"pct"}, "pp": {"pct"}, "usd": {"usd"}, "usd_m": {"usd_m"}, "x": {"x", "num"},
    "score": {"score", "num"}, "plain": {"count", "num", "x", "score", "usd"}, "ordinal": {"count"},
}


@dataclass(frozen=True)
class NumberMention:
    text: str
    value: float  # in display space (percent points for pct, $M for usd_m)
    kind: str
    decimals: int


def extract_numbers(text: str) -> list[NumberMention]:
    text = normalize_text(text)
    out: list[NumberMention] = []
    for m in _NUM.finditer(text):
        raw = m.group("num")
        value = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        suffix = " ".join((m.group("suffix") or "").split())
        low = suffix.lower()
        sign = m.group("sign")
        if sign in {"-", "−"}:
            value = -value
        if low in {"%", "percent", "per cent", "pct"}:
            kind = "pct"
        elif low == "pp":
            kind = "pp"
        elif low in {"bps", "bp", "basis point", "basis points"}:
            kind, value, decimals = "pp", value / 100, decimals + 2
        elif low in {"b", "billion", "bn"}:
            kind, value = "usd_m", value * 1000
        elif low in {"m", "million", "mn", "mm"}:
            kind = "usd_m"
        elif low in {"thousand", "k"} and m.group("dollar"):
            kind, value, decimals = "usd_m", value / 1000, decimals + 3
        elif low == "x":
            kind = "x"
        elif low in {"st", "nd", "rd", "th"}:
            kind = "ordinal"
        elif m.group("dollar"):
            kind = "usd"
        elif sign == "+" or (sign and decimals == 2 and abs(value) <= 1):
            kind = "score"
        else:
            if decimals == 0 and len(raw) == 4 and 1990 <= value <= 2100:
                continue  # fiscal years / dates are not claims ("2,050" has a comma, so it is a quantity)
            if decimals == 0 and value in {1, 2, 3} and not sign and _is_scaffold(text, m.start()):
                continue
            kind = "plain"
        out.append(NumberMention(text=m.group(0).strip(), value=value, kind=kind, decimals=decimals))
    return out


def _is_scaffold(text: str, pos: int) -> bool:
    """Ignore structural small integers like 'inner 3x3' or '1-year' that are not claims."""
    window = text[max(0, pos - 6): pos + 8].lower()
    return any(tok in window for tok in ("year", "yr", "fy"))


def _display_value(ev: Evidence) -> float | None:
    if ev.value is None:
        return None
    return ev.value * 100 if ev.unit == "pct" else ev.value


def matches(mention: NumberMention, ev: Evidence) -> bool:
    if ev.unit not in _UNIT_KINDS[mention.kind]:
        return False
    target = _display_value(ev)
    if target is None:
        return False
    if ev.unit == "usd_m" and mention.kind == "usd_m":
        # "$1.30B" carries 2 decimals of billions -> tolerance in $M
        tol = max(0.5 * 10 ** -mention.decimals * (1000 if abs(mention.value) >= 1000 else 1), 0.01 * abs(target))
    else:
        tol = max(0.5 * 10 ** -mention.decimals, 0.01 * abs(target)) + 1e-9
    return abs(mention.value - target) <= tol or (
        mention.kind in {"plain", "ordinal"} and abs(abs(mention.value) - abs(target)) <= tol
    )


def check_text(location: str, text: str, cited: list[str] | None, evidence: dict[str, Evidence]
               ) -> tuple[list[NumericClaim], list[Issue]]:
    """Check one text field. `cited=None` means the field carries no citations (summary): any evidence counts."""
    claims: list[NumericClaim] = []
    issues: list[Issue] = []
    pool = [evidence[e] for e in (cited or []) if e in evidence] if cited is not None else list(evidence.values())
    for mention in extract_numbers(text):
        hit = next((ev for ev in pool if matches(mention, ev)), None)
        if hit:
            claims.append(NumericClaim(location=location, text=mention.text, grounded=True, matched_evidence=hit.id))
            continue
        elsewhere = next((ev for ev in evidence.values() if matches(mention, ev)), None)
        claims.append(NumericClaim(location=location, text=mention.text, grounded=False,
                                   matched_evidence=elsewhere.id if elsewhere else None))
        if elsewhere:
            issues.append(Issue(kind="miscited_number", location=location, value=mention.text,
                                message=f"{mention.text} matches {elsewhere.id}, which is not cited"))
        else:
            issues.append(Issue(kind="unsupported_number", location=location, value=mention.text,
                                message=f"{mention.text} does not match any tool output"))
    return claims, issues


def check_draft(draft: DraftReport, evidence: dict[str, Evidence]) -> tuple[Groundedness, list[Issue]]:
    claims: list[NumericClaim] = []
    issues: list[Issue] = []

    def run(location: str, text: str, cited: list[str] | None) -> None:
        c, i = check_text(location, text, cited, evidence)
        claims.extend(c)
        issues.extend(i)

    run("summary", draft.summary, None)
    if not draft.thesis:  # zero claims would otherwise read as "100% grounded"
        issues.append(Issue(kind="missing_citation", location="thesis", message="draft has no thesis points"))
    for i, t in enumerate(draft.thesis):
        loc = f"thesis[{i}]"
        if not t.evidence_ids:
            issues.append(Issue(kind="missing_citation", location=loc, message="thesis point cites no tool output"))
        for eid in t.evidence_ids:
            if eid not in evidence:
                issues.append(Issue(kind="unknown_evidence", location=loc, value=eid,
                                    message=f"cited id {eid!r} is not a tool output"))
        run(loc, t.claim, t.evidence_ids)
    for i, r in enumerate(draft.risks):
        loc = f"risks[{i}]"
        for eid in r.evidence_ids:
            if eid not in evidence:
                issues.append(Issue(kind="unknown_evidence", location=loc, value=eid,
                                    message=f"cited id {eid!r} is not a tool output"))
        run(loc, f"{r.title}. {r.detail}", r.evidence_ids)
    grounded = sum(c.grounded for c in claims)
    g = Groundedness(numeric_claims=len(claims), grounded_claims=grounded,
                     rate=round(grounded / len(claims), 4) if claims else 1.0, claims=claims)
    return g, issues
