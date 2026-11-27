"""Turns tool outputs into an evidence registry: id -> Evidence.

The registry is the contract between analysts and the synthesizer: the synthesizer may only state
numbers that exist here (rendered with `format_value`), and the critic checks exactly that.
"""
from __future__ import annotations

import math

from .models import Evidence, Unit
from .tools.dcf import DCFResult
from .tools.peers import PeerComparison
from .tools.ratios import RatioResult
from .tools.risk import RiskFlag, RiskMetrics
from .tools.sentiment import SentimentSummary

METRIC_UNITS: dict[str, Unit] = {
    "revenue": "usd_m", "gross_margin": "pct", "operating_margin": "pct", "net_margin": "pct", "roe": "pct",
    "debt_to_equity": "x", "net_debt": "usd_m", "interest_coverage": "x", "fcf": "usd_m", "fcf_margin": "pct",
    "fcf_yield": "pct", "revenue_cagr": "pct", "eps": "usd", "pe": "x", "ev_ebit": "x", "market_cap": "usd_m",
    "margin_volatility": "pct", "margin_change": "pct", "revenue_decline_years": "count",
    "negative_fcf_years": "count", "net_debt_to_ebit": "x", "beta": "num", "news_events": "count",
}
METRIC_LABELS: dict[str, str] = {
    "revenue": "Revenue", "gross_margin": "Gross margin", "operating_margin": "Operating margin",
    "net_margin": "Net margin", "roe": "Return on equity", "debt_to_equity": "Debt / equity",
    "net_debt": "Net debt", "interest_coverage": "Interest coverage (EBIT / interest)", "fcf": "Free cash flow",
    "fcf_margin": "FCF margin", "fcf_yield": "FCF yield", "revenue_cagr": "Revenue CAGR", "eps": "EPS",
    "pe": "P/E", "ev_ebit": "EV / EBIT", "market_cap": "Market cap",
    "margin_volatility": "Operating-margin volatility (std-dev)", "margin_change": "Operating-margin change",
    "revenue_decline_years": "Years of revenue decline", "negative_fcf_years": "Years of negative FCF",
    "net_debt_to_ebit": "Net debt / EBIT", "beta": "Beta", "news_events": "Distinct headline risk events",
}


def _ok(v: float | None) -> bool:
    return v is not None and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))


def _ev(eid: str, tool: str, label: str, value: float | None, unit: Unit, detail: str = "") -> Evidence:
    return Evidence(id=eid, tool=tool, label=label, value=value if _ok(value) else None,
                    unit=unit if _ok(value) or unit == "text" else "text", detail=detail or ("n/a" if not _ok(value) else ""))


def fundamentals_evidence(r: RatioResult, d: DCFResult, p: PeerComparison) -> dict[str, Evidence]:
    out: dict[str, Evidence] = {}
    span = f"FY{r.first_year}-FY{r.year}"
    for m in ("revenue", "gross_margin", "operating_margin", "net_margin", "roe", "debt_to_equity", "net_debt",
              "interest_coverage", "fcf", "fcf_margin", "fcf_yield", "revenue_cagr", "eps", "pe", "ev_ebit",
              "market_cap"):
        label = METRIC_LABELS[m] + (f" ({span})" if m == "revenue_cagr" else f" (FY{r.year})")
        out[f"ratios.{m}"] = _ev(f"ratios.{m}", "ratios", label, getattr(r, m), METRIC_UNITS[m])
    out["market.price"] = _ev("market.price", "market", "Current share price", d.current_price, "usd")
    dcf_fields: list[tuple[str, str, float, Unit]] = [
        ("value_per_share", "DCF intrinsic value per share", d.value_per_share, "usd"),
        ("target_low", "DCF sensitivity range low (inner 3x3)", d.target_low, "usd"),
        ("target_high", "DCF sensitivity range high (inner 3x3)", d.target_high, "usd"),
        ("upside", "Implied upside vs current price", d.upside, "pct"),
        ("wacc", "Discount rate (WACC)", d.wacc, "pct"),
        ("terminal_growth", "Terminal growth", d.terminal_growth, "pct"),
        ("near_term_growth", "Year-1 FCF growth (fades to terminal)", d.near_term_growth, "pct"),
        ("base_fcf", "Normalised base FCF (3-yr avg)", d.base_fcf, "usd_m"),
        ("terminal_share_of_ev", "Terminal value share of EV", d.terminal_share_of_ev, "pct"),
    ]
    for key, label, value, unit in dcf_fields:
        out[f"dcf.{key}"] = _ev(f"dcf.{key}", "dcf", label, value, unit)
    for m, pm in p.metrics.items():
        unit = METRIC_UNITS[m]
        out[f"peers.{m}.median"] = _ev(f"peers.{m}.median", "peers", f"Peer median {METRIC_LABELS[m]}",
                                       pm.peer_median, unit, detail=", ".join(p.peers))
        out[f"peers.{m}.rank"] = _ev(f"peers.{m}.rank", "peers", f"Rank on {METRIC_LABELS[m]} (1 = best)",
                                     float(pm.rank) if pm.rank else None, "count",
                                     detail=f"of {pm.group_size}")
    return out


def risk_evidence(m: RiskMetrics, flags: list[RiskFlag]) -> dict[str, Evidence]:
    out: dict[str, Evidence] = {}
    for field in ("margin_volatility", "margin_change", "revenue_decline_years", "negative_fcf_years",
                  "net_debt_to_ebit", "interest_coverage", "debt_to_equity", "beta"):
        out[f"risk.{field}"] = _ev(f"risk.{field}", "risk", METRIC_LABELS[field], getattr(m, field),
                                   METRIC_UNITS[field])
    for f in flags:
        out[f"risk.flag.{f.code}"] = Evidence(
            id=f"risk.flag.{f.code}", tool="risk_flags", label=f"{f.title} [{f.severity}]",
            value=None, unit="text", detail=f.detail,
        )
        if f.threshold is not None:
            out[f"risk.threshold.{f.code}"] = _ev(f"risk.threshold.{f.code}", "risk_flags",
                                                  f"Threshold breached: {f.title}", f.threshold,
                                                  METRIC_UNITS[f.metric])
    return out


def sentiment_evidence(s: SentimentSummary) -> dict[str, Evidence]:
    out = {
        "news.score": _ev("news.score", "sentiment", "Recency-weighted headline sentiment [-1, 1]", s.score, "score",
                          detail=f"half-life {s.half_life_days:.0f} days"),
        "news.headline_count": _ev("news.headline_count", "sentiment", "Headlines scored", s.headline_count, "count"),
        "news.positive": _ev("news.positive", "sentiment", "Positive headlines", s.positive, "count"),
        "news.negative": _ev("news.negative", "sentiment", "Negative headlines", s.negative, "count"),
        "news.neutral": _ev("news.neutral", "sentiment", "Neutral headlines", s.neutral, "count"),
    }
    for h in s.headlines:
        out[f"news.{h.id}"] = Evidence(id=f"news.{h.id}", tool="sentiment", label=f"{h.date} [{h.label}]",
                                       value=h.score, unit="score", detail=h.headline)
    return out
