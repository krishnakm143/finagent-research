"""Balance-sheet and earnings-quality risk metrics computed from the statement history."""
from __future__ import annotations

import math
import statistics

import pandas as pd
from pydantic import BaseModel


class RiskMetrics(BaseModel):
    margin_volatility: float  # std-dev of operating margin, as a fraction
    margin_change: float  # last minus first operating margin, as a fraction
    revenue_decline_years: int
    negative_fcf_years: int
    net_debt_to_ebit: float | None
    interest_coverage: float
    debt_to_equity: float
    beta: float


def _f(x) -> float:
    """Plain float; NaN for anything missing or non-numeric (never numpy scalars, which break statistics)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def risk_metrics(statements: pd.DataFrame, beta: float) -> RiskMetrics:
    """Divide-by-zero safe: a year with zero revenue has no margin, zero equity gives infinite leverage,
    and missing interest expense gives NaN coverage (no flag either way) rather than a crash."""
    df = statements.sort_values("year").reset_index(drop=True)
    revenue = [_f(v) for v in df["revenue"]]
    margins = [_f(oi) / r for oi, r in zip(df["operating_income"], revenue, strict=True)
               if math.isfinite(r) and r > 0 and math.isfinite(_f(oi))]
    fcf = [_f(a) - _f(b) for a, b in zip(df["operating_cash_flow"], df["capex"], strict=True)]
    last = df.iloc[-1]
    ebit, interest = _f(last.operating_income), _f(last.interest_expense)
    debt, equity = _f(last.total_debt), _f(last.total_equity)
    net_debt = debt - _f(last.cash)
    if interest == 0:
        coverage = math.inf  # no interest to cover
    else:
        coverage = ebit / interest  # NaN when interest expense is missing
    if equity == 0:
        d_to_e = math.inf if debt > 0 else 0.0
    else:
        d_to_e = debt / equity  # negative when equity is negative: flagged separately
    return RiskMetrics(
        margin_volatility=statistics.pstdev(margins) if len(margins) > 1 else 0.0,
        margin_change=margins[-1] - margins[0] if margins else 0.0,
        revenue_decline_years=sum(1 for a, b in zip(revenue, revenue[1:], strict=False) if b < a),
        negative_fcf_years=sum(1 for f in fcf if f < 0),
        net_debt_to_ebit=(net_debt / ebit) if ebit > 0 else None,
        interest_coverage=coverage,
        debt_to_equity=d_to_e,
        beta=beta,
    )


class RiskFlag(BaseModel):
    code: str
    title: str
    severity: str  # low | medium | high
    metric: str  # RiskMetrics field (or "news_events") the flag is computed from
    value: float | None
    threshold: float | None
    detail: str


# (code, title, metric, comparison, medium threshold, high threshold)
_RULES: list[tuple[str, str, str, str, float, float]] = [
    ("leverage", "Balance-sheet leverage", "debt_to_equity", ">", 0.5, 1.0),
    ("net_debt", "Net debt relative to earnings", "net_debt_to_ebit", ">", 2.0, 3.5),
    ("coverage", "Thin interest coverage", "interest_coverage", "<", 6.0, 3.0),
    ("margin_compression", "Operating margin compression", "margin_change", "<", -0.02, -0.05),
    ("margin_volatility", "Volatile operating margins", "margin_volatility", ">", 0.02, 0.04),
    ("revenue_decline", "Revenue declines", "revenue_decline_years", ">=", 1, 2),
    ("negative_fcf", "Negative free cash flow years", "negative_fcf_years", ">=", 1, 2),
    ("beta", "High market sensitivity (beta)", "beta", ">", 1.25, 1.5),
]
_HEADLINE_EVENTS_HIGH = {"litigation", "regulatory", "product recall", "credit/analyst downgrade"}


def risk_flags(metrics: RiskMetrics, news_events: list[str] | None = None) -> list[RiskFlag]:
    """Rule-based risk flags. Thresholds are explicit so every flag is auditable."""
    flags: list[RiskFlag] = []
    de = metrics.debt_to_equity
    if de is not None and (de < 0 or de == math.inf):
        # zero or negative book equity with debt outstanding: D/E is meaningless but the risk is the highest
        flags.append(RiskFlag(code="negative_equity", title="Zero or negative shareholders' equity",
                              severity="high", metric="debt_to_equity", value=None, threshold=None,
                              detail="total equity is zero or negative while debt is outstanding"))
    for code, title, metric, op, medium, high in _RULES:
        value = getattr(metrics, metric)
        if value is None or not math.isfinite(value):
            continue
        if code == "leverage" and value < 0:
            continue  # handled by negative_equity
        breach = {">": lambda v, t: v > t, "<": lambda v, t: v < t, ">=": lambda v, t: v >= t}[op]
        if breach(value, high):
            severity, threshold = "high", high
        elif breach(value, medium):
            severity, threshold = "medium", medium
        else:
            continue
        flags.append(RiskFlag(code=code, title=title, severity=severity, metric=metric, value=float(value),
                              threshold=float(threshold), detail=f"{metric} {op} {threshold}"))
    events = sorted(set(news_events or []))
    if events:
        severity = "high" if len(_HEADLINE_EVENTS_HIGH & set(events)) >= 2 else "medium"
        flags.append(RiskFlag(code="news_events", title="Event risk in recent headlines", severity=severity,
                              metric="news_events", value=float(len(events)), threshold=None,
                              detail=", ".join(events)))
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(flags, key=lambda f: order[f.severity])
