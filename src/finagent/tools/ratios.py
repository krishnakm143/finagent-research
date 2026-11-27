"""Financial ratio calculator: margins, ROE, leverage, free cash flow, growth, multiples."""
from __future__ import annotations

import math

import pandas as pd
from pydantic import BaseModel


class YearMetrics(BaseModel):
    year: int
    revenue: float
    gross_margin: float
    operating_margin: float
    net_margin: float
    fcf: float


class RatioResult(BaseModel):
    ticker: str
    year: int
    first_year: int
    revenue: float
    gross_margin: float
    operating_margin: float
    net_margin: float
    roe: float
    debt_to_equity: float
    net_debt: float
    interest_coverage: float
    fcf: float
    fcf_margin: float
    fcf_yield: float
    revenue_cagr: float
    eps: float
    pe: float | None
    ev_ebit: float | None
    market_cap: float
    history: list[YearMetrics]


def _safe_div(a: float, b: float) -> float:
    return a / b if b else math.nan


def cagr(first: float, last: float, periods: int) -> float:
    """Compound annual growth rate over `periods` compounding intervals."""
    if periods <= 0 or first <= 0 or last <= 0:
        return math.nan
    return (last / first) ** (1.0 / periods) - 1.0


def compute_ratios(statements: pd.DataFrame, price: float) -> RatioResult:
    """Compute ratios for the latest fiscal year (plus a per-year history) from statement rows."""
    if statements.empty:
        raise ValueError("no statements supplied")
    df = statements.sort_values("year").reset_index(drop=True)
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    history = [
        YearMetrics(
            year=int(r.year), revenue=float(r.revenue),
            gross_margin=_safe_div(r.revenue - r.cogs, r.revenue),
            operating_margin=_safe_div(r.operating_income, r.revenue),
            net_margin=_safe_div(r.net_income, r.revenue),
            fcf=float(r.operating_cash_flow - r.capex),
        )
        for r in df.itertuples()
    ]
    fcf = float(last.operating_cash_flow - last.capex)
    shares = float(last.shares_outstanding)
    market_cap = price * shares
    net_debt = float(last.total_debt - last.cash)
    eps = _safe_div(last.net_income, shares)
    avg_equity = (last.total_equity + prev.total_equity) / 2.0
    return RatioResult(
        ticker=str(last.ticker), year=int(last.year), first_year=int(df.iloc[0].year),
        revenue=float(last.revenue),
        gross_margin=history[-1].gross_margin,
        operating_margin=history[-1].operating_margin,
        net_margin=history[-1].net_margin,
        roe=_safe_div(last.net_income, avg_equity),
        debt_to_equity=_safe_div(last.total_debt, last.total_equity),
        net_debt=net_debt,
        interest_coverage=_safe_div(last.operating_income, last.interest_expense),
        fcf=fcf,
        fcf_margin=_safe_div(fcf, last.revenue),
        fcf_yield=_safe_div(fcf, market_cap),
        revenue_cagr=cagr(float(df.iloc[0].revenue), float(last.revenue), len(df) - 1),
        eps=eps,
        pe=_safe_div(price, eps) if eps > 0 else None,
        ev_ebit=_safe_div(market_cap + net_debt, last.operating_income) if last.operating_income > 0 else None,
        market_cap=market_cap,
        history=history,
    )
