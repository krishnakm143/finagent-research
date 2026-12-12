"""Discounted cash flow valuation with a WACC x terminal-growth sensitivity table."""
from __future__ import annotations

import math

from pydantic import BaseModel


class SensitivityTable(BaseModel):
    waccs: list[float]
    growths: list[float]
    values: list[list[float]]  # values[i][j] -> waccs[i], growths[j]


class DCFResult(BaseModel):
    base_fcf: float
    wacc: float
    terminal_growth: float
    near_term_growth: float
    projected_fcf: list[float]
    enterprise_value: float
    equity_value: float
    value_per_share: float
    terminal_share_of_ev: float
    current_price: float
    upside: float
    target_low: float
    target_high: float
    sensitivity: SensitivityTable


def _per_share(base_fcf: float, net_debt: float, shares: float, wacc: float, g_term: float,
               g_near: float, years: int) -> tuple[float, float, float, list[float], float]:
    if wacc <= g_term + 0.005:
        raise ValueError(f"WACC {wacc:.3f} must exceed terminal growth {g_term:.3f} by at least 50bp")
    fcfs, pv, fcf = [], 0.0, base_fcf
    for t in range(1, years + 1):
        # growth fades linearly from near-term to terminal over the explicit horizon
        g = g_near + (g_term - g_near) * (t - 1) / max(years - 1, 1)
        fcf *= 1.0 + g
        fcfs.append(fcf)
        pv += fcf / (1.0 + wacc) ** t
    terminal = fcfs[-1] * (1.0 + g_term) / (wacc - g_term)
    pv_terminal = terminal / (1.0 + wacc) ** years
    ev = pv + pv_terminal
    equity = ev - net_debt
    per_share = max(equity, 0.0) / shares
    return per_share, ev, equity, fcfs, (pv_terminal / ev if ev else 0.0)


def dcf_valuation(
    base_fcf: float,
    net_debt: float,
    shares: float,
    price: float,
    wacc: float,
    terminal_growth: float,
    near_term_growth: float,
    years: int = 5,
    wacc_step: float = 0.01,
    growth_step: float = 0.005,
) -> DCFResult:
    """Two-stage DCF. The target range is the min/max of the inner 3x3 of a 5x5 sensitivity grid."""
    for name, v in (("base_fcf", base_fcf), ("net_debt", net_debt), ("wacc", wacc),
                    ("terminal_growth", terminal_growth), ("near_term_growth", near_term_growth)):
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite (got {v})")
    if not (math.isfinite(shares) and shares > 0):
        raise ValueError(f"shares outstanding must be positive (got {shares})")
    if not (math.isfinite(price) and price > 0):
        raise ValueError(f"share price must be positive (got {price})")
    value, ev, equity, fcfs, tv_share = _per_share(base_fcf, net_debt, shares, wacc, terminal_growth,
                                                   near_term_growth, years)
    waccs = [round(wacc + k * wacc_step, 4) for k in (-2, -1, 0, 1, 2)]
    growths = [round(terminal_growth + k * growth_step, 4) for k in (-2, -1, 0, 1, 2)]
    grid: list[list[float]] = []
    for w in waccs:
        row = []
        for g in growths:
            try:
                row.append(round(_per_share(base_fcf, net_debt, shares, w, g, near_term_growth, years)[0], 2))
            except ValueError:
                row.append(float("nan"))
        grid.append(row)
    inner = [grid[i][j] for i in (1, 2, 3) for j in (1, 2, 3) if grid[i][j] == grid[i][j]] or [round(value, 2)]
    return DCFResult(
        base_fcf=base_fcf, wacc=wacc, terminal_growth=terminal_growth, near_term_growth=near_term_growth,
        projected_fcf=[round(f, 1) for f in fcfs], enterprise_value=ev, equity_value=equity,
        value_per_share=round(value, 2), terminal_share_of_ev=tv_share, current_price=price,
        upside=value / price - 1.0,
        target_low=round(min(inner), 2), target_high=round(max(inner), 2),
        sensitivity=SensitivityTable(waccs=waccs, growths=growths, values=grid),
    )


def normalized_fcf(fcf_history: list[float], window: int = 3) -> float:
    """Average of the last `window` years of FCF: smooths capex lumpiness before capitalising it."""
    if not fcf_history:
        raise ValueError("empty FCF history")
    tail = [f for f in fcf_history[-window:] if math.isfinite(f)]
    if not tail:
        raise ValueError("no finite FCF in the normalisation window")
    return sum(tail) / len(tail)
