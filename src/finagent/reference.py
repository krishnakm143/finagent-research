"""Rule-based reference rating, used by the evaluator to measure rating consistency.

Deliberately simpler than the synthesizer: valuation sets the base call, risk and news can only
downgrade it. It is an independent sanity check, not the synthesizer's own formula.
"""
from __future__ import annotations

from .models import Rating

BUY_UPSIDE = 0.15
SELL_UPSIDE = -0.15


def reference_rating(upside: float, high_risk_flags: int, sentiment: float) -> Rating:
    rating: Rating = "buy" if upside > BUY_UPSIDE else "sell" if upside < SELL_UPSIDE else "hold"
    if high_risk_flags >= 2 or sentiment < -0.3:
        rating = {"buy": "hold", "hold": "sell", "sell": "sell"}[rating]
    return rating


def rating_consistent_with_valuation(rating: Rating, upside: float) -> bool:
    """Hard guard used by the critic: never 'buy' below the price, never 'sell' with double-digit upside."""
    if rating == "buy":
        return upside > 0
    if rating == "sell":
        return upside < 0.10
    return True
