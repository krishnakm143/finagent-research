"""Peer comparison: where does the company sit versus its peer group on each metric?"""
from __future__ import annotations

import math
import statistics

from pydantic import BaseModel

from .ratios import RatioResult

# metric -> True if higher is better
METRICS: dict[str, bool] = {
    "revenue_cagr": True,
    "operating_margin": True,
    "roe": True,
    "fcf_yield": True,
    "debt_to_equity": False,
    "pe": False,
    "ev_ebit": False,
}


class PeerMetric(BaseModel):
    metric: str
    value: float | None
    peer_median: float | None
    rank: int | None  # 1 = best in group (company included)
    group_size: int
    better_than_median: bool | None


class PeerComparison(BaseModel):
    ticker: str
    peers: list[str]
    metrics: dict[str, PeerMetric]


def _ok(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


def compare_peers(target: RatioResult, peers: dict[str, RatioResult]) -> PeerComparison:
    out: dict[str, PeerMetric] = {}
    for metric, higher_better in METRICS.items():
        value = getattr(target, metric)
        peer_vals = [getattr(r, metric) for r in peers.values() if _ok(getattr(r, metric))]
        if not _ok(value) or not peer_vals:
            out[metric] = PeerMetric(metric=metric, value=value if _ok(value) else None, peer_median=None,
                                     rank=None, group_size=len(peer_vals) + 1, better_than_median=None)
            continue
        group = sorted([value, *peer_vals], reverse=higher_better)
        median = statistics.median(peer_vals)
        out[metric] = PeerMetric(
            metric=metric, value=value, peer_median=median, rank=group.index(value) + 1,
            group_size=len(group),
            better_than_median=(value > median) if higher_better else (value < median),
        )
    return PeerComparison(ticker=target.ticker, peers=sorted(peers), metrics=out)
