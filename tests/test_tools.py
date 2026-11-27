import math

import pandas as pd
import pytest

from finagent.data import load_universe
from finagent.tools.dcf import dcf_valuation, normalized_fcf
from finagent.tools.peers import compare_peers
from finagent.tools.ratios import cagr, compute_ratios
from finagent.tools.risk import RiskMetrics, risk_flags
from finagent.tools.sentiment import score_headlines, score_text


def test_universe_shape():
    u = load_universe()
    assert len(u.companies) == 6
    assert len(u.financials) == 30 and set(u.financials.year) == {2021, 2022, 2023, 2024, 2025}
    assert 35 <= len(u.news) <= 45


def test_ratios_math_on_hand_built_statements():
    df = pd.DataFrame([
        dict(ticker="TST", year=2021, revenue=100.0, cogs=60.0, operating_income=10.0, interest_expense=2.0,
             net_income=6.0, total_assets=200.0, total_equity=50.0, total_debt=40.0, cash=10.0,
             operating_cash_flow=12.0, capex=4.0, shares_outstanding=10.0),
        dict(ticker="TST", year=2023, revenue=121.0, cogs=70.0, operating_income=18.15, interest_expense=3.0,
             net_income=12.0, total_assets=220.0, total_equity=70.0, total_debt=35.0, cash=15.0,
             operating_cash_flow=20.0, capex=5.0, shares_outstanding=10.0),
    ])
    r = compute_ratios(df, price=24.0)
    assert r.operating_margin == pytest.approx(0.15)
    assert r.roe == pytest.approx(12.0 / 60.0)
    assert r.debt_to_equity == pytest.approx(0.5)
    assert r.fcf == pytest.approx(15.0) and r.fcf_yield == pytest.approx(15.0 / 240.0)
    assert r.revenue_cagr == pytest.approx(0.21)  # one compounding interval between the two rows
    assert r.pe == pytest.approx(24.0 / 1.2)
    assert math.isnan(cagr(-1, 10, 3))


def test_dcf_matches_closed_form_and_sensitivity_is_monotonic():
    # zero growth everywhere -> perpetuity: EV = FCF / WACC
    d = dcf_valuation(base_fcf=100, net_debt=0, shares=10, price=50, wacc=0.10, terminal_growth=0.0,
                      near_term_growth=0.0, growth_step=0.005)
    assert d.value_per_share == pytest.approx(100.0, rel=1e-6)
    grid = d.sensitivity.values
    for row in grid:  # higher terminal growth -> higher value
        assert row == sorted(row)
    for j in range(5):  # higher WACC -> lower value
        col = [grid[i][j] for i in range(5)]
        assert col == sorted(col, reverse=True)
    assert d.target_low <= d.value_per_share <= d.target_high
    assert normalized_fcf([1, 2, 3, 6]) == pytest.approx(11 / 3)
    with pytest.raises(ValueError):
        dcf_valuation(100, 0, 10, 50, wacc=0.03, terminal_growth=0.03, near_term_growth=0.0)


def test_sentiment_negation_phrases_and_recency():
    assert score_text("Company beats estimates")[0] > 0.2
    assert score_text("Company fails to beat estimates")[0] < 0
    s, _, events = score_text("Regulator opens probe; lawsuit filed")
    assert s < -0.2 and {"regulatory", "litigation"} <= set(events)
    summary = score_headlines([
        {"id": "a", "date": "2026-01-01", "headline": "Shares tumble on recall"},
        {"id": "b", "date": "2026-06-30", "headline": "Record quarter as orders surge"},
    ], as_of="2026-06-30")
    assert summary.score > 0  # the recent positive headline dominates


def test_sentiment_matches_hand_labels():
    u = load_universe()
    from finagent.tools.sentiment import label_for
    acc = sum(label_for(score_text(n["headline"])[0]) == n["label"] for n in u.news) / len(u.news)
    assert acc >= 0.9


def test_peers_and_risk_flags():
    u = load_universe()
    rs = {t: compute_ratios(u.statements(t), c.price) for t, c in u.companies.items()}
    pc = compare_peers(rs["BRMB"], {p: rs[p] for p in u.company("BRMB").peers})
    assert pc.metrics["operating_margin"].rank == 1 and pc.metrics["operating_margin"].group_size == 3
    m = RiskMetrics(margin_volatility=0.01, margin_change=-0.06, revenue_decline_years=0, negative_fcf_years=0,
                    net_debt_to_ebit=4.0, interest_coverage=2.5, debt_to_equity=0.3, beta=1.0)
    flags = {f.code: f.severity for f in risk_flags(m, ["litigation", "regulatory"])}
    assert flags == {"margin_compression": "high", "net_debt": "high", "coverage": "high", "news_events": "high"}
