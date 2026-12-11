"""Negative tests: unknown tickers, missing fundamentals, divide-by-zero ratios, bad run ids."""
import asyncio
import math

import pytest
from helpers import make_universe

from finagent.agents import _clamp
from finagent.data import InsufficientDataError, UnknownTickerError
from finagent.graph import ResearchService, RunIdError
from finagent.llm import LLMClient
from finagent.tools.dcf import dcf_valuation, normalized_fcf
from finagent.tools.risk import risk_flags, risk_metrics


def svc_for(u) -> ResearchService:
    return ResearchService(universe=u, llm=LLMClient(offline=True))


def only_brmb(fn):
    """Apply a column edit to BRMB rows only."""
    def edit(df):
        mask = df.ticker == "BRMB"
        return fn(df, mask)
    return edit


@pytest.mark.parametrize("ticker", ["ZZZZ", "", "   ", "brmb ", "BRMB\x00", "../../etc/passwd", "NOVQ;DROP"])
def test_unknown_or_garbage_tickers_raise_before_any_graph_work(service, ticker):
    if ticker.strip().upper() == "BRMB":
        assert service.run(ticker).ticker == "BRMB"  # case and surrounding whitespace are normalised
        return
    with pytest.raises(UnknownTickerError):
        service.run(ticker)


def test_unknown_ticker_async_paths(service):
    async def consume():
        async for _ in service.astream("NOPE"):
            pass

    with pytest.raises(UnknownTickerError):
        asyncio.run(service.arun("NOPE"))
    with pytest.raises(UnknownTickerError):
        asyncio.run(consume())


@pytest.mark.parametrize("name,edit,companies,needle", [
    ("no statements", lambda df: df[df.ticker != "BRMB"], None, "no financial statements"),
    ("zero shares", only_brmb(lambda df, m: df.assign(shares_outstanding=df.shares_outstanding.where(~m, 0))),
     None, "shares outstanding must be positive"),
    ("missing net income", only_brmb(lambda df, m: df.assign(net_income=df.net_income.where(~m))),
     None, "missing net_income"),
    ("zero price", None, lambda cs: [{**c, "price": 0} if c["ticker"] == "BRMB" else c for c in cs],
     "share price must be a positive number"),
    ("negative price", None, lambda cs: [{**c, "price": -5} if c["ticker"] == "BRMB" else c for c in cs],
     "share price"),
])
def test_unusable_data_is_a_clean_domain_error(tmp_path, name, edit, companies, needle):
    svc = svc_for(make_universe(tmp_path, financials=edit, companies=companies))
    with pytest.raises(InsufficientDataError) as err:
        svc.run("BRMB")
    assert err.value.ticker == "BRMB" and any(needle in p for p in err.value.problems), err.value.problems
    assert svc.run("NOVQ").groundedness.rate == 1.0  # other tickers are unaffected


@pytest.mark.parametrize("name,edit", [
    ("single fiscal year", lambda df: df[(df.ticker != "BRMB") | (df.year == 2025)]),
    ("zero revenue in latest year", only_brmb(
        lambda df, m: df.assign(revenue=df.revenue.where(~(m & (df.year == 2025)), 0)))),
    ("zero interest expense", only_brmb(lambda df, m: df.assign(interest_expense=df.interest_expense.where(~m, 0)))),
    ("missing interest expense", only_brmb(lambda df, m: df.assign(interest_expense=df.interest_expense.where(~m)))),
    ("negative EBIT", only_brmb(lambda df, m: df.assign(operating_income=df.operating_income.where(~m, -100)))),
])
def test_soft_gaps_still_produce_a_fully_grounded_report(tmp_path, name, edit):
    r = svc_for(make_universe(tmp_path, financials=edit)).run("BRMB")
    assert r.groundedness.rate == 1.0 and not r.unresolved_issues
    text = " ".join([r.summary, *(t.claim for t in r.thesis), *(k.detail for k in r.risks)])
    assert "n/a" not in text and "nan" not in text.lower() and "inf" not in text.lower()


def test_missing_revenue_growth_does_not_default_to_the_growth_cap(tmp_path):
    """Regression: `min(0.15, nan)` is 0.15, so a NaN CAGR used to become the most aggressive assumption."""
    svc = svc_for(make_universe(tmp_path, financials=lambda df: df[(df.ticker != "BRMB") | (df.year == 2025)]))
    r = svc.run("BRMB")
    assert r.evidence["ratios.revenue_cagr"].value is None
    assert r.evidence["dcf.near_term_growth"].value == 0.0


@pytest.mark.parametrize("equity", [0, -500])
def test_zero_or_negative_equity_raises_a_high_severity_flag(tmp_path, equity):
    u = make_universe(tmp_path, financials=only_brmb(
        lambda df, m: df.assign(total_equity=df.total_equity.where(~m, equity))))
    r = svc_for(u).run("BRMB")
    assert any(k.title.startswith("Zero or negative") and k.severity == "high" for k in r.risks)
    assert r.groundedness.rate == 1.0


def test_no_headlines_for_ticker(tmp_path):
    r = svc_for(make_universe(tmp_path, news=lambda ns: [n for n in ns if n["ticker"] != "BRMB"])).run("BRMB")
    assert r.evidence["news.headline_count"].value == 0
    assert not any("headlines" in t.claim for t in r.thesis) and r.groundedness.rate == 1.0


def test_risk_metrics_divide_by_zero_cases():
    import pandas as pd
    base = dict(ticker="T", cogs=1.0, net_income=1.0, total_assets=10.0, cash=1.0, operating_cash_flow=2.0,
                capex=1.0, shares_outstanding=1.0)
    df = pd.DataFrame([
        {**base, "year": 2024, "revenue": 0.0, "operating_income": 1.0, "interest_expense": 0.0,
         "total_equity": 0.0, "total_debt": 5.0},
        {**base, "year": 2025, "revenue": 0.0, "operating_income": 1.0, "interest_expense": 0.0,
         "total_equity": 0.0, "total_debt": 5.0},
    ])
    m = risk_metrics(df, beta=1.0)  # used to raise (statistics on NaN/inf numpy scalars)
    assert m.margin_volatility == 0.0 and m.margin_change == 0.0
    assert m.interest_coverage == math.inf and m.debt_to_equity == math.inf
    codes = {f.code for f in risk_flags(m)}
    assert "negative_equity" in codes and "leverage" not in codes and "coverage" not in codes


@pytest.mark.parametrize("kw", [dict(shares=0), dict(shares=-1), dict(price=0), dict(price=float("nan")),
                                dict(base_fcf=float("nan")), dict(wacc=float("inf"))])
def test_dcf_rejects_degenerate_inputs(kw):
    args = dict(base_fcf=100.0, net_debt=0.0, shares=10.0, price=50.0, wacc=0.10, terminal_growth=0.02,
                near_term_growth=0.03)
    with pytest.raises(ValueError):
        dcf_valuation(**{**args, **kw})
    with pytest.raises(ValueError):
        normalized_fcf([float("nan")] * 3)


def test_clamp_never_maps_nan_to_the_upper_bound():
    assert _clamp(float("nan"), -0.03, 0.15, default=0.0) == 0.0
    assert _clamp(float("inf"), 0.075, 0.14) == 0.075
    assert _clamp(0.5, 0.0, 0.2) == 0.2


@pytest.mark.parametrize("bad", ["../x", "a" * 65, "id with space", "", "x\ny"])
def test_run_id_is_validated(service, bad):
    with pytest.raises(RunIdError):
        service.run("NOVQ", run_id=bad)


def test_run_id_cannot_be_reused(service):
    """Regression: re-invoking a finished thread appended to its reducers and treated the run as a revision."""
    service.run("NOVQ", run_id="reuse-me")
    with pytest.raises(RunIdError, match="already exists"):
        service.run("NOVQ", run_id="reuse-me")
    assert service.trace("reuse-me").path.count("planner") == 1
