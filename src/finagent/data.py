"""Loads the synthetic universe (financial statements, company metadata, news)."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd


def default_data_dir() -> Path:
    env = os.getenv("FINAGENT_DATA_DIR")
    if env:
        return Path(env)
    # src/finagent/data.py -> repo root / data
    return Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str
    industry: str
    description: str
    price: float
    beta: float
    peers: tuple[str, ...]


class UnknownTickerError(KeyError):
    pass


class InsufficientDataError(ValueError):
    """The ticker is covered, but its data cannot support a valuation (no statements, zero shares, ...)."""

    def __init__(self, ticker: str, problems: list[str]):
        self.ticker, self.problems = ticker, problems
        super().__init__(f"{ticker}: " + "; ".join(problems))


# Latest-year fields the ratios, DCF and risk tools cannot do without.
REQUIRED_FIELDS = ("revenue", "cogs", "operating_income", "net_income", "total_equity", "total_debt", "cash",
                   "operating_cash_flow", "capex", "shares_outstanding")


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


class Universe:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.financials = pd.read_csv(self.data_dir / "financials.csv").sort_values(["ticker", "year"])
        raw = json.loads((self.data_dir / "companies.json").read_text())
        self.companies: dict[str, Company] = {
            c["ticker"]: Company(
                ticker=c["ticker"], name=c["name"], sector=c["sector"], industry=c["industry"],
                description=c["description"], price=float(c["price"]), beta=float(c["beta"]),
                peers=tuple(c.get("peers", [])),
            )
            for c in raw
        }
        self.news: list[dict] = json.loads((self.data_dir / "news.json").read_text())
        self.as_of: str = max(n["date"] for n in self.news) if self.news else "2026-06-30"

    def company(self, ticker: str) -> Company:
        key = ticker.strip().upper()
        if key not in self.companies:
            raise UnknownTickerError(key)
        return self.companies[key]

    def statements(self, ticker: str) -> pd.DataFrame:
        key = self.company(ticker).ticker
        return self.financials[self.financials["ticker"] == key].reset_index(drop=True)

    def data_problems(self, ticker: str) -> list[str]:
        """Reasons the ticker cannot be valued. Empty list means the run can proceed.

        Soft gaps (one fiscal year, missing interest expense, zero revenue in a year) are not listed: the
        tools report those metrics as n/a. Hard gaps would crash the DCF or make it meaningless."""
        c = self.company(ticker)
        problems: list[str] = []
        if not _finite(c.price) or c.price <= 0:
            problems.append(f"share price must be a positive number (got {c.price})")
        st = self.statements(c.ticker)
        if st.empty:
            return problems + ["no financial statements on file"]
        missing_cols = [f for f in REQUIRED_FIELDS if f not in st.columns]
        if missing_cols:
            return problems + [f"statements lack columns: {', '.join(missing_cols)}"]
        last = st.sort_values("year").iloc[-1]
        bad = [f for f in REQUIRED_FIELDS if not _finite(last[f])]
        if bad:
            problems.append(f"FY{last.year} is missing {', '.join(bad)}")
        if _finite(last.shares_outstanding) and float(last.shares_outstanding) <= 0:
            problems.append(f"FY{last.year} shares outstanding must be positive")
        return problems

    def require_valuable(self, ticker: str) -> Company:
        """`company()` plus `data_problems()`: raise UnknownTickerError / InsufficientDataError early."""
        c = self.company(ticker)
        problems = self.data_problems(c.ticker)
        if problems:
            raise InsufficientDataError(c.ticker, problems)
        return c

    def headlines(self, ticker: str) -> list[dict]:
        key = self.company(ticker).ticker
        return [n for n in self.news if n["ticker"] == key]


@lru_cache(maxsize=4)
def load_universe(data_dir: str | None = None) -> Universe:
    return Universe(Path(data_dir) if data_dir else None)
