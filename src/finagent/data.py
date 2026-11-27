"""Loads the synthetic universe (financial statements, company metadata, news)."""
from __future__ import annotations

import json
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

    def headlines(self, ticker: str) -> list[dict]:
        key = self.company(ticker).ticker
        return [n for n in self.news if n["ticker"] == key]


@lru_cache(maxsize=4)
def load_universe(data_dir: str | None = None) -> Universe:
    return Universe(Path(data_dir) if data_dir else None)
