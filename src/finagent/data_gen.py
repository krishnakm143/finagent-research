"""Deterministic generator for the synthetic research universe.

Six FICTIONAL companies (made-up names and tickers) in two peer groups, with five fiscal
years of income statement, balance sheet and cash-flow lines, plus ~40 hand-written,
hand-labelled news headlines. Re-running the generator always produces byte-identical files.

    python -m finagent.data_gen            # writes into ./data
    python -m finagent.data_gen --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

YEARS = [2021, 2022, 2023, 2024, 2025]
SEED = 20260630

# All figures in USD millions except per-share price and share counts (millions).
PROFILES: dict[str, dict] = {
    "NOVQ": {
        "name": "Novaquant Semiconductors", "sector": "Technology", "industry": "Semiconductors",
        "description": "Designs AI accelerator and networking chips for hyperscale data centers.",
        "rev0": 4200, "growth": [0.21, 0.17, 0.08, 0.24],
        "gm": [0.56, 0.57, 0.55, 0.58, 0.60], "om": [0.24, 0.26, 0.21, 0.28, 0.31],
        "debt": [1800, 1700, 1650, 1500, 1300], "rate": 0.045, "tax": 0.16,
        "equity0": 6200, "payout": 0.35, "cash_pct": 0.25, "liab_pct": 0.22,
        "capex_pct": 0.11, "ocf_extra": 0.07, "shares": [612, 610, 607, 603, 598],
        "beta": 1.35, "price": 25.00,
    },
    "CRSN": {
        "name": "Corsana Cloud Software", "sector": "Technology", "industry": "Application Software",
        "description": "Subscription finance and planning software for mid-market enterprises.",
        "rev0": 1850, "growth": [0.31, 0.27, 0.22, 0.19],
        "gm": [0.74, 0.75, 0.76, 0.76, 0.77], "om": [0.04, 0.07, 0.10, 0.13, 0.15],
        "debt": [900, 900, 900, 900, 900], "rate": 0.05, "tax": 0.21,
        "equity0": 2100, "payout": 0.0, "cash_pct": 0.40, "liab_pct": 0.45,
        "capex_pct": 0.05, "ocf_extra": 0.11, "shares": [410, 418, 425, 431, 436],
        "beta": 1.20, "price": 24.50,
    },
    "PXLR": {
        "name": "Pixelore Devices", "sector": "Technology", "industry": "Consumer Electronics",
        "description": "Smartphones, tablets and headsets sold through carriers and retail.",
        "rev0": 9600, "growth": [0.04, -0.06, -0.03, 0.01],
        "gm": [0.31, 0.30, 0.28, 0.27, 0.27], "om": [0.09, 0.07, 0.05, 0.04, 0.035],
        "debt": [1500, 1650, 1800, 1900, 1950], "rate": 0.055, "tax": 0.22,
        "equity0": 5400, "payout": 0.40, "cash_pct": 0.08, "liab_pct": 0.30,
        "capex_pct": 0.03, "ocf_extra": 0.025, "shares": [880, 880, 879, 879, 878],
        "beta": 1.15, "price": 1.60,
    },
    "KSTL": {
        "name": "Kestrel Freight", "sector": "Industrials", "industry": "Trucking & Logistics",
        "description": "Asset-based truckload and intermodal freight across North America.",
        "rev0": 6100, "growth": [0.14, -0.08, 0.03, 0.06],
        "gm": [0.21, 0.23, 0.21, 0.22, 0.23], "om": [0.08, 0.10, 0.06, 0.07, 0.08],
        "debt": [2100, 2050, 2000, 1950, 1900], "rate": 0.05, "tax": 0.24,
        "equity0": 3100, "payout": 0.30, "cash_pct": 0.05, "liab_pct": 0.18,
        "capex_pct": 0.06, "ocf_extra": 0.065, "shares": [260, 257, 255, 252, 250],
        "beta": 1.05, "price": 10.50,
    },
    "GRWD": {
        "name": "Greenward Grid Systems", "sector": "Industrials", "industry": "Electrical Equipment",
        "description": "Transformers, switchgear and grid services; levered after a 2022 acquisition.",
        "rev0": 2900, "growth": [0.18, 0.04, 0.02, -0.03],
        "gm": [0.33, 0.31, 0.29, 0.27, 0.26], "om": [0.15, 0.13, 0.11, 0.09, 0.08],
        "debt": [1300, 2200, 2250, 2300, 2350], "rate": 0.062, "tax": 0.23,
        "equity0": 2600, "payout": 0.25, "cash_pct": 0.06, "liab_pct": 0.20,
        "capex_pct": 0.03, "ocf_extra": 0.035, "shares": [330, 338, 345, 349, 352],
        "beta": 1.40, "price": 3.20,
    },
    "BRMB": {
        "name": "Bramble Machinery", "sector": "Industrials", "industry": "Agricultural & Construction Machinery",
        "description": "Precision agriculture and compact construction equipment with aftermarket parts.",
        "rev0": 3400, "growth": [0.09, 0.11, 0.12, 0.13],
        "gm": [0.41, 0.41, 0.42, 0.43, 0.43], "om": [0.07, 0.08, 0.09, 0.10, 0.11],
        "debt": [600, 560, 500, 450, 400], "rate": 0.048, "tax": 0.23,
        "equity0": 2300, "payout": 0.30, "cash_pct": 0.10, "liab_pct": 0.20,
        "capex_pct": 0.04, "ocf_extra": 0.03, "shares": [150, 149, 148, 146, 145],
        "beta": 0.95, "price": 30.00,
    },
}

# (ticker, date, headline, source, hand label). Written and labelled by hand, not by the scorer.
NEWS: list[tuple[str, str, str, str, str]] = [
    ("NOVQ", "2026-01-28", "Novaquant beats quarterly estimates as AI accelerator demand surges", "Wirefeed", "positive"),
    ("NOVQ", "2026-02-12", "Novaquant raises full-year revenue guidance on strong data center orders", "Market Ledger", "positive"),
    ("NOVQ", "2026-03-05", "Novaquant wins multi-year supply agreement with major cloud provider", "Wirefeed", "positive"),
    ("NOVQ", "2026-03-30", "Export restrictions could weigh on Novaquant's China sales, analysts warn", "Capital Desk", "negative"),
    ("NOVQ", "2026-04-22", "Novaquant announces $2 billion share buyback program", "Market Ledger", "positive"),
    ("NOVQ", "2026-05-14", "Novaquant names new chief operating officer", "Wirefeed", "neutral"),
    ("NOVQ", "2026-06-09", "Novaquant shares slip after supplier reports wafer shortage", "Capital Desk", "negative"),
    ("CRSN", "2026-01-20", "Corsana Cloud posts record subscription growth, expands operating margin", "Wirefeed", "positive"),
    ("CRSN", "2026-02-18", "Corsana Cloud launches AI copilot for enterprise finance teams", "Tech Briefing", "neutral"),
    ("CRSN", "2026-03-11", "Corsana Cloud stock falls as customer churn ticks higher", "Capital Desk", "negative"),
    ("CRSN", "2026-04-02", "Corsana Cloud upgraded to outperform on improving profitability", "Market Ledger", "positive"),
    ("CRSN", "2026-04-29", "Corsana Cloud faces lawsuit over data privacy practices", "Wirefeed", "negative"),
    ("CRSN", "2026-05-21", "Corsana Cloud to present at annual technology conference", "Tech Briefing", "neutral"),
    ("CRSN", "2026-06-17", "Corsana Cloud completes acquisition of analytics startup", "Wirefeed", "neutral"),
    ("PXLR", "2026-01-15", "Pixelore Devices cuts outlook as smartphone demand weakens", "Wirefeed", "negative"),
    ("PXLR", "2026-02-09", "Pixelore recalls 200,000 tablets over battery overheating risk", "Capital Desk", "negative"),
    ("PXLR", "2026-03-03", "Pixelore downgraded to underperform amid margin pressure", "Market Ledger", "negative"),
    ("PXLR", "2026-03-26", "Pixelore unveils new flagship headset at product event", "Tech Briefing", "neutral"),
    ("PXLR", "2026-04-28", "Pixelore misses revenue estimates for third straight quarter", "Wirefeed", "negative"),
    ("PXLR", "2026-05-19", "Pixelore secures new retail distribution deal in Europe", "Market Ledger", "positive"),
    ("PXLR", "2026-06-12", "Pixelore announces restructuring plan and layoffs to cut costs", "Capital Desk", "negative"),
    ("KSTL", "2026-01-22", "Kestrel Freight reports steady volumes despite soft freight market", "Freight Weekly", "neutral"),
    ("KSTL", "2026-02-16", "Kestrel Freight expands intermodal network with new Midwest hub", "Wirefeed", "positive"),
    ("KSTL", "2026-03-09", "Diesel price spike pressures Kestrel Freight margins", "Capital Desk", "negative"),
    ("KSTL", "2026-04-23", "Kestrel Freight beats earnings expectations on cost discipline", "Market Ledger", "positive"),
    ("KSTL", "2026-05-07", "Kestrel Freight declares quarterly dividend", "Wirefeed", "neutral"),
    ("KSTL", "2026-05-28", "Kestrel Freight faces regulatory probe over driver safety records", "Freight Weekly", "negative"),
    ("KSTL", "2026-06-18", "Kestrel Freight wins logistics contract with national retailer", "Wirefeed", "positive"),
    ("GRWD", "2026-01-29", "Greenward Grid Systems shares tumble after guidance cut", "Capital Desk", "negative"),
    ("GRWD", "2026-02-24", "Rating agency places Greenward on watch for downgrade over debt load", "Market Ledger", "negative"),
    ("GRWD", "2026-03-19", "Greenward Grid Systems wins transmission upgrade contract", "Wirefeed", "positive"),
    ("GRWD", "2026-04-15", "Greenward delays project deliveries amid supply chain disruption", "Capital Desk", "negative"),
    ("GRWD", "2026-05-12", "Greenward Grid Systems appoints new chief financial officer", "Wirefeed", "neutral"),
    ("GRWD", "2026-06-23", "Greenward announces asset sale to reduce leverage", "Market Ledger", "positive"),
    ("BRMB", "2026-01-27", "Bramble Machinery reports record order backlog", "Wirefeed", "positive"),
    ("BRMB", "2026-02-25", "Bramble Machinery raises dividend for fifth consecutive year", "Market Ledger", "positive"),
    ("BRMB", "2026-03-24", "Bramble Machinery expands precision agriculture lineup", "Ag Equipment Today", "neutral"),
    ("BRMB", "2026-04-21", "Steel costs rise, posing headwind for Bramble Machinery", "Capital Desk", "negative"),
    ("BRMB", "2026-05-06", "Bramble Machinery beats estimates and lifts full-year outlook", "Wirefeed", "positive"),
    ("BRMB", "2026-06-25", "Bramble Machinery to hold investor day in September", "Wirefeed", "neutral"),
]

FIN_COLUMNS = [
    "ticker", "year", "revenue", "cogs", "operating_income", "interest_expense", "net_income",
    "total_assets", "total_equity", "total_debt", "cash", "operating_cash_flow", "capex", "shares_outstanding",
]


def _noise(rng: np.random.Generator, scale: float = 0.01) -> float:
    return float(1.0 + rng.normal(0.0, scale))


def build_financials() -> list[dict]:
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    for ticker, p in PROFILES.items():
        revenue = float(p["rev0"])
        equity = float(p["equity0"])
        for i, year in enumerate(YEARS):
            if i > 0:
                revenue *= 1.0 + p["growth"][i - 1]
            rev = revenue * _noise(rng, 0.004)
            cogs = rev * (1 - p["gm"][i]) * _noise(rng, 0.003)
            op_inc = rev * p["om"][i] * _noise(rng, 0.01)
            debt = float(p["debt"][i])
            interest = debt * p["rate"]
            net_income = (op_inc - interest) * (1 - p["tax"])
            equity = equity + net_income * (1 - p["payout"])
            cash = rev * p["cash_pct"] * _noise(rng, 0.03)
            assets = equity + debt + rev * p["liab_pct"]
            ocf = net_income + rev * p["ocf_extra"] * _noise(rng, 0.03)
            capex = rev * p["capex_pct"] * _noise(rng, 0.03)
            rows.append({
                "ticker": ticker, "year": year,
                "revenue": round(rev, 1), "cogs": round(cogs, 1), "operating_income": round(op_inc, 1),
                "interest_expense": round(interest, 1), "net_income": round(net_income, 1),
                "total_assets": round(assets, 1), "total_equity": round(equity, 1), "total_debt": round(debt, 1),
                "cash": round(cash, 1), "operating_cash_flow": round(ocf, 1), "capex": round(capex, 1),
                "shares_outstanding": float(p["shares"][i]),
            })
    return rows


def build_companies() -> list[dict]:
    out = []
    for ticker, p in PROFILES.items():
        peers = [t for t, q in PROFILES.items() if q["sector"] == p["sector"] and t != ticker]
        out.append({
            "ticker": ticker, "name": p["name"], "sector": p["sector"], "industry": p["industry"],
            "description": p["description"], "price": p["price"], "beta": p["beta"], "currency": "USD",
            "peers": peers, "fictional": True,
        })
    return out


def build_news() -> list[dict]:
    return [
        {"id": f"N{i + 1:03d}", "ticker": t, "date": d, "headline": h, "source": s, "label": lab}
        for i, (t, d, h, s, lab) in enumerate(NEWS)
    ]


def write_all(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "financials": out_dir / "financials.csv",
        "companies": out_dir / "companies.json",
        "news": out_dir / "news.json",
    }
    with paths["financials"].open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIN_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(build_financials())
    paths["companies"].write_text(json.dumps(build_companies(), indent=2) + "\n")
    paths["news"].write_text(json.dumps(build_news(), indent=2) + "\n")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic FinAgent research universe.")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name, path in write_all(args.out).items():
        print(f"wrote {name:<10} -> {path}")


if __name__ == "__main__":
    main()
