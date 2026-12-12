"""Shared helpers for the negative / adversarial tests."""
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from finagent.data import Universe, default_data_dir


class FakeLLM:
    """Stands in for a real model: returns attacker-/hallucination-controlled outputs per schema and records
    every prompt. A responder returning None means "the call failed", so the heuristic fallback is used."""

    mode = "fake-llm"
    offline = False

    def __init__(self, responders: dict[str, Callable] | None = None):
        self.responders = responders or {}
        self.prompts: list[tuple[str, str, str]] = []

    def _answer(self, system, prompt, schema, fallback):
        self.prompts.append((schema.__name__, system, prompt))
        fn = self.responders.get(schema.__name__)
        out = fn(prompt) if fn else None
        return fallback() if out is None else (out if isinstance(out, schema) else schema.model_validate(out))

    def structured(self, system, prompt, schema, fallback, effort="medium"):
        return self._answer(system, prompt, schema, fallback)

    async def astructured(self, system, prompt, schema, fallback, effort="medium"):
        return self._answer(system, prompt, schema, fallback)


def make_universe(tmp_path: Path, financials: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
                  companies: Callable[[list], list] | None = None, news: Callable[[list], list] | None = None
                  ) -> Universe:
    """Copy of the sample universe with targeted corruption applied."""
    d = tmp_path / "data"
    shutil.copytree(default_data_dir(), d)
    if financials:
        df = financials(pd.read_csv(d / "financials.csv"))
        df.to_csv(d / "financials.csv", index=False)
    if companies:
        (d / "companies.json").write_text(json.dumps(companies(json.loads((d / "companies.json").read_text()))))
    if news:
        (d / "news.json").write_text(json.dumps(news(json.loads((d / "news.json").read_text()))))
    return Universe(d)
