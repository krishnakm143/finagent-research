"""Thin LLM client: Groq or Claude when a key is configured, deterministic offline fallback otherwise.

Provider order (first match wins):
  1. LLM_OFFLINE=1                -> offline heuristics (CI, reproducible evals)
  2. LLM_PROVIDER=groq|anthropic  -> that provider, if its key is set
  3. GROQ_API_KEY                 -> Groq (free tier, OpenAI-compatible API; used for demos)
  4. ANTHROPIC_API_KEY            -> Claude
  5. otherwise                    -> offline heuristics

Every call site passes a `fallback` callable that produces the same Pydantic type from heuristics, so a
network error, rate limit or schema drift degrades to the offline answer instead of crashing.
Keys are read from the environment or a `.env` file in the working directory or a parent directory
(never commit it).

`structured` is the blocking call used by `graph.invoke`; `astructured` is the non-blocking twin used by
`graph.ainvoke` / `astream_events` (AsyncAnthropic, or httpx.AsyncClient for Groq), so concurrent graph
branches and concurrent runs share one event loop instead of one thread per in-flight request.

`simulated_latency_ms` (env FINAGENT_SIMULATED_LLM_MS) only applies in offline mode: every call sleeps
(`time.sleep` / `asyncio.sleep`) before returning the heuristic answer. It exists to benchmark the sync vs
async graph offline; it never changes any output.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"


def load_dotenv(start: Path | None = None) -> None:
    """Load KEY=VALUE lines from the nearest .env (cwd upwards) without overriding real env vars."""
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        f = d / ".env"
        if f.is_file():
            for line in f.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))
            return


def pick_provider() -> str:
    """'offline', 'groq' or 'anthropic' from the environment (see module docstring)."""
    load_dotenv()
    if os.getenv("LLM_OFFLINE", "").lower() in {"1", "true", "yes"}:
        return "offline"
    keys = {"groq": os.getenv("GROQ_API_KEY"), "anthropic": os.getenv("ANTHROPIC_API_KEY")}
    wanted = os.getenv("LLM_PROVIDER", "").lower()
    if wanted in keys:
        return wanted if keys[wanted] else "offline"
    return next((p for p in ("groq", "anthropic") if keys[p]), "offline")


@dataclass
class CallStats:
    calls: int = 0
    fallbacks: int = 0
    latency_ms: list[float] = field(default_factory=list)


def _env_latency_ms() -> float:
    try:
        v = float(os.getenv("FINAGENT_SIMULATED_LLM_MS", "0") or 0)
    except ValueError:
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


class LLMClient:
    def __init__(self, model: str | None = None, offline: bool | None = None, provider: str | None = None,
                 simulated_latency_ms: float | None = None, http_transport=None):
        self.provider = "offline" if offline else (provider or pick_provider())
        self.offline = self.provider == "offline"
        default = GROQ_DEFAULT_MODEL if self.provider == "groq" else ANTHROPIC_DEFAULT_MODEL
        wanted = model or os.getenv("LLM_MODEL") or default
        # a Claude model id left in LLM_MODEL (or a config default) must not be sent to Groq, and vice versa
        self.model = wanted if wanted.startswith("claude") == (self.provider != "groq") else default
        self.stats = CallStats()
        self.simulated_latency_ms = _env_latency_ms() if simulated_latency_ms is None else max(simulated_latency_ms, 0)
        self._client = None
        self._aclient = None
        self._http_transport = http_transport  # injectable httpx transport (tests use httpx.MockTransport)
        if self.provider == "anthropic":
            import anthropic  # imported lazily so offline/Groq modes have no hard dependency

            self._client = anthropic.Anthropic()

    @property
    def mode(self) -> str:
        return "offline-heuristic" if self.offline else f"{self.provider}:{self.model}"

    def structured(
        self,
        system: str,
        prompt: str,
        schema: type[T],
        fallback: Callable[[], T],
        effort: str = "medium",
    ) -> T:
        """Return a validated `schema` instance from the model, or from `fallback`."""
        self.stats.calls += 1
        if self.offline:
            if self.simulated_latency_ms:
                time.sleep(self.simulated_latency_ms / 1000)
            self.stats.fallbacks += 1
            return fallback()
        start = time.perf_counter()
        try:
            if self.provider == "groq":
                text = self._groq(system, prompt, schema, effort)
            else:
                text = self._anthropic(system, prompt, schema, effort)
            return schema.model_validate(json.loads(text))
        except Exception as exc:  # network, refusal, rate limit, schema drift -> degrade, never crash
            log.warning("LLM call failed (%s); using heuristic fallback", exc)
            self.stats.fallbacks += 1
            return fallback()
        finally:
            self.stats.latency_ms.append((time.perf_counter() - start) * 1000)

    async def astructured(
        self,
        system: str,
        prompt: str,
        schema: type[T],
        fallback: Callable[[], T],
        effort: str = "medium",
    ) -> T:
        """Async twin of `structured`: same contract, never blocks the event loop on network I/O."""
        self.stats.calls += 1
        if self.offline:
            if self.simulated_latency_ms:
                await asyncio.sleep(self.simulated_latency_ms / 1000)
            self.stats.fallbacks += 1
            return fallback()
        start = time.perf_counter()
        try:
            if self.provider == "groq":
                text = await self._agroq(system, prompt, schema, effort)
            else:
                text = await self._aanthropic(system, prompt, schema, effort)
            return schema.model_validate(json.loads(text))
        except asyncio.CancelledError:
            raise  # a timeout or client disconnect must cancel the run, not silently fall back
        except Exception as exc:
            log.warning("LLM call failed (%s); using heuristic fallback", exc)
            self.stats.fallbacks += 1
            return fallback()
        finally:
            self.stats.latency_ms.append((time.perf_counter() - start) * 1000)

    # -- providers ---------------------------------------------------------------------------------
    def _anthropic_kwargs(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> dict:
        return dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": _strict_schema(schema)}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    @staticmethod
    def _anthropic_text(response) -> str:
        if response.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        return next(b.text for b in response.content if b.type == "text")

    def _anthropic(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> str:
        response = self._client.beta.messages.create(**self._anthropic_kwargs(system, prompt, schema, effort))
        return self._anthropic_text(response)

    async def _aanthropic(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> str:
        if self._aclient is None:
            import anthropic

            self._aclient = anthropic.AsyncAnthropic()
        response = await self._aclient.beta.messages.create(**self._anthropic_kwargs(system, prompt, schema, effort))
        return self._anthropic_text(response)

    def _groq_body(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": 8192,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": _strict_schema(schema)},
            },
        }
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = effort if effort in {"low", "medium", "high"} else "medium"
        return body

    @staticmethod
    def _json_object_body(body: dict, schema: type[BaseModel]) -> dict:
        """Fallback for models without strict json_schema support: ask for plain JSON, let Pydantic validate."""
        body = json.loads(json.dumps(body))
        body["response_format"] = {"type": "json_object"}
        body["messages"][0]["content"] += ("\n\nReply with one JSON object matching this JSON schema:\n"
                                           + json.dumps(schema.model_json_schema()))
        return body

    def _groq(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> str:
        body = self._groq_body(system, prompt, schema, effort)
        try:
            data = groq_chat(body)
        except urllib.error.HTTPError as exc:
            if exc.code != 400:
                raise
            data = groq_chat(self._json_object_body(body, schema))
        return data["choices"][0]["message"]["content"]

    async def _agroq(self, system: str, prompt: str, schema: type[BaseModel], effort: str) -> str:
        import httpx  # a dependency of the anthropic SDK, so always installed

        body = self._groq_body(system, prompt, schema, effort)
        async with httpx.AsyncClient(transport=self._http_transport, timeout=60.0) as client:
            try:
                data = await agroq_chat(client, body)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 400:
                    raise
                data = await agroq_chat(client, self._json_object_body(body, schema))
        return data["choices"][0]["message"]["content"]


def groq_chat(body: dict, retries: int = 3, timeout: float = 60.0) -> dict:
    """POST a chat completion to Groq; waits and retries on 429 / 5xx (free-tier rate limits)."""
    req = urllib.request.Request(
        GROQ_URL, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "Content-Type": "application/json",
                 "User-Agent": "portfolio-llm-client/1.0"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if attempt == retries or exc.code not in (429, 500, 502, 503):
                raise
            try:  # retry-after may also be an HTTP date; fall back to exponential backoff
                wait = float(exc.headers.get("retry-after") or 2 ** attempt)
            except ValueError:
                wait = float(2 ** attempt)
            log.info("Groq %s; retrying in %.1fs", exc.code, wait)
            time.sleep(min(max(wait, 0.0), 30.0))
    raise RuntimeError("unreachable")


async def agroq_chat(client, body: dict, retries: int = 3) -> dict:
    """Async twin of `groq_chat` on an httpx.AsyncClient; same retry policy for 429 / 5xx."""
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "Content-Type": "application/json",
               "User-Agent": "portfolio-llm-client/1.0"}
    for attempt in range(retries + 1):
        resp = await client.post(GROQ_URL, json=body, headers=headers)
        if resp.status_code in (429, 500, 502, 503) and attempt < retries:
            try:
                wait = float(resp.headers.get("retry-after") or 2 ** attempt)
            except ValueError:
                wait = float(2 ** attempt)
            log.info("Groq %s; retrying in %.1fs", resp.status_code, wait)
            await asyncio.sleep(min(max(wait, 0.0), 30.0))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


def _strict_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema with additionalProperties=false on every object (required by strict output)."""
    schema = model.model_json_schema()

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
                node["required"] = list(node.get("properties", {}).keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema
