"""Asünkroonne Ollama struktureeritud väljundiga klient ja võrguühenduseta näidisklient.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Ollama REST API ja struktureeritud väljundite dokumentatsioon (https://github.com/ollama/ollama/blob/main/docs/api.md)
    - HTTPX asünkroonse kliendi dokumentatsioon (https://www.python-httpx.org/async/)
Muu oluline info:
    - Kasutab Pydantic JSON-skeemi, et tagada korrektselt parsitavad järelpäringud.
    - Sisaldab võrguühenduseta MockLLMClient klassi testimiseks ja kiireks proovimiseks.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from rewards_helper.config import Settings
from rewards_helper.models import (
    AngleType,
    FollowUpBatch,
    FollowUpSuggestion,
    TrailTransition,
)


class LLMError(Exception):
    """Base error for LLM generation failures."""


class OllamaUnavailableError(LLMError):
    """Raised when the local Ollama server cannot be reached or times out."""


class OllamaModelNotFoundError(LLMError):
    """Raised when Ollama is reachable but the configured model is not installed."""


class OllamaHealthStatus(BaseModel):
    """Connectivity and model availability check result for Ollama."""

    reachable: bool
    configured_model: str
    configured_model_installed: bool
    available_models: list[str] = []
    error: str | None = None


class LLMClient(Protocol):
    """Common interface implemented by OllamaClient and MockLLMClient."""

    model_name: str

    async def health_check(self) -> OllamaHealthStatus: ...

    async def suggest_followups(
        self,
        trail_queries: list[str],
        few_shot: list[TrailTransition] | None = None,
        preference_summary: str | None = None,
        count: int = 4,
    ) -> FollowUpBatch: ...


SYSTEM_PROMPT = (
    "You are an interactive research trail assistant. Given a user's current sequence "
    "of search queries, propose natural, curious, specific follow-up search queries the "
    "user might genuinely want to read next.\n"
    "Rules:\n"
    "- Keep each query concise (3-10 words) and directly searchable.\n"
    "- Never repeat a query already in the trail.\n"
    "- Cover diverse angles from: deep_dive, comparison, practical, counterpoint, adjacent.\n"
    "- Provide a clear one-sentence reason for each suggestion.\n"
    "- Respond strictly in valid JSON matching the required schema."
)


def _format_trail_prompt(trail_queries: list[str], count: int | None = None) -> str:
    lines = ["Current research trail:"]
    for idx, q in enumerate(trail_queries, start=1):
        lines.append(f"{idx}. {q.strip()}")
    if count is not None:
        lines.append(
            f"\nSuggest {count} natural next search queries across different angles "
            "without repeating any query above."
        )
    return "\n".join(lines)


def build_chat_messages(
    trail_queries: list[str],
    few_shot: list[TrailTransition] | None = None,
    preference_summary: str | None = None,
    count: int = 4,
) -> list[dict[str, str]]:
    """Assemble system prompt, adaptive few-shot turns, and current trail prompt."""
    cleaned = [q.strip() for q in trail_queries if q.strip()]
    if not cleaned:
        raise ValueError("trail_queries must contain at least one non-empty query.")

    system_content = SYSTEM_PROMPT
    if preference_summary:
        system_content += f"\n\nObserved user curiosity profile: {preference_summary}"

    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]

    for ex in few_shot or []:
        assistant_payload = {
            "suggestions": [
                {
                    "query": ex.chosen_query,
                    "angle": ex.angle,
                    "reason": ex.reason or "Natural follow-up chosen by the user.",
                }
            ]
        }
        messages.append({"role": "user", "content": _format_trail_prompt(ex.prior_queries)})
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(assistant_payload, ensure_ascii=False),
            }
        )

    messages.append({"role": "user", "content": _format_trail_prompt(cleaned, count=count)})
    return messages


def _model_matches(configured: str, installed_names: list[str]) -> bool:
    target = configured.strip().lower()
    normalized_installed = {name.strip().lower() for name in installed_names}
    if target in normalized_installed:
        return True
    if ":" not in target and f"{target}:latest" in normalized_installed:
        return True
    if target.endswith(":latest") and target[:-7] in normalized_installed:
        return True
    return False


def _deduplicate_suggestions(
    batch: FollowUpBatch,
    trail_queries: list[str],
) -> FollowUpBatch:
    seen = {q.strip().lower() for q in trail_queries if q.strip()}
    unique: list[FollowUpSuggestion] = []
    for item in batch.suggestions:
        key = item.query.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    if not unique:
        raise LLMError("LLM returned only duplicate queries already present in the trail.")
    return FollowUpBatch(suggestions=unique)


class OllamaClient:
    """Async HTTP client for a local Ollama server with structured JSON output."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self.model_name = settings.ollama_model
        self._external_client = http_client

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._settings.ollama_base_url.rstrip("/"),
            timeout=self._settings.ollama_timeout_seconds,
        )

    async def _request(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        if self._external_client is not None:
            return await self._external_client.request(method, path, **kwargs)
        async with self._make_client() as client:
            return await client.request(method, path, **kwargs)

    async def health_check(self) -> OllamaHealthStatus:
        """Check whether Ollama is reachable and whether the configured model is pulled."""
        try:
            response = await self._request("GET", "/api/tags")
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            return OllamaHealthStatus(
                reachable=False,
                configured_model=self.model_name,
                configured_model_installed=False,
                available_models=[],
                error=(
                    f"Could not reach Ollama at {self._settings.ollama_base_url}: {exc}. "
                    "Start Ollama (`ollama serve`) or run with `--mock`."
                ),
            )
        except ValueError as exc:
            return OllamaHealthStatus(
                reachable=False,
                configured_model=self.model_name,
                configured_model_installed=False,
                available_models=[],
                error=f"Invalid JSON from Ollama /api/tags: {exc}",
            )

        models = [
            str(m.get("name", ""))
            for m in data.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        installed = _model_matches(self.model_name, models)
        error_msg = (
            None
            if installed
            else f"Model '{self.model_name}' is not installed. Run `ollama pull {self.model_name}`."
        )
        return OllamaHealthStatus(
            reachable=True,
            configured_model=self.model_name,
            configured_model_installed=installed,
            available_models=models,
            error=error_msg,
        )

    async def suggest_followups(
        self,
        trail_queries: list[str],
        few_shot: list[TrailTransition] | None = None,
        preference_summary: str | None = None,
        count: int = 4,
    ) -> FollowUpBatch:
        """Request structured follow-up search suggestions from Ollama."""
        messages = build_chat_messages(
            trail_queries=trail_queries,
            few_shot=few_shot,
            preference_summary=preference_summary,
            count=count,
        )
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "format": FollowUpBatch.model_json_schema(),
            "options": {"temperature": 0.7},
        }

        try:
            response = await self._request("POST", "/api/chat", json=payload)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise OllamaUnavailableError(
                f"Ollama server unreachable at {self._settings.ollama_base_url} ({exc}). "
                "Start Ollama or pass `--mock` for offline mode."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"HTTP error talking to Ollama: {exc}") from exc

        if response.status_code == 404:
            raise OllamaModelNotFoundError(
                f"Ollama model '{self.model_name}' not found. Run `ollama pull {self.model_name}`."
            )

        if response.status_code >= 400:
            body_text = response.text
            if "not found" in body_text.lower():
                raise OllamaModelNotFoundError(
                    f"Ollama model '{self.model_name}' not found. Run `ollama pull {self.model_name}`."
                )
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {body_text[:200]}")

        try:
            data = response.json()
            raw_content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected Ollama response structure: {exc}") from exc

        try:
            batch = FollowUpBatch.model_validate_json(raw_content)
        except ValidationError as exc:
            raise LLMError(f"Ollama output failed FollowUpBatch validation: {exc}") from exc

        return _deduplicate_suggestions(batch, trail_queries)


_LEADING_QUESTION_RE = re.compile(
    r"^(?:how\s+(?:do|does|did|to|is|are)|what\s+(?:is|are|was|were)|"
    r"why\s+(?:do|does|did|is|are)|when\s+(?:did|was|will)|where\s+(?:is|are)|"
    r"explain|overview\s+of)\s+",
    flags=re.IGNORECASE,
)


def _extract_topic(query: str) -> str:
    cleaned = query.strip().rstrip("?!.").strip()
    topic = _LEADING_QUESTION_RE.sub("", cleaned).strip()
    topic = re.sub(r"\s+work(?:s)?$", "", topic, flags=re.IGNORECASE).strip()
    return topic or cleaned or "this topic"


class MockLLMClient:
    """Deterministic offline LLM client for zero-setup demos and automated tests."""

    def __init__(self, model_name: str = "mock-local") -> None:
        self.model_name = model_name

    async def health_check(self) -> OllamaHealthStatus:
        return OllamaHealthStatus(
            reachable=True,
            configured_model=self.model_name,
            configured_model_installed=True,
            available_models=[self.model_name],
            error=None,
        )

    async def suggest_followups(
        self,
        trail_queries: list[str],
        few_shot: list[TrailTransition] | None = None,
        preference_summary: str | None = None,
        count: int = 4,
    ) -> FollowUpBatch:
        cleaned = [q.strip() for q in trail_queries if q.strip()]
        if not cleaned:
            raise ValueError("trail_queries must contain at least one non-empty query.")

        topic = _extract_topic(cleaned[-1])
        depth = len(cleaned)

        templates: list[tuple[AngleType, str, str]] = [
            (
                "deep_dive",
                f"{topic} architecture and core mechanism"
                if depth == 1
                else f"{topic} technical bottlenecks explained",
                f"Digs into the underlying mechanics behind {topic}.",
            ),
            (
                "comparison",
                f"{topic} vs current alternatives benchmarks"
                if depth == 1
                else f"{topic} cost and efficiency tradeoffs",
                f"Compares {topic} against competing approaches with concrete metrics.",
            ),
            (
                "practical",
                f"{topic} real world applications {2025 + (depth % 2)}",
                f"Shows where {topic} is being used outside labs or theory today.",
            ),
            (
                "counterpoint",
                f"{topic} main limitations and criticisms",
                f"Highlights practical challenges and skeptical views on {topic}.",
            ),
            (
                "adjacent",
                f"history and key breakthroughs behind {topic}",
                f"Explores the broader context and neighboring ideas around {topic}.",
            ),
        ]

        seen = {q.lower() for q in cleaned}
        suggestions: list[FollowUpSuggestion] = []
        for angle, query_text, reason in templates:
            if query_text.lower() in seen:
                query_text = f"{query_text} step {depth + 1}"
            suggestions.append(
                FollowUpSuggestion(query=query_text, angle=angle, reason=reason)
            )
            if len(suggestions) >= max(1, min(count, 6)):
                break

        return FollowUpBatch(suggestions=suggestions)
