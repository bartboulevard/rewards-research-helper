"""Ühiktestid OllamaClient (respx abil simuleeritud HTTP) ja MockLLMClient klassidele.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - pytest ja pytest-asyncio dokumentatsioon (https://docs.pytest.org/)
    - RESPX HTTPX-i testimisteegi dokumentatsioon (https://lundberg.github.io/respx/)
Muu oluline info:
    - Testib päringute koostamist, ühenduse kontrolli, duplikaatide eemaldamist
      ja veakäsitlust ilma päris võrguliikluse või töötava Ollama serverita.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest
import respx

from rewards_helper.config import Settings
from rewards_helper.llm import (
    LLMError,
    MockLLMClient,
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaUnavailableError,
    build_chat_messages,
)
from rewards_helper.models import FollowUpBatch, FollowUpSuggestion, TrailTransition


def _sample_batch_json(queries: list[str] | None = None) -> str:
    qs = queries or [
        "solid state electrolyte chemistry",
        "solid state vs lithium ion lifespan",
        "automakers testing solid state cells",
    ]
    batch = FollowUpBatch(
        suggestions=[
            FollowUpSuggestion(
                query=q,
                angle=["deep_dive", "comparison", "practical"][idx % 3],  # type: ignore[arg-type]
                reason=f"Natural follow-up exploring {q}.",
            )
            for idx, q in enumerate(qs)
        ]
    )
    return batch.model_dump_json()


def test_build_chat_messages_injects_profile_and_few_shot() -> None:
    few_shot = [
        TrailTransition(
            step_id=1,
            session_id=1,
            prior_queries=["what is eBPF"],
            chosen_query="eBPF verifier safety rules",
            angle="deep_dive",
            reason="Explains kernel safety guarantees.",
            rating=1,
            created_at=datetime.now(timezone.utc),
        )
    ]
    msgs = build_chat_messages(
        trail_queries=["how do solid-state batteries work"],
        few_shot=few_shot,
        preference_summary="User frequently prefers deep_dive (4) follow-ups.",
        count=4,
    )
    assert msgs[0]["role"] == "system"
    assert "deep_dive (4)" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert "what is eBPF" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert "eBPF verifier safety rules" in msgs[2]["content"]
    assert msgs[-1]["role"] == "user"
    assert "how do solid-state batteries work" in msgs[-1]["content"]


@respx.mock
async def test_ollama_health_check_reachable_and_installed() -> None:
    settings = Settings(_env_file=None, ollama_base_url="http://localhost:11434", ollama_model="qwen2.5:3b")
    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:latest"}]},
        )
    )
    client = OllamaClient(settings)
    status = await client.health_check()
    assert status.reachable is True
    assert status.configured_model_installed is True
    assert "qwen2.5:3b" in status.available_models
    assert status.error is None


@respx.mock
async def test_ollama_health_check_missing_model() -> None:
    settings = Settings(_env_file=None, ollama_base_url="http://localhost:11434", ollama_model="qwen2.5:3b")
    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
    )
    client = OllamaClient(settings)
    status = await client.health_check()
    assert status.reachable is True
    assert status.configured_model_installed is False
    assert status.error is not None and "ollama pull qwen2.5:3b" in status.error


@respx.mock
async def test_ollama_health_check_unreachable() -> None:
    settings = Settings(_env_file=None, ollama_base_url="http://localhost:11434", ollama_model="qwen2.5:3b")
    respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("connection refused"))
    client = OllamaClient(settings)
    status = await client.health_check()
    assert status.reachable is False
    assert status.configured_model_installed is False
    assert status.error is not None


@respx.mock
async def test_ollama_suggest_followups_structured_and_deduplicated() -> None:
    settings = Settings(_env_file=None, ollama_base_url="http://localhost:11434", ollama_model="qwen2.5:3b")
    route = respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": _sample_batch_json(
                        [
                            "how do solid-state batteries work",  # duplicate of seed -> filtered
                            "solid state electrolyte chemistry",
                            "solid state electrolyte chemistry",  # duplicate -> filtered
                            "solid state vs lithium ion lifespan",
                        ]
                    ),
                }
            },
        )
    )
    client = OllamaClient(settings)
    batch = await client.suggest_followups(["how do solid-state batteries work"])

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content)
    assert sent_payload["model"] == "qwen2.5:3b"
    assert sent_payload["stream"] is False
    assert "properties" in sent_payload["format"]

    queries = [s.query for s in batch.suggestions]
    assert queries == [
        "solid state electrolyte chemistry",
        "solid state vs lithium ion lifespan",
    ]


@respx.mock
async def test_ollama_suggest_followups_errors() -> None:
    settings = Settings(_env_file=None, ollama_base_url="http://localhost:11434", ollama_model="qwen2.5:3b")
    client = OllamaClient(settings)

    respx.post("http://localhost:11434/api/chat").mock(side_effect=httpx.ConnectError("offline"))
    with pytest.raises(OllamaUnavailableError):
        await client.suggest_followups(["test query"])

    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(404, json={"error": "model 'qwen2.5:3b' not found"})
    )
    with pytest.raises(OllamaModelNotFoundError):
        await client.suggest_followups(["test query"])

    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"role": "assistant", "content": "not json"}})
    )
    with pytest.raises(LLMError):
        await client.suggest_followups(["test query"])


async def test_mock_llm_client_multi_step_trail() -> None:
    client = MockLLMClient()
    health = await client.health_check()
    assert health.reachable is True
    assert health.configured_model_installed is True

    first = await client.suggest_followups(["how do solid-state batteries work"], count=4)
    assert len(first.suggestions) == 4
    assert len({s.angle for s in first.suggestions}) == 4

    second = await client.suggest_followups(
        ["how do solid-state batteries work", first.suggestions[0].query],
        count=4,
    )
    assert len(second.suggestions) == 4
    prior_lower = {"how do solid-state batteries work", first.suggestions[0].query.lower()}
    assert all(s.query.lower() not in prior_lower for s in second.suggestions)
