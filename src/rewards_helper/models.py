"""Rakenduse domeeni- ja struktureeritud LLM-väljundi andmemudelid.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pydantic v2 dokumentatsioon (https://docs.pydantic.dev/latest/)
Muu oluline info:
    - Kirjeldab valideeritavad andmemudelid igapäevaste ülesannete,
      järjepidevuse statistika, uurimissessioonide ja järelpäringute jaoks.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

AngleType = Literal["deep_dive", "comparison", "practical", "counterpoint", "adjacent"]
StepStatus = Literal["seed", "suggested", "chosen", "dismissed"]


class FollowUpSuggestion(BaseModel):
    """Single LLM-proposed next search direction."""

    query: str = Field(
        min_length=2,
        max_length=160,
        description="Natural search query to explore next (3-10 words).",
    )
    angle: AngleType = Field(
        description="Exploration angle for this follow-up.",
    )
    reason: str = Field(
        min_length=4,
        max_length=240,
        description="Short one-sentence rationale explaining why this naturally follows.",
    )


class FollowUpBatch(BaseModel):
    """Structured batch of follow-up search suggestions returned by the LLM."""

    suggestions: list[FollowUpSuggestion] = Field(min_length=1, max_length=6)


class DailyTask(BaseModel):
    """A recurring daily checklist item with today's completion status."""

    id: int
    title: str
    url: str | None = None
    is_active: bool = True
    sort_order: int = 0
    completed_today: bool = False


class StreakStats(BaseModel):
    """Daily streak and completion summary."""

    current_streak: int
    best_streak: int
    completed_today: int
    total_today: int


class ResearchSession(BaseModel):
    """A single research exploration session starting from a seed query."""

    id: int
    seed_query: str
    model_name: str
    created_at: str


class TrailStep(BaseModel):
    """A node in a research trail (either seed, suggested, chosen, or dismissed)."""

    id: int
    session_id: int
    parent_step_id: int | None
    depth: int
    query: str
    angle: AngleType | None = None
    reason: str = ""
    status: StepStatus = "suggested"
    rating: int = 0
    opened_in_browser: bool = False
    created_at: str


class TrailTransition(BaseModel):
    """A recorded (history -> chosen next query) pair for adaptive memory and LoRA export."""

    step_id: int
    session_id: int
    prior_queries: list[str]
    chosen_query: str
    angle: AngleType
    reason: str
    rating: int
    created_at: datetime
