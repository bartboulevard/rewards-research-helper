"""Kergekaaluline väliste sõltuvusteta adaptiivne few-shot mälu SQLite uurimisteede põhjal.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pythoni standardteegi re ja datetime dokumentatsioon (https://docs.python.org/3/library/)
    - In-context few-shot õppimise ja Jaccardi sarnasuse põhimõtted
Muu oluline info:
    - Järjestab varasemad positiivsed üleminekud teema kattuvuse, hinnangu ja
      värskuse alusel ilma raskete masinõppeteekideta.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from rewards_helper.db import Database
from rewards_helper.models import TrailTransition

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "vs",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "work",
        "works",
    }
)


def tokenize(text: str) -> set[str]:
    """Extract normalized alphanumeric content tokens from text."""
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOP_WORDS}


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def score_transition(
    transition: TrailTransition,
    current_queries: list[str],
    now: datetime | None = None,
) -> float:
    """Score a historical transition for relevance to the current research trail."""
    ref_now = _as_utc(now or datetime.now(timezone.utc))
    created = _as_utc(transition.created_at)

    current_tokens: set[str] = set()
    for q in current_queries:
        current_tokens.update(tokenize(q))

    hist_tokens: set[str] = set()
    for q in transition.prior_queries:
        hist_tokens.update(tokenize(q))
    hist_tokens.update(tokenize(transition.chosen_query))

    if current_tokens and hist_tokens:
        overlap = len(current_tokens & hist_tokens) / len(current_tokens | hist_tokens)
    else:
        overlap = 0.0

    topic_score = overlap * 3.0
    rating_boost = 1.5 if transition.rating > 0 else 0.0
    age_days = max(0.0, (ref_now - created).total_seconds() / 86_400.0)
    recency_bonus = 0.5 / (1.0 + age_days / 14.0)

    return topic_score + rating_boost + recency_bonus


class AdaptiveMemory:
    """Ranks past positive trail transitions and summarizes angle preferences."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def select_few_shot(
        self,
        current_queries: list[str],
        limit: int = 5,
        now: datetime | None = None,
    ) -> list[TrailTransition]:
        """Return up to `limit` highest-scoring historical transitions for prompting."""
        if limit <= 0:
            return []

        seen_lower = {q.strip().lower() for q in current_queries if q.strip()}
        candidates = self._db.get_positive_transitions(include_unrated_chosen=True)

        scored: list[tuple[float, float, TrailTransition]] = []
        for transition in candidates:
            if transition.chosen_query.strip().lower() in seen_lower:
                continue
            score = score_transition(transition, current_queries, now=now)
            ts = _as_utc(transition.created_at).timestamp()
            scored.append((score, ts, transition))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def build_preference_summary(self, min_samples: int = 3) -> str | None:
        """Build a concise preference hint from historical exploration angle counts."""
        stats = self._db.get_angle_stats()
        total = sum(stats.values())
        if total < min_samples:
            return None

        ranked = sorted(stats.items(), key=lambda kv: (-kv[1], kv[0]))
        top_parts = [f"{angle} ({count})" for angle, count in ranked[:2]]
        summary = f"User frequently prefers {' and '.join(top_parts)} follow-ups"
        if len(ranked) >= 3:
            least_angle, least_count = ranked[-1]
            if least_count < ranked[0][1]:
                summary += f" and picks {least_angle} ({least_count}) less often"
        return summary + "."
