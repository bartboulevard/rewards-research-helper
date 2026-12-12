"""Ühiktestid adaptiivse few-shot mälu järjestamisele ja eelistuste kokkuvõtetele.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - pytest dokumentatsioon (https://docs.pytest.org/)
Muu oluline info:
    - Kontrollib teksti tokeniseerimist, varasemate sammude punktisüsteemi,
      korduvate päringute välistamist ja eelistuste kokkuvõtte lävendit.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from rewards_helper.db import Database
from rewards_helper.memory import AdaptiveMemory, score_transition, tokenize
from rewards_helper.models import FollowUpSuggestion, TrailTransition


def test_tokenize_filters_stop_words_and_short_tokens() -> None:
    tokens = tokenize("How do solid-state batteries work vs lithium-ion?")
    assert "solid" in tokens
    assert "state" in tokens
    assert "batteries" in tokens
    assert "lithium" in tokens
    assert "how" not in tokens
    assert "do" not in tokens
    assert "vs" not in tokens


def test_score_transition_prefers_topic_overlap_and_upvotes() -> None:
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    related_upvoted = TrailTransition(
        step_id=1,
        session_id=1,
        prior_queries=["how do solid-state batteries work"],
        chosen_query="solid state battery dendrite prevention",
        angle="deep_dive",
        reason="Explores key engineering bottleneck.",
        rating=1,
        created_at=now - timedelta(days=2),
    )
    related_unrated = related_upvoted.model_copy(update={"step_id": 2, "rating": 0})
    unrelated_upvoted = TrailTransition(
        step_id=3,
        session_id=2,
        prior_queries=["sourdough starter hydration ratios"],
        chosen_query="best flour for sourdough crust",
        angle="practical",
        reason="Practical baking guidance.",
        rating=1,
        created_at=now - timedelta(hours=1),
    )

    current = ["solid-state batteries energy density"]
    s_rel_up = score_transition(related_upvoted, current, now=now)
    s_rel_unrated = score_transition(related_unrated, current, now=now)
    s_unrel_up = score_transition(unrelated_upvoted, current, now=now)

    assert s_rel_up > s_rel_unrated
    assert s_rel_up > s_unrel_up


def test_adaptive_memory_selects_ranked_examples_and_excludes_seen(tmp_path: Path) -> None:
    db = Database(tmp_path / "memory.db")
    try:
        s1, seed1 = db.create_session("solid state batteries", "qwen2.5:3b")
        steps1 = db.add_suggestions(
            s1.id,
            seed1.id,
            [
                FollowUpSuggestion(
                    query="solid state electrolyte materials",
                    angle="deep_dive",
                    reason="Explains ceramic vs sulfide electrolytes.",
                ),
                FollowUpSuggestion(
                    query="solid state battery manufacturing cost",
                    angle="counterpoint",
                    reason="Covers production bottlenecks.",
                ),
            ],
        )
        db.mark_step_chosen(steps1[0].id)
        db.set_step_rating(steps1[0].id, 1)
        db.mark_step_chosen(steps1[1].id)
        # Downvoted step should not appear in positive transitions
        db.set_step_rating(steps1[1].id, -1)

        s2, seed2 = db.create_session("mechanical keyboard switches", "qwen2.5:3b")
        steps2 = db.add_suggestions(
            s2.id,
            seed2.id,
            [
                FollowUpSuggestion(
                    query="tactile vs linear keyboard switches",
                    angle="comparison",
                    reason="Compares typing feel.",
                )
            ],
        )
        db.mark_step_chosen(steps2[0].id)

        memory = AdaptiveMemory(db)

        selected = memory.select_few_shot(["solid state batteries overview"], limit=5)
        assert len(selected) == 2
        assert selected[0].chosen_query == "solid state electrolyte materials"

        # Already-seen query in current trail must be excluded
        filtered = memory.select_few_shot(
            ["solid state batteries", "solid state electrolyte materials"],
            limit=5,
        )
        assert all(t.chosen_query != "solid state electrolyte materials" for t in filtered)
    finally:
        db.close()


def test_preference_summary_threshold_and_angles(tmp_path: Path) -> None:
    db = Database(tmp_path / "prefs.db")
    try:
        memory = AdaptiveMemory(db)
        assert memory.build_preference_summary(min_samples=3) is None

        s, seed = db.create_session("rust async runtime", "qwen2.5:3b")
        steps = db.add_suggestions(
            s.id,
            seed.id,
            [
                FollowUpSuggestion(
                    query="tokio work stealing scheduler",
                    angle="deep_dive",
                    reason="Internal architecture.",
                ),
                FollowUpSuggestion(
                    query="rust pin and unpin explained",
                    angle="deep_dive",
                    reason="Core language detail.",
                ),
                FollowUpSuggestion(
                    query="tokio vs async-std benchmarks",
                    angle="comparison",
                    reason="Direct comparison.",
                ),
                FollowUpSuggestion(
                    query="when not to use async rust",
                    angle="counterpoint",
                    reason="Tradeoffs.",
                ),
            ],
        )
        for st in steps:
            db.mark_step_chosen(st.id)

        summary = memory.build_preference_summary(min_samples=3)
        assert summary is not None
        assert "deep_dive (2)" in summary
        assert "less often" in summary
    finally:
        db.close()
