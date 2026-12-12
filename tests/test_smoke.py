"""Esmased suitsutestid projekti struktuurile, andmekihile ja käsurealiidesele.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - pytest dokumentatsioon (https://docs.pytest.org/)
Muu oluline info:
    - Kontrollib paketi versiooni, platvormiüleseid vaikesätteid, SQLite
      andmebaasi põhioperatsioone ning käsurea --info ja --suggest --mock lippe.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from rewards_helper import __version__
from rewards_helper.__main__ import main
from rewards_helper.config import Settings
from rewards_helper.db import Database
from rewards_helper.models import FollowUpSuggestion


def test_version_present() -> None:
    assert __version__ == "0.1.0"


def test_settings_defaults_and_env_override(monkeypatch, tmp_path: Path) -> None:
    default_settings = Settings(_env_file=None)
    assert default_settings.db_path.name == "app.db"
    assert "rewards-research-helper" in str(default_settings.db_path)

    custom_db = tmp_path / "custom.db"
    monkeypatch.setenv("REWARDS_HELPER_DB_PATH", str(custom_db))
    monkeypatch.setenv("REWARDS_HELPER_OLLAMA_MODEL", "llama3.2:3b")
    overridden = Settings(_env_file=None)
    assert overridden.db_path == custom_db
    assert overridden.ollama_model == "llama3.2:3b"


def test_db_checklist_streaks_and_trails(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    try:
        tasks = db.list_daily_tasks()
        assert len(tasks) >= 3

        today = date(2026, 12, 10)
        yesterday = today - timedelta(days=1)

        assert db.toggle_task_completion(tasks[0].id, for_date=yesterday) is True
        assert db.toggle_task_completion(tasks[0].id, for_date=today) is True
        stats = db.get_streak_stats(today=today)
        assert stats.current_streak == 2
        assert stats.best_streak == 2
        assert stats.completed_today == 1

        session, seed = db.create_session("how do solid-state batteries work", "qwen2.5:3b")
        suggestions = db.add_suggestions(
            session.id,
            seed.id,
            [
                FollowUpSuggestion(
                    query="solid state vs lithium ion energy density",
                    angle="comparison",
                    reason="Compares performance against current commercial batteries.",
                )
            ],
        )
        chosen = db.mark_step_chosen(suggestions[0].id)
        db.set_step_rating(chosen.id, 1)

        transitions = db.get_positive_transitions()
        assert len(transitions) == 1
        assert transitions[0].prior_queries == ["how do solid-state batteries work"]
        assert transitions[0].chosen_query == "solid state vs lithium ion energy density"
        assert transitions[0].rating == 1
    finally:
        db.close()


def test_cli_version_and_info(capsys, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("REWARDS_HELPER_DB_PATH", str(tmp_path / "cli.db"))
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out

    assert main(["--info"]) == 0
    out = capsys.readouterr().out
    assert "Database path:" in out
    assert "Ollama model:" in out


def test_cli_suggest_mock_readonly_and_save(capsys, monkeypatch, tmp_path: Path) -> None:
    db_file = tmp_path / "cli_suggest.db"
    monkeypatch.setenv("REWARDS_HELPER_DB_PATH", str(db_file))

    assert main(["--suggest", "how do solid-state batteries work", "--mock"]) == 0
    out = capsys.readouterr().out
    assert "Seed query: how do solid-state batteries work" in out
    assert "mock-local" in out

    db = Database(db_file)
    try:
        assert db.list_recent_sessions() == []
    finally:
        db.close()

    assert main(["--suggest", "how do solid-state batteries work", "--mock", "--save"]) == 0
    out_saved = capsys.readouterr().out
    assert "Saved session" in out_saved

    db = Database(db_file)
    try:
        sessions = db.list_recent_sessions()
        assert len(sessions) == 1
        assert sessions[0].seed_query == "how do solid-state batteries work"
    finally:
        db.close()
