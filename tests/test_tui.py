"""Integratsioonitestid Textual terminaliliidesele (peata run_test režiimis).

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Textual testimisjuhend (https://textual.textualize.io/guide/testing/)
    - pytest ja pytest-asyncio dokumentatsioon (https://docs.pytest.org/)
Muu oluline info:
    - Käivitab RewardsResearchApp rakenduse mälus MockLLMClient ja ajutise
      SQLite andmebaasiga.
    - Kontrollib kontrollnimekirja, seeriaid, modaali, hargnevat uurimisteed,
      hindamist ja käsitsi brauseri avamist (monkeypatch abil).
"""

from __future__ import annotations

import webbrowser
from pathlib import Path

from textual.widgets import Checkbox, Input, ListView, Static

from rewards_helper.config import Settings
from rewards_helper.export import validate_jsonl_dataset
from rewards_helper.tui import RewardsResearchApp, SuggestionItem


async def test_tui_checklist_toggle_and_add_task_modal(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, db_path=tmp_path / "tui_tasks.db")
    app = RewardsResearchApp(settings=settings, use_mock=True)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        checkboxes = list(app.query("#checklist-container Checkbox"))
        assert len(checkboxes) == 3
        first_cb = checkboxes[0]
        assert isinstance(first_cb, Checkbox)
        assert first_cb.value is False

        # Toggle first task and confirm streak updates in DB and UI
        first_cb.toggle()
        await pilot.pause()
        stats = app.db.get_streak_stats()
        assert stats.completed_today == 1
        assert stats.current_streak == 1
        streak_text = str(app.query_one("#streak-card", Static).content)
        assert "Streak: 1d" in streak_text
        assert "Today:  1/3" in streak_text

        # Move focus off seed input so 'a' triggers Add Task modal
        first_cb.focus()
        await pilot.press("a")
        await pilot.pause()

        title_input = app.screen.query_one("#task-title-input", Input)
        title_input.value = "Read one daily tech article"
        await pilot.press("enter")
        await pilot.pause()

        updated_tasks = app.db.list_daily_tasks()
        assert any(t.title == "Read one daily tech article" for t in updated_tasks)
        assert len(list(app.query("#checklist-container Checkbox"))) == 4


async def test_tui_research_trail_branching_rating_and_browser(
    tmp_path: Path,
    monkeypatch,
) -> None:
    opened_urls: list[str] = []
    monkeypatch.setattr(webbrowser, "open_new_tab", lambda url: opened_urls.append(url) or True)

    export_file = tmp_path / "tui_export.jsonl"
    settings = Settings(_env_file=None, db_path=tmp_path / "tui_trail.db")
    app = RewardsResearchApp(settings=settings, use_mock=True, export_path=export_file)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # Submit seed query
        seed_input = app.query_one("#seed-input", Input)
        seed_input.value = "how do solid-state batteries work"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        list_view = app.query_one("#suggestions-list", ListView)
        items = [c for c in list_view.children if isinstance(c, SuggestionItem)]
        assert len(items) == 4
        first_step_id = items[0].step.id
        first_step_query = items[0].step.query

        # Upvote, clear, downvote, and upvote again via keyboard
        await pilot.press("+")
        await pilot.pause()
        assert app.db.get_step(first_step_id).rating == 1  # type: ignore[union-attr]

        await pilot.press("+")
        await pilot.pause()
        assert app.db.get_step(first_step_id).rating == 0  # type: ignore[union-attr]

        await pilot.press("-")
        await pilot.pause()
        assert app.db.get_step(first_step_id).rating == -1  # type: ignore[union-attr]

        await pilot.press("+")
        await pilot.pause()
        assert app.db.get_step(first_step_id).rating == 1  # type: ignore[union-attr]

        # Manual browser launches: 'o' opens Bing for highlighted suggestion, 'r' opens Rewards
        await pilot.press("o")
        await pilot.pause()
        assert app.db.get_step(first_step_id).opened_in_browser is True  # type: ignore[union-attr]

        await pilot.press("r")
        await pilot.pause()
        assert len(opened_urls) == 2
        assert opened_urls[0].startswith("https://www.bing.com/search?q=")
        assert opened_urls[1] == "https://rewards.bing.com/"

        # Select highlighted suggestion to advance the trail
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert app.current_step is not None
        assert app.current_step.id == first_step_id
        assert app.db.get_step(first_step_id).status == "chosen"  # type: ignore[union-attr]
        breadcrumb = str(app.query_one("#trail-breadcrumb", Static).content)
        assert "Trail (2):" in breadcrumb
        assert first_step_query in breadcrumb

        child_items = [c for c in list_view.children if isinstance(c, SuggestionItem)]
        assert len(child_items) == 4
        assert child_items[0].step.parent_step_id == first_step_id

        # Step back with 'b' and confirm original suggestions reload cleanly
        await pilot.press("b")
        await pilot.pause()
        assert app.current_step is not None
        assert app.current_step.parent_step_id is None
        restored_items = [c for c in list_view.children if isinstance(c, SuggestionItem)]
        assert [it.step.id for it in restored_items] == [it.step.id for it in items]

        # Export chosen/upvoted transition with 'e'
        await pilot.press("e")
        await pilot.pause()
        assert export_file.exists()
        assert validate_jsonl_dataset(export_file) == 1
        assert "Exported 1 trail transition" in str(app.query_one("#status-bar", Static).content)
