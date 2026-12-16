"""Interaktiivne Textual terminaliliides igapäevase abilise ja uurimistee jaoks.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Textual raamistiku ametlik dokumentatsioon (https://textual.textualize.io/)
Muu oluline info:
    - Kahe paaniga klaviatuuripõhine terminaliliides (vasakul igapäevane
      kontrollnimekiri ja seeria, paremal hargnev uurimistee).
    - Kasutab asünkroonseid Textual workereid, et LLM-i päringud ei blokeeriks
      kasutajaliidest.
    - Avab brauserilinke ainult kasutaja selgel klahvivajutusel ('o' ja 'r').
"""

from __future__ import annotations

from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    LoadingIndicator,
    Static,
)

from rewards_helper.browser import open_rewards_dashboard, open_search_query
from rewards_helper.config import Settings
from rewards_helper.db import Database
from rewards_helper.export import export_transitions_jsonl
from rewards_helper.llm import LLMClient, LLMError, MockLLMClient, OllamaClient
from rewards_helper.memory import AdaptiveMemory
from rewards_helper.models import ResearchSession, TrailStep


def _format_step_markup(step: TrailStep) -> tuple[str, str]:
    """Return (title_line, reason_line) for a suggestion list item."""
    angle_label = f"[{step.angle}]" if step.angle else "[seed]"
    badges: list[str] = []
    if step.rating > 0:
        badges.append("[+1]")
    elif step.rating < 0:
        badges.append("[-1]")
    if step.opened_in_browser:
        badges.append("[opened]")
    if step.status == "chosen":
        badges.append("[visited]")
    suffix = f" {' '.join(badges)}" if badges else ""
    title = f"{angle_label} {step.query}{suffix}"
    reason = step.reason or ""
    return title, reason


class SuggestionItem(ListItem):
    """ListView item representing a single TrailStep suggestion."""

    def __init__(self, step: TrailStep) -> None:
        super().__init__()
        self.step = step
        title, reason = _format_step_markup(step)
        self._title_widget = Static(title, classes="suggestion-title", markup=False)
        self._reason_widget = Static(reason, classes="suggestion-reason", markup=False)

    def compose(self) -> ComposeResult:
        yield self._title_widget
        yield self._reason_widget

    def update_step(self, step: TrailStep) -> None:
        self.step = step
        title, reason = _format_step_markup(step)
        self._title_widget.update(title)
        self._reason_widget.update(reason)


class AddTaskModal(ModalScreen[tuple[str, str | None] | None]):
    """Modal dialog for adding a custom task to the daily Rewards checklist."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="add-task-dialog"):
            yield Label("Add Daily Checklist Task")
            yield Input(placeholder="Task title (required)", id="task-title-input")
            yield Input(placeholder="Optional URL (https://...)", id="task-url-input")
            yield Static("", id="modal-error", markup=False)
            with Horizontal(id="modal-buttons"):
                yield Button("Cancel", id="modal-cancel")
                yield Button("Add", variant="primary", id="modal-add")

    def on_mount(self) -> None:
        self.query_one("#task-title-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _submit(self) -> None:
        title = self.query_one("#task-title-input", Input).value.strip()
        raw_url = self.query_one("#task-url-input", Input).value.strip()
        if not title:
            self.query_one("#modal-error", Static).update("Task title cannot be empty.")
            return
        self.dismiss((title, raw_url or None))

    @on(Button.Pressed, "#modal-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#modal-add")
    def _on_add(self) -> None:
        self._submit()

    @on(Input.Submitted, "#task-title-input")
    def _on_title_submit(self) -> None:
        self._submit()

    @on(Input.Submitted, "#task-url-input")
    def _on_url_submit(self) -> None:
        self._submit()


class RewardsResearchApp(App[None]):
    """Two-pane Textual TUI combining daily Rewards tracking and adaptive LLM trails."""

    TITLE = "Rewards Companion & Adaptive Research Trail"
    CSS_PATH = "styles.tcss"

    BINDINGS = [
        Binding("n", "focus_seed", "New Query"),
        Binding("o", "open_query", "Open in Bing"),
        Binding("r", "open_rewards", "Rewards"),
        Binding("+", "upvote", "+1"),
        Binding("-", "downvote", "-1"),
        Binding("b", "step_back", "Back"),
        Binding("a", "add_task", "Add Task"),
        Binding("e", "export_dataset", "Export"),
        Binding("q", "quit", "Quit"),
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
    ]

    def __init__(
        self,
        settings: Settings | None = None,
        client: LLMClient | None = None,
        db: Database | None = None,
        use_mock: bool = False,
        export_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings or Settings()
        self.use_mock = use_mock
        self.export_path = export_path or (Path.cwd() / "data" / "trails_sft.jsonl")
        self._owns_db = db is None
        self.db = db or Database(self.settings.db_path)
        self.memory = AdaptiveMemory(self.db)
        if client is not None:
            self.llm_client: LLMClient = client
        elif use_mock:
            self.llm_client = MockLLMClient()
        else:
            self.llm_client = OllamaClient(self.settings)

        self.current_session: ResearchSession | None = None
        self.current_step: TrailStep | None = None
        self._last_few_shot_count: int = 0
        self._suppress_checkbox_events = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="workspace"):
            with Vertical(id="left-pane"):
                yield Static("", id="streak-card", markup=False)
                yield Label("Daily Checklist", id="checklist-title")
                yield VerticalScroll(id="checklist-container")
                yield Static("[r] Rewards  |  [a] Add Task", id="left-hints", markup=False)
            with Vertical(id="right-pane"):
                with Horizontal(id="seed-bar"):
                    yield Input(
                        placeholder="Enter a seed query (e.g. how do solid-state batteries work)...",
                        id="seed-input",
                    )
                    yield Button("Explore", variant="primary", id="explore-btn")
                yield Static(
                    "Trail: Enter a seed query above to start exploring.",
                    id="trail-breadcrumb",
                    markup=False,
                )
                yield Static("", id="profile-hint", markup=False)
                yield LoadingIndicator(id="loading")
                yield ListView(id="suggestions-list")
                yield Static("Checking LLM backend...", id="status-bar", markup=False)
        yield Footer()

    async def on_mount(self) -> None:
        await self._refresh_checklist()
        self._refresh_profile_hint(few_shot_count=0)
        self.query_one("#seed-input", Input).focus()
        self._run_health_check()

    def on_unmount(self) -> None:
        if self._owns_db:
            self.db.close()

    # ------------------------------------------------------------------
    # Status & UI helpers
    # ------------------------------------------------------------------

    def _set_status(self, message: str) -> None:
        self.query_one("#status-bar", Static).update(message)

    def _set_loading(self, active: bool) -> None:
        indicator = self.query_one("#loading", LoadingIndicator)
        indicator.set_class(active, "visible")

    def _refresh_streak_card(self) -> None:
        stats = self.db.get_streak_stats(
            require_all=self.settings.require_all_tasks_for_streak,
        )
        text = (
            "Daily Rewards Companion\n"
            f"Streak: {stats.current_streak}d (Best: {stats.best_streak}d)\n"
            f"Today:  {stats.completed_today}/{stats.total_today} completed"
        )
        self.query_one("#streak-card", Static).update(text)

    async def _refresh_checklist(self) -> None:
        self._refresh_streak_card()
        container = self.query_one("#checklist-container", VerticalScroll)
        self._suppress_checkbox_events = True
        try:
            await container.remove_children()
            tasks = self.db.list_daily_tasks()
            for task in tasks:
                checkbox = Checkbox(
                    task.title,
                    value=task.completed_today,
                    id=f"task-{task.id}",
                )
                await container.mount(checkbox)
        finally:
            self._suppress_checkbox_events = False

    def _refresh_breadcrumb(self) -> None:
        widget = self.query_one("#trail-breadcrumb", Static)
        if self.current_step is None:
            widget.update("Trail: Enter a seed query above to start exploring.")
            return
        path = self.db.get_trail_path(self.current_step.id)
        trail_text = " -> ".join(step.query for step in path)
        widget.update(f"Trail ({len(path)}): {trail_text}")

    def _refresh_profile_hint(self, few_shot_count: int) -> None:
        summary = self.memory.build_preference_summary()
        parts = [f"Model: {self.llm_client.model_name}", f"Few-shot: {few_shot_count}"]
        if summary:
            parts.append(summary)
        self.query_one("#profile-hint", Static).update(" | ".join(parts))

    async def _render_suggestions(self, steps: list[TrailStep], focus_list: bool = True) -> None:
        list_view = self.query_one("#suggestions-list", ListView)
        await list_view.clear()
        for step in steps:
            await list_view.append(SuggestionItem(step))
        if steps:
            list_view.index = 0
            if focus_list:
                list_view.focus()

    def _highlighted_item(self) -> SuggestionItem | None:
        list_view = self.query_one("#suggestions-list", ListView)
        item = list_view.highlighted_child
        if isinstance(item, SuggestionItem):
            return item
        return None

    # ------------------------------------------------------------------
    # Async workers (Ollama / MockLLM)
    # ------------------------------------------------------------------

    @work(exclusive=True, group="health")
    async def _run_health_check(self) -> None:
        status = await self.llm_client.health_check()
        if self.use_mock or isinstance(self.llm_client, MockLLMClient):
            self._set_status(f"Mock mode active ({self.llm_client.model_name}) - offline demo")
            return
        if status.reachable and status.configured_model_installed:
            self._set_status(
                f"Ollama ready: {status.configured_model} ({self.settings.ollama_base_url})"
            )
        elif status.reachable:
            self._set_status(status.error or f"Model '{status.configured_model}' not installed.")
        else:
            self._set_status(
                status.error
                or f"Ollama unreachable at {self.settings.ollama_base_url} (use --mock for offline mode)."
            )

    @work(exclusive=True, group="suggest")
    async def _fetch_followups_for_current(self) -> None:
        if self.current_session is None or self.current_step is None:
            return

        session_id = self.current_session.id
        parent_step = self.current_step
        trail_path = self.db.get_trail_path(parent_step.id)
        trail_queries = [step.query for step in trail_path]

        few_shot = self.memory.select_few_shot(
            trail_queries,
            limit=self.settings.few_shot_limit,
        )
        preference_summary = self.memory.build_preference_summary()
        self._last_few_shot_count = len(few_shot)
        self._refresh_profile_hint(few_shot_count=self._last_few_shot_count)

        self._set_loading(True)
        self._set_status(f"Generating follow-ups for '{parent_step.query}'...")
        try:
            batch = await self.llm_client.suggest_followups(
                trail_queries=trail_queries,
                few_shot=few_shot,
                preference_summary=preference_summary,
            )
        except LLMError as exc:
            self._set_status(f"LLM error: {exc}")
            return
        finally:
            self._set_loading(False)

        created_steps = self.db.add_suggestions(session_id, parent_step.id, batch.suggestions)
        await self._render_suggestions(created_steps, focus_list=True)
        self._set_status(
            f"Loaded {len(created_steps)} suggestions. "
            "Enter: follow branch | o: open in Bing | +/-: rate | b: back"
        )

    # ------------------------------------------------------------------
    # Widget event handlers
    # ------------------------------------------------------------------

    @on(Checkbox.Changed)
    def _on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if self._suppress_checkbox_events:
            return
        checkbox_id = event.checkbox.id or ""
        if not checkbox_id.startswith("task-"):
            return
        task_id = int(checkbox_id.removeprefix("task-"))
        completed = self.db.toggle_task_completion(task_id)
        self._refresh_streak_card()
        state_word = "completed" if completed else "unchecked"
        self._set_status(f"Task '{event.checkbox.label}' {state_word}.")

    def _start_new_trail(self) -> None:
        seed_input = self.query_one("#seed-input", Input)
        seed_query = seed_input.value.strip()
        if not seed_query:
            self._set_status("Enter a non-empty seed query to start a research trail.")
            seed_input.focus()
            return
        session, seed_step = self.db.create_session(seed_query, self.llm_client.model_name)
        self.current_session = session
        self.current_step = seed_step
        self._refresh_breadcrumb()
        self._fetch_followups_for_current()

    @on(Input.Submitted, "#seed-input")
    def _on_seed_submitted(self) -> None:
        self._start_new_trail()

    @on(Button.Pressed, "#explore-btn")
    def _on_explore_pressed(self) -> None:
        self._start_new_trail()

    @on(ListView.Selected, "#suggestions-list")
    async def _on_suggestion_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SuggestionItem):
            return
        chosen = self.db.mark_step_chosen(event.item.step.id)
        self.current_step = chosen
        self._refresh_breadcrumb()

        existing_children = self.db.get_children(chosen.id)
        if existing_children:
            await self._render_suggestions(existing_children, focus_list=True)
            self._set_status(f"Loaded {len(existing_children)} saved follow-ups for '{chosen.query}'.")
        else:
            self._fetch_followups_for_current()

    # ------------------------------------------------------------------
    # Keyboard actions
    # ------------------------------------------------------------------

    def action_focus_seed(self) -> None:
        seed_input = self.query_one("#seed-input", Input)
        seed_input.value = ""
        seed_input.focus()

    def action_open_rewards(self) -> None:
        try:
            open_rewards_dashboard(self.settings)
            self._set_status(f"Opened Rewards dashboard ({self.settings.rewards_dashboard_url}).")
        except ValueError as exc:
            self._set_status(f"Could not open Rewards URL: {exc}")

    def action_open_query(self) -> None:
        item = self._highlighted_item()
        step = item.step if item is not None else self.current_step
        if step is None:
            self._set_status("No query selected to open yet.")
            return
        try:
            open_search_query(self.settings, step.query)
        except ValueError as exc:
            self._set_status(f"Could not open search URL: {exc}")
            return
        self.db.mark_step_opened(step.id)
        updated = self.db.get_step(step.id)
        if updated is not None and item is not None:
            item.update_step(updated)
        self._set_status(f"Opened Bing search for '{step.query}' in your browser.")

    def _apply_rating(self, target_rating: int) -> None:
        item = self._highlighted_item()
        if item is None:
            self._set_status("Highlight a suggestion first to rate it.")
            return
        new_rating = 0 if item.step.rating == target_rating else target_rating
        updated = self.db.set_step_rating(item.step.id, new_rating)
        item.update_step(updated)
        self._refresh_profile_hint(few_shot_count=self._last_few_shot_count)
        label = {1: "upvoted (+1)", -1: "downvoted (-1)", 0: "rating cleared"}[new_rating]
        self._set_status(f"'{updated.query}': {label}.")

    def action_upvote(self) -> None:
        self._apply_rating(1)

    def action_downvote(self) -> None:
        self._apply_rating(-1)

    async def action_step_back(self) -> None:
        if self.current_step is None or self.current_step.parent_step_id is None:
            self._set_status("Already at the start of the trail.")
            return
        parent = self.db.get_step(self.current_step.parent_step_id)
        if parent is None:
            return
        self.current_step = parent
        self._refresh_breadcrumb()
        siblings = self.db.get_children(parent.id)
        await self._render_suggestions(siblings, focus_list=True)
        self._set_status(f"Stepped back to '{parent.query}'.")

    def action_add_task(self) -> None:
        def _handle_result(result: tuple[str, str | None] | None) -> None:
            if result is None:
                return
            title, url = result
            self.db.add_daily_task(title, url=url)
            self.run_worker(self._refresh_checklist(), exclusive=False)
            self._set_status(f"Added daily task '{title}'.")

        self.push_screen(AddTaskModal(), _handle_result)

    def action_export_dataset(self) -> None:
        try:
            count = export_transitions_jsonl(self.db, self.export_path)
        except OSError as exc:
            self._set_status(f"Export failed: {exc}")
            return
        if count == 0:
            self._set_status(
                f"Wrote 0 transitions to {self.export_path} (follow or upvote steps first)."
            )
            return
        self._set_status(f"Exported {count} trail transition(s) to {self.export_path}.")
