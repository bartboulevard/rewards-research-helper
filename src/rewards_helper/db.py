"""SQLite andmebaasikiht igapäevaste ülesannete, seeriate ja uurimisteede salvestamiseks.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pythoni standardteegi sqlite3 dokumentatsioon (https://docs.python.org/3/library/sqlite3.html)
    - SQLite ametlik dokumentatsioon (https://www.sqlite.org/docs.html)
Muu oluline info:
    - Loob vajalikud tabelid ja vaikeülesanded automaatselt esimesel käivitamisel.
    - Salvestab kasutaja valikud ja hinnangud adaptiivse mälu ning hilisema
      JSONL-ekspordi jaoks.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from rewards_helper.models import (
    AngleType,
    DailyTask,
    FollowUpSuggestion,
    ResearchSession,
    StepStatus,
    StreakStats,
    TrailStep,
    TrailTransition,
)

DEFAULT_TASKS: list[tuple[str, str | None]] = [
    ("Check Microsoft Rewards Dashboard", "https://rewards.bing.com/"),
    ("Complete Daily Set (manual)", "https://rewards.bing.com/"),
    ("Follow a Research Trail", None),
]

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS daily_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    url TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    sort_order INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS daily_completions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    date_iso TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    UNIQUE(task_id, date_iso),
    FOREIGN KEY (task_id) REFERENCES daily_tasks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS research_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    seed_query TEXT NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trail_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    parent_step_id INTEGER,
    depth INTEGER NOT NULL DEFAULT 0,
    query TEXT NOT NULL,
    angle TEXT,
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'suggested',
    rating INTEGER NOT NULL DEFAULT 0,
    opened_in_browser INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES research_sessions(id) ON DELETE CASCADE,
    FOREIGN KEY (parent_step_id) REFERENCES trail_steps(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_completions_date ON daily_completions(date_iso);
CREATE INDEX IF NOT EXISTS idx_steps_session ON trail_steps(session_id);
CREATE INDEX IF NOT EXISTS idx_steps_parent ON trail_steps(parent_step_id);
CREATE INDEX IF NOT EXISTS idx_steps_status ON trail_steps(status);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe-enough SQLite wrapper for the TUI and CLI tools."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(SCHEMA_SQL)
        count = self._conn.execute("SELECT COUNT(*) FROM daily_tasks").fetchone()[0]
        if count == 0:
            for idx, (title, url) in enumerate(DEFAULT_TASKS):
                self._conn.execute(
                    "INSERT INTO daily_tasks (title, url, is_active, sort_order) VALUES (?, ?, 1, ?)",
                    (title, url, idx),
                )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Daily checklist & streaks
    # ------------------------------------------------------------------

    def list_daily_tasks(self, for_date: date | None = None) -> list[DailyTask]:
        day = (for_date or date.today()).isoformat()
        rows = self._conn.execute(
            """
            SELECT t.id, t.title, t.url, t.is_active, t.sort_order,
                   CASE WHEN c.id IS NOT NULL THEN 1 ELSE 0 END AS completed_today
            FROM daily_tasks t
            LEFT JOIN daily_completions c
                ON c.task_id = t.id AND c.date_iso = ?
            WHERE t.is_active = 1
            ORDER BY t.sort_order ASC, t.id ASC
            """,
            (day,),
        ).fetchall()
        return [
            DailyTask(
                id=row["id"],
                title=row["title"],
                url=row["url"],
                is_active=bool(row["is_active"]),
                sort_order=row["sort_order"],
                completed_today=bool(row["completed_today"]),
            )
            for row in rows
        ]

    def add_daily_task(self, title: str, url: str | None = None) -> DailyTask:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty.")
        max_order = self._conn.execute(
            "SELECT COALESCE(MAX(sort_order), -1) FROM daily_tasks"
        ).fetchone()[0]
        cur = self._conn.execute(
            "INSERT INTO daily_tasks (title, url, is_active, sort_order) VALUES (?, ?, 1, ?)",
            (clean_title, url, max_order + 1),
        )
        self._conn.commit()
        return DailyTask(
            id=int(cur.lastrowid),
            title=clean_title,
            url=url,
            is_active=True,
            sort_order=max_order + 1,
            completed_today=False,
        )

    def toggle_task_completion(self, task_id: int, for_date: date | None = None) -> bool:
        """Toggle a task for the given date. Returns the new completed state."""
        day = (for_date or date.today()).isoformat()
        existing = self._conn.execute(
            "SELECT id FROM daily_completions WHERE task_id = ? AND date_iso = ?",
            (task_id, day),
        ).fetchone()
        if existing:
            self._conn.execute("DELETE FROM daily_completions WHERE id = ?", (existing["id"],))
            self._conn.commit()
            return False
        self._conn.execute(
            "INSERT INTO daily_completions (task_id, date_iso, completed_at) VALUES (?, ?, ?)",
            (task_id, day, _utc_now_iso()),
        )
        self._conn.commit()
        return True

    def get_streak_stats(
        self,
        today: date | None = None,
        require_all: bool = False,
    ) -> StreakStats:
        ref_day = today or date.today()
        tasks = self.list_daily_tasks(for_date=ref_day)
        total_today = len(tasks)
        completed_today = sum(1 for t in tasks if t.completed_today)

        rows = self._conn.execute(
            """
            SELECT c.date_iso, COUNT(DISTINCT c.task_id) AS done_count
            FROM daily_completions c
            JOIN daily_tasks t ON t.id = c.task_id
            WHERE t.is_active = 1
            GROUP BY c.date_iso
            ORDER BY c.date_iso ASC
            """
        ).fetchall()

        threshold = max(1, total_today) if require_all else 1
        qualifying_dates: list[date] = []
        for row in rows:
            if row["done_count"] >= threshold:
                qualifying_dates.append(date.fromisoformat(row["date_iso"]))

        best_streak = 0
        run = 0
        prev: date | None = None
        for d in qualifying_dates:
            if prev is not None and (d - prev) == timedelta(days=1):
                run += 1
            else:
                run = 1
            best_streak = max(best_streak, run)
            prev = d

        # Current streak counts consecutive qualifying days ending today or yesterday
        qualifying_set = set(qualifying_dates)
        current_streak = 0
        cursor = ref_day if ref_day in qualifying_set else ref_day - timedelta(days=1)
        while cursor in qualifying_set:
            current_streak += 1
            cursor -= timedelta(days=1)

        return StreakStats(
            current_streak=current_streak,
            best_streak=best_streak,
            completed_today=completed_today,
            total_today=total_today,
        )

    # ------------------------------------------------------------------
    # Research sessions & branching trail steps
    # ------------------------------------------------------------------

    def create_session(self, seed_query: str, model_name: str) -> tuple[ResearchSession, TrailStep]:
        clean_seed = seed_query.strip()
        if not clean_seed:
            raise ValueError("Seed query cannot be empty.")
        now = _utc_now_iso()
        cur = self._conn.execute(
            "INSERT INTO research_sessions (seed_query, model_name, created_at) VALUES (?, ?, ?)",
            (clean_seed, model_name, now),
        )
        session_id = int(cur.lastrowid)
        step_cur = self._conn.execute(
            """
            INSERT INTO trail_steps
                (session_id, parent_step_id, depth, query, angle, reason, status, rating, opened_in_browser, created_at)
            VALUES (?, NULL, 0, ?, NULL, 'Seed query', 'seed', 0, 0, ?)
            """,
            (session_id, clean_seed, now),
        )
        self._conn.commit()
        session = ResearchSession(
            id=session_id,
            seed_query=clean_seed,
            model_name=model_name,
            created_at=now,
        )
        seed_step = self.get_step(int(step_cur.lastrowid))
        assert seed_step is not None
        return session, seed_step

    def list_recent_sessions(self, limit: int = 10) -> list[ResearchSession]:
        rows = self._conn.execute(
            "SELECT id, seed_query, model_name, created_at FROM research_sessions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [ResearchSession(**dict(r)) for r in rows]

    def add_suggestions(
        self,
        session_id: int,
        parent_step_id: int,
        suggestions: list[FollowUpSuggestion],
    ) -> list[TrailStep]:
        parent = self.get_step(parent_step_id)
        if parent is None:
            raise ValueError(f"Parent step {parent_step_id} not found.")
        depth = parent.depth + 1
        now = _utc_now_iso()
        created: list[TrailStep] = []
        for s in suggestions:
            cur = self._conn.execute(
                """
                INSERT INTO trail_steps
                    (session_id, parent_step_id, depth, query, angle, reason, status, rating, opened_in_browser, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'suggested', 0, 0, ?)
                """,
                (session_id, parent_step_id, depth, s.query.strip(), s.angle, s.reason.strip(), now),
            )
            step = self.get_step(int(cur.lastrowid))
            assert step is not None
            created.append(step)
        self._conn.commit()
        return created

    def get_step(self, step_id: int) -> TrailStep | None:
        row = self._conn.execute(
            "SELECT * FROM trail_steps WHERE id = ?",
            (step_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_step(row)

    def get_children(self, parent_step_id: int) -> list[TrailStep]:
        rows = self._conn.execute(
            "SELECT * FROM trail_steps WHERE parent_step_id = ? ORDER BY id ASC",
            (parent_step_id,),
        ).fetchall()
        return [self._row_to_step(r) for r in rows]

    def get_trail_path(self, step_id: int) -> list[TrailStep]:
        """Walk parent pointers from step_id up to the seed, returning root->leaf order."""
        path: list[TrailStep] = []
        current = self.get_step(step_id)
        while current is not None:
            path.append(current)
            if current.parent_step_id is None:
                break
            current = self.get_step(current.parent_step_id)
        path.reverse()
        return path

    def mark_step_chosen(self, step_id: int) -> TrailStep:
        step = self.get_step(step_id)
        if step is None:
            raise ValueError(f"Step {step_id} not found.")
        self._conn.execute(
            "UPDATE trail_steps SET status = 'chosen' WHERE id = ?",
            (step_id,),
        )
        self._conn.commit()
        updated = self.get_step(step_id)
        assert updated is not None
        return updated

    def set_step_rating(self, step_id: int, rating: int) -> TrailStep:
        clamped = max(-1, min(1, rating))
        self._conn.execute(
            "UPDATE trail_steps SET rating = ? WHERE id = ?",
            (clamped, step_id),
        )
        self._conn.commit()
        updated = self.get_step(step_id)
        assert updated is not None
        return updated

    def mark_step_opened(self, step_id: int) -> None:
        self._conn.execute(
            "UPDATE trail_steps SET opened_in_browser = 1 WHERE id = ?",
            (step_id,),
        )
        self._conn.commit()

    def get_positive_transitions(self, include_unrated_chosen: bool = True) -> list[TrailTransition]:
        """Return (prior_queries -> chosen_next_query) transitions suitable for few-shot memory and SFT."""
        if include_unrated_chosen:
            where = "(status = 'chosen' AND rating >= 0) OR rating > 0"
        else:
            where = "rating > 0"

        rows = self._conn.execute(
            f"""
            SELECT * FROM trail_steps
            WHERE parent_step_id IS NOT NULL
              AND angle IS NOT NULL
              AND ({where})
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()

        transitions: list[TrailTransition] = []
        for row in rows:
            step = self._row_to_step(row)
            if step.parent_step_id is None or step.angle is None:
                continue
            parent_path = self.get_trail_path(step.parent_step_id)
            prior_queries = [node.query for node in parent_path]
            if not prior_queries:
                continue
            transitions.append(
                TrailTransition(
                    step_id=step.id,
                    session_id=step.session_id,
                    prior_queries=prior_queries,
                    chosen_query=step.query,
                    angle=step.angle,
                    reason=step.reason,
                    rating=step.rating,
                    created_at=datetime.fromisoformat(step.created_at),
                )
            )
        return transitions

    def get_angle_stats(self) -> dict[AngleType, int]:
        """Count chosen/upvoted selections per exploration angle."""
        rows = self._conn.execute(
            """
            SELECT angle, COUNT(*) AS cnt
            FROM trail_steps
            WHERE angle IS NOT NULL
              AND ((status = 'chosen' AND rating >= 0) OR rating > 0)
            GROUP BY angle
            """
        ).fetchall()
        return {row["angle"]: int(row["cnt"]) for row in rows}

    @staticmethod
    def _row_to_step(row: sqlite3.Row) -> TrailStep:
        status: StepStatus = row["status"]
        angle: AngleType | None = row["angle"]
        return TrailStep(
            id=row["id"],
            session_id=row["session_id"],
            parent_step_id=row["parent_step_id"],
            depth=row["depth"],
            query=row["query"],
            angle=angle,
            reason=row["reason"],
            status=status,
            rating=row["rating"],
            opened_in_browser=bool(row["opened_in_browser"]),
            created_at=row["created_at"],
        )
