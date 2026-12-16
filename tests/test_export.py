"""Ühiktestid JSONL andmestiku ekspordile, valideerimisele ja LoRA dry-run kontrollile.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - pytest dokumentatsioon (https://docs.pytest.org/)
Muu oluline info:
    - Kontrollib UTF-8 JSONL eksporti (sh eesti täpitähti), negatiivsete
      hinnangute filtreerimist, näidisandmestiku loomist ja
      training/ skriptide käsureatööd.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rewards_helper.__main__ import main as cli_main
from rewards_helper.db import Database
from rewards_helper.export import (
    export_transitions_jsonl,
    validate_jsonl_dataset,
    write_demo_dataset,
)
from rewards_helper.models import FollowUpSuggestion

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_export_transitions_jsonl_filters_and_preserves_utf8(tmp_path: Path) -> None:
    db = Database(tmp_path / "export.db")
    try:
        session, seed = db.create_session("Eesti põlevkivi ja taastuvenergia", "qwen2.5:3b")
        steps = db.add_suggestions(
            session.id,
            seed.id,
            [
                FollowUpSuggestion(
                    query="tuuleenergia osakaal Eestis",
                    angle="deep_dive",
                    reason="Käsitleb elektritootmise üleminekut taastuvatele allikatele.",
                ),
                FollowUpSuggestion(
                    query="päikeseenergia vs tuuleenergia talvel",
                    angle="comparison",
                    reason="Võrdleb tootlikkust põhjamaistes oludes.",
                ),
                FollowUpSuggestion(
                    query="halb mitteseotud soovitus",
                    angle="counterpoint",
                    reason="Tuleb negatiivse hinde tõttu välja jätta.",
                ),
            ],
        )
        # Step 0: chosen + upvoted (+1)
        db.mark_step_chosen(steps[0].id)
        db.set_step_rating(steps[0].id, 1)
        # Step 1: chosen, unrated (0)
        db.mark_step_chosen(steps[1].id)
        # Step 2: chosen, downvoted (-1) -> must be excluded
        db.mark_step_chosen(steps[2].id)
        db.set_step_rating(steps[2].id, -1)

        out_all = tmp_path / "all_positive.jsonl"
        assert export_transitions_jsonl(db, out_all, only_upvoted=False) == 2
        assert validate_jsonl_dataset(out_all) == 2

        raw_text = out_all.read_text(encoding="utf-8")
        assert "põlevkivi" in raw_text
        assert "päikeseenergia" in raw_text
        assert "halb mitteseotud soovitus" not in raw_text

        out_upvoted = tmp_path / "only_upvoted.jsonl"
        assert export_transitions_jsonl(db, out_upvoted, only_upvoted=True) == 1
        assert validate_jsonl_dataset(out_upvoted) == 1
    finally:
        db.close()


def test_write_demo_dataset_covers_all_angles(tmp_path: Path) -> None:
    demo_path = tmp_path / "demo.jsonl"
    count = write_demo_dataset(demo_path)
    assert count == 25
    assert validate_jsonl_dataset(demo_path) == 25

    angles: set[str] = set()
    for line in demo_path.read_text(encoding="utf-8").splitlines():
        payload = json.loads(line)
        assistant = json.loads(payload["messages"][2]["content"])
        angles.add(assistant["angle"])
    assert angles == {"deep_dive", "comparison", "practical", "counterpoint", "adjacent"}


def test_cli_export_flag(capsys, monkeypatch, tmp_path: Path) -> None:
    db_file = tmp_path / "cli_export.db"
    db = Database(db_file)
    try:
        s, seed = db.create_session("how do heat pumps work", "qwen2.5:3b")
        steps = db.add_suggestions(
            s.id,
            seed.id,
            [
                FollowUpSuggestion(
                    query="heat pump efficiency below freezing",
                    angle="deep_dive",
                    reason="Explains cold-weather COP performance.",
                )
            ],
        )
        db.mark_step_chosen(steps[0].id)
    finally:
        db.close()

    out_jsonl = tmp_path / "exported.jsonl"
    monkeypatch.setenv("REWARDS_HELPER_DB_PATH", str(db_file))
    assert cli_main(["--export", str(out_jsonl)]) == 0
    assert "Exported 1 transition(s)" in capsys.readouterr().out
    assert validate_jsonl_dataset(out_jsonl) == 1


def test_training_export_and_dry_run_scripts(tmp_path: Path) -> None:
    demo_out = tmp_path / "demo_trails.jsonl"
    res_export = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "export_dataset.py"),
            "--seed-demo",
            "--output",
            str(demo_out),
            "--validate",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_export.returncode == 0, res_export.stderr
    assert "Validated 25 JSONL record(s)" in res_export.stdout

    res_dry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "train_lora.py"),
            "--dataset",
            str(demo_out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dry.returncode == 0, res_dry.stderr
    assert "Dry run complete" in res_dry.stdout
    assert "25 example(s)" in res_dry.stdout
