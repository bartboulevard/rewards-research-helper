"""Käsureaskript uurimisteede eksportimiseks või näidisandmestiku loomiseks (JSONL).

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pythoni standardteegi argparse ja pathlib dokumentatsioon (https://docs.python.org/3/library/argparse.html)
    - Hugging Face datasets JSONL laadimisjuhend (https://huggingface.co/docs/datasets/)
Muu oluline info:
    - Toetab lippu --seed-demo 25 kureeritud näidisülemineku loomiseks, et
      LoRA järeltreenimise torujuhet saaks katsetada kohe.
    - Salvestab väljundi UTF-8 kodeeringus, et tagada ühilduvus Windowsis,
      Linuxis ja macOS-is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly from the repo root without requiring editable install
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rewards_helper.config import Settings  # noqa: E402
from rewards_helper.db import Database  # noqa: E402
from rewards_helper.export import (  # noqa: E402
    export_transitions_jsonl,
    validate_jsonl_dataset,
    write_demo_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_dataset.py",
        description="Export SQLite research trails (or a starter demo set) to UTF-8 SFT JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination JSONL file path (defaults to data/trails_sft.jsonl or data/demo_trails_sft.jsonl).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional explicit SQLite DB path (defaults to OS-native Settings.db_path).",
    )
    parser.add_argument(
        "--only-upvoted",
        action="store_true",
        help="Export only explicitly upvoted (+1) transitions from SQLite.",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Write a curated 25-example demo dataset instead of reading SQLite.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate every exported JSONL line after writing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.seed_demo:
        out = args.output or Path("data/demo_trails_sft.jsonl")
        count = write_demo_dataset(out)
        print(f"Wrote {count} curated demo transition(s) to {out}")
    else:
        settings = Settings()
        db_path = args.db_path or settings.db_path
        out = args.output or Path("data/trails_sft.jsonl")
        db = Database(db_path)
        try:
            count = export_transitions_jsonl(db, out, only_upvoted=args.only_upvoted)
        finally:
            db.close()
        print(f"Exported {count} transition(s) from {db_path} to {out}")

    if args.validate:
        validated = validate_jsonl_dataset(out)
        print(f"Validated {validated} JSONL record(s) successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
