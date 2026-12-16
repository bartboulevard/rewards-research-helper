"""Käsurea käivituspunkt (Textual TUI, Ollama/näidisrežiimi eelvaade ja diagnostika).

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pythoni standardteegi argparse ja asyncio dokumentatsioon (https://docs.python.org/3/library/argparse.html)
    - Textual raamistiku dokumentatsioon (https://textual.textualize.io/)
Muu oluline info:
    - Vaikimisi käivitab interaktiivse Textual terminaliliidese (toetab ka --mock lippu).
    - Toetab käsurealippe --version, --info, --check-ollama, --suggest, --mock ja --save.
    - Käsureakäsk --suggest on vaikimisi kirjutuskaitstud (andmebaasi salvestab ainult --save lipuga).
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import sys
from pathlib import Path

from rewards_helper import __version__
from rewards_helper.config import Settings
from rewards_helper.db import Database
from rewards_helper.export import export_transitions_jsonl
from rewards_helper.llm import LLMClient, LLMError, MockLLMClient, OllamaClient
from rewards_helper.memory import AdaptiveMemory
from rewards_helper.tui import RewardsResearchApp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewards-helper",
        description="Rewards Companion & Adaptive LLM Research Trail (TUI).",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show package version and exit.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show resolved cross-platform configuration and milestone status.",
    )
    parser.add_argument(
        "--check-ollama",
        action="store_true",
        help="Check local Ollama connectivity and whether the configured model is installed.",
    )
    parser.add_argument(
        "--suggest",
        metavar="QUERY",
        help="Generate follow-up search suggestions for a seed query from the CLI.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use the offline MockLLMClient instead of connecting to Ollama.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="When used with --suggest, save the session and suggestions to SQLite.",
    )
    parser.add_argument(
        "--export",
        metavar="PATH",
        help="Export chosen/upvoted research trail transitions to a UTF-8 JSONL file.",
    )
    parser.add_argument(
        "--only-upvoted",
        action="store_true",
        help="When used with --export, include only explicitly upvoted (+1) transitions.",
    )
    return parser


async def _run_check_ollama(settings: Settings) -> int:
    client = OllamaClient(settings)
    status = await client.health_check()
    if not status.reachable:
        print(f"Ollama reachable:  no ({settings.ollama_base_url})", file=sys.stderr)
        if status.error:
            print(f"Details:           {status.error}", file=sys.stderr)
        return 1

    print(f"Ollama reachable:  yes ({settings.ollama_base_url})")
    print(f"Configured model:  {status.configured_model}")
    print(f"Model installed:   {'yes' if status.configured_model_installed else 'no'}")
    if status.available_models:
        print(f"Installed models:  {', '.join(status.available_models)}")
    if not status.configured_model_installed and status.error:
        print(f"Note:              {status.error}", file=sys.stderr)
        return 1
    return 0


async def _run_suggest(
    settings: Settings,
    query: str,
    use_mock: bool,
    save: bool,
) -> int:
    clean_query = query.strip()
    if not clean_query:
        print("Error: --suggest requires a non-empty query.", file=sys.stderr)
        return 2

    client: LLMClient = MockLLMClient() if use_mock else OllamaClient(settings)
    db = Database(settings.db_path)
    try:
        memory = AdaptiveMemory(db)
        few_shot = memory.select_few_shot([clean_query], limit=settings.few_shot_limit)
        preference_summary = memory.build_preference_summary()

        try:
            batch = await client.suggest_followups(
                trail_queries=[clean_query],
                few_shot=few_shot,
                preference_summary=preference_summary,
            )
        except LLMError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if save:
            session, seed_step = db.create_session(clean_query, client.model_name)
            db.add_suggestions(session.id, seed_step.id, batch.suggestions)

        print(f"Seed query: {clean_query}")
        print(f"Model:      {client.model_name} (few-shot examples used: {len(few_shot)})")
        if preference_summary:
            print(f"Profile:    {preference_summary}")
        print("")
        for idx, item in enumerate(batch.suggestions, start=1):
            print(f"{idx}. [{item.angle}] {item.query}")
            print(f"   {item.reason}")
        if save:
            print(f"\nSaved session to {settings.db_path}")
        return 0
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"rewards-research-helper {__version__}")
        return 0

    settings = Settings()

    if args.check_ollama:
        return asyncio.run(_run_check_ollama(settings))

    if args.suggest is not None:
        return asyncio.run(
            _run_suggest(
                settings=settings,
                query=args.suggest,
                use_mock=args.mock,
                save=args.save,
            )
        )

    if args.export:
        db = Database(settings.db_path)
        try:
            out_path = Path(args.export)
            count = export_transitions_jsonl(
                db,
                out_path,
                only_upvoted=args.only_upvoted,
            )
            print(f"Exported {count} transition(s) to {out_path}")
            return 0
        finally:
            db.close()

    if args.info:
        print(f"rewards-research-helper v{__version__} (Milestone 4: Full Pipeline)")
        print(f"Platform:       {platform.system()} ({platform.python_version()})")
        print(f"Database path:  {settings.db_path}")
        print(f"Ollama URL:     {settings.ollama_base_url}")
        print(f"Ollama model:   {settings.ollama_model}")
        return 0

    app = RewardsResearchApp(settings=settings, use_mock=args.mock)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
