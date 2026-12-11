"""CLI entry point (Milestone 1 scaffolding stub)."""

from __future__ import annotations

import argparse
import platform
import sys

from rewards_helper import __version__
from rewards_helper.config import Settings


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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"rewards-research-helper {__version__}")
        return 0

    settings = Settings()
    print(f"rewards-research-helper v{__version__} (Milestone 1: Scaffolding)")
    print(f"Platform:       {platform.system()} ({platform.python_version()})")
    print(f"Database path:  {settings.db_path}")
    print(f"Ollama URL:     {settings.ollama_base_url}")
    print(f"Ollama model:   {settings.ollama_model}")
    if not args.info:
        print("\nTUI & Ollama integration are scheduled for Milestones 2-3. See docs/ARCHITECTURE.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
