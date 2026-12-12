"""Platvormiülene rakenduse seadistus Pydantic Settingsi abil.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Pydantic Settings dokumentatsioon (https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
    - platformdirs dokumentatsioon (https://platformdirs.readthedocs.io/)
Muu oluline info:
    - Toetab .env faili ja REWARDS_HELPER_* keskkonnamuutujaid.
    - Leiab SQLite andmebaasi vaiketee operatsioonisüsteemi järgi
      (Linux, Windows, macOS).
"""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_data_path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_db_path() -> Path:
    """Return an OS-native path for the SQLite database."""
    return user_data_path("rewards-research-helper", appauthor=False) / "app.db"


class Settings(BaseSettings):
    """Runtime settings with optional .env and environment variable overrides."""

    model_config = SettingsConfigDict(
        env_prefix="REWARDS_HELPER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the local Ollama server.",
    )
    ollama_model: str = Field(
        default="qwen2.5:3b",
        description="Default Ollama model tag (fits comfortably in 4 GB VRAM).",
    )
    db_path: Path = Field(
        default_factory=default_db_path,
        description="Path to the SQLite database file.",
    )
    search_engine_url: str = Field(
        default="https://www.bing.com/search?q={query}",
        description="Search URL template opened manually when pressing 'o'.",
    )
    rewards_dashboard_url: str = Field(
        default="https://rewards.bing.com/",
        description="Rewards dashboard URL opened manually when pressing 'r'.",
    )
    few_shot_limit: int = Field(
        default=5,
        ge=0,
        le=20,
        description="Maximum number of past trail transitions injected as few-shot examples.",
    )
    ollama_timeout_seconds: float = Field(
        default=45.0,
        gt=1.0,
        description="HTTP timeout for Ollama generation requests.",
    )
    require_all_tasks_for_streak: bool = Field(
        default=False,
        description="If True, all active daily tasks must be checked to count a streak day; otherwise >=1 task counts.",
    )
