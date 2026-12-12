"""Ühiktestid käsitsi brauserilingi avamise abifunktsioonidele.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - pytest dokumentatsioon (https://docs.pytest.org/)
Muu oluline info:
    - Kontrollib otsingu-URL-ide kodeerimist, protokollide valideerimist ja
      webbrowser.open_new_tab väljakutseid (monkeypatch abil, päris brauserit avamata).
"""

from __future__ import annotations

import webbrowser

import pytest

from rewards_helper.browser import (
    build_search_url,
    open_rewards_dashboard,
    open_search_query,
    open_url,
)
from rewards_helper.config import Settings


def test_build_search_url_encodes_query() -> None:
    url = build_search_url(
        "https://www.bing.com/search?q={query}",
        "solid-state batteries & energy density",
    )
    assert url == "https://www.bing.com/search?q=solid-state+batteries+%26+energy+density"


def test_build_search_url_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        build_search_url("https://www.bing.com/search?q={query}", "   ")
    with pytest.raises(ValueError):
        build_search_url("https://www.bing.com/search", "test")
    with pytest.raises(ValueError):
        build_search_url("javascript:alert({query})", "test")


def test_open_url_rejects_non_http_schemes() -> None:
    with pytest.raises(ValueError):
        open_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        open_url("javascript:alert(1)")


def test_open_helpers_delegate_to_webbrowser(monkeypatch) -> None:
    opened: list[str] = []

    def fake_open_new_tab(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(webbrowser, "open_new_tab", fake_open_new_tab)
    settings = Settings(_env_file=None)

    assert open_rewards_dashboard(settings) is True
    assert open_search_query(settings, "quantum error correction") is True
    assert opened == [
        "https://rewards.bing.com/",
        "https://www.bing.com/search?q=quantum+error+correction",
    ]
