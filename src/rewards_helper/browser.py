"""Explicit, manual-only cross-platform browser launcher."""

from __future__ import annotations

import webbrowser
from urllib.parse import quote_plus, urlparse

from rewards_helper.config import Settings

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid URL (expected http/https): {url!r}")
    return cleaned


def build_search_url(template: str, query: str) -> str:
    """Build a properly encoded search URL from a template containing `{query}`."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")
    if "{query}" not in template:
        raise ValueError("Search URL template must contain a '{query}' placeholder.")
    encoded = quote_plus(clean_query)
    return _validate_http_url(template.format(query=encoded))


def open_url(url: str) -> bool:
    """Open a validated http/https URL in a new tab of the user's default browser."""
    safe_url = _validate_http_url(url)
    return bool(webbrowser.open_new_tab(safe_url))


def open_search_query(settings: Settings, query: str) -> bool:
    """Manually open a search query in the user's configured search engine."""
    url = build_search_url(settings.search_engine_url, query)
    return open_url(url)


def open_rewards_dashboard(settings: Settings) -> bool:
    """Manually open the Microsoft Rewards dashboard in the user's default browser."""
    return open_url(settings.rewards_dashboard_url)
