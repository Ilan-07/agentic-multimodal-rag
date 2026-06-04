"""Tavily web search with free-tier guardrails.

Guardrails:
- per-session call cap (avoid burning credits during eval loops),
- on-disk response cache keyed by a hash of the query (repeat queries are free),
- top-N trimming.

`web_search(query)` is the deterministic entry point the graph's research node calls.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import config

# Per-process call counter (resets each run -> the "per session" cap).
_CALLS_MADE = 0


class WebSearchError(Exception):
    """Raised when web search is unavailable or the call cap is reached."""


def _cache_path(query: str) -> Path:
    cache_dir = Path(config.WEB_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(query.strip().lower().encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{digest}.json"


def _read_cache(query: str) -> list[dict] | None:
    path = _cache_path(query)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))["results"]
        except (json.JSONDecodeError, KeyError, OSError):
            return None
    return None


def _write_cache(query: str, results: list[dict]) -> None:
    try:
        _cache_path(query).write_text(
            json.dumps({"query": query, "ts": time.time(), "results": results}),
            encoding="utf-8",
        )
    except OSError:
        pass


def reset_call_counter() -> None:
    global _CALLS_MADE
    _CALLS_MADE = 0


def web_search(query: str, max_results: int | None = None,
               use_cache: bool = True) -> list[dict]:
    """Return [{title, url, snippet, score}] for `query`.

    Raises WebSearchError if web search is disabled, the key is missing, or the
    session call cap is hit (cache hits never count against the cap).
    """
    global _CALLS_MADE
    max_results = max_results or config.TAVILY_MAX_RESULTS

    if use_cache:
        cached = _read_cache(query)
        if cached is not None:
            return cached[:max_results]

    if not config.ENABLE_WEB_SEARCH:
        raise WebSearchError("Web search is disabled (ENABLE_WEB_SEARCH=0).")
    if not config.TAVILY_API_KEY or not config.TAVILY_API_KEY.startswith("tvly-"):
        raise WebSearchError("No valid Tavily API key configured.")
    if _CALLS_MADE >= config.TAVILY_MAX_CALLS_PER_SESSION:
        raise WebSearchError(
            f"Tavily session call cap reached ({config.TAVILY_MAX_CALLS_PER_SESSION})."
        )

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        resp = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",          # 'basic' costs fewer credits than 'advanced'
            include_answer=False,
        )
    except Exception as exc:
        raise WebSearchError(f"Tavily search failed: {exc}") from exc

    _CALLS_MADE += 1
    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "score": float(r.get("score", 0.0)),
        }
        for r in resp.get("results", [])
    ]
    # Prefer higher-authority/higher-score results first.
    results.sort(key=lambda r: r["score"], reverse=True)
    _write_cache(query, results)
    return results[:max_results]
