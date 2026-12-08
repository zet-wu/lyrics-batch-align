from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

TIMED_LYRIC_EXTENSIONS = (".lrc", ".elrc", ".eslrc", ".ttml", ".krc", ".qrc", ".yrc", ".srt", ".ass", ".vtt")
TIMED_LYRIC_HOST_HINTS = ("lrclib.net", "syair.info", "megalobiz.com", "rentanadviser.com")
TIMESTAMP_LINE_RE = re.compile(r"^\s*\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]", re.MULTILINE)


class DeepSeekSearchError(RuntimeError):
    """Raised when DeepSeek Search or Fetch API fails."""


@dataclass
class DeepSeekSearchClient:
    """Thin client for DeepSeek standalone Search (/v1/tools/search) and Fetch (/v1/tools/fetch)."""

    api_key: str
    base_url: str = "https://api.deepseek.com"
    timeout_s: float = 30.0
    max_results: int = 5
    max_chars: int = 6000
    block_timed_lyrics: bool = True
    http_client: httpx.Client | None = None

    def _client(self) -> tuple[httpx.Client, bool]:
        if self.http_client is not None:
            return self.http_client, False
        return httpx.Client(timeout=self.timeout_s, trust_env=True), True

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise DeepSeekSearchError("DEEPSEEK_API_KEY is not configured")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def is_blocked_timed_url(self, url: str) -> bool:
        if not self.block_timed_lyrics:
            return False
        parsed = urlparse(url.lower())
        if any(parsed.path.endswith(ext) for ext in TIMED_LYRIC_EXTENSIONS):
            return True
        host = parsed.netloc
        return any(hint in host for hint in TIMED_LYRIC_HOST_HINTS)

    def _strip_timed_lines(self, text: str) -> tuple[str, int]:
        if not self.block_timed_lyrics:
            return text, 0
        lines = text.splitlines()
        kept: list[str] = []
        removed = 0
        for line in lines:
            if TIMESTAMP_LINE_RE.match(line):
                removed += 1
            else:
                kept.append(line)
        return "\n".join(kept), removed

    def search(self, query: str, *, count: int | None = None) -> dict[str, Any]:
        limit = max(1, min(count or self.max_results, 10))
        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url.rstrip('/')}/v1/tools/search",
                headers=self._headers(),
                json={"query": query, "count": limit},
            )
        finally:
            if owns:
                client.close()
        if resp.status_code >= 400:
            raise DeepSeekSearchError(f"DeepSeek search HTTP {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        raw_items = payload.get("results") or payload.get("data") or payload.get("items") or []
        filtered: list[dict[str, Any]] = []
        blocked_count = 0
        for item in raw_items:
            url = str(item.get("url") or item.get("link") or "")
            if url and self.is_blocked_timed_url(url):
                blocked_count += 1
                continue
            snippet = str(item.get("snippet") or item.get("content") or item.get("description") or "")
            snippet, _ = self._strip_timed_lines(snippet)
            filtered.append(
                {
                    "title": str(item.get("title") or "")[:200],
                    "url": url,
                    "snippet": snippet[:350],
                }
            )
            if len(filtered) >= limit:
                break
        return {
            "query": query,
            "results": filtered,
            "blocked_timed_sources": blocked_count,
        }

    def fetch(self, url: str, *, max_chars: int | None = None) -> dict[str, Any]:
        if self.is_blocked_timed_url(url):
            return {
                "url": url,
                "blocked": True,
                "reason": "Blocked timed lyric source under untimed lyric benchmark rules.",
                "content": "",
            }
        char_cap = max(500, min(max_chars or self.max_chars, 16000))
        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url.rstrip('/')}/v1/tools/fetch",
                headers=self._headers(),
                json={"url": url},
            )
        finally:
            if owns:
                client.close()
        if resp.status_code >= 400:
            raise DeepSeekSearchError(f"DeepSeek fetch HTTP {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        content = str(
            payload.get("content")
            or payload.get("markdown")
            or payload.get("text")
            or payload.get("data", {}).get("content", "")
        )
        content, removed_ts = self._strip_timed_lines(content)
        truncated = len(content) > char_cap
        return {
            "url": url,
            "title": str(payload.get("title") or "")[:200],
            "truncated": truncated,
            "removed_timestamp_lines": removed_ts,
            "content": content[:char_cap],
        }

    @staticmethod
    def tool_definitions() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": (
                        "Search the web via DeepSeek Search API to verify untimed lyrics, Japanese kanji readings, "
                        "furigana, jukujikun/ateji, and singer pronunciation. Timed lyric sites are filtered out."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query string."},
                            "count": {
                                "type": "integer",
                                "description": "Number of results to return (1-10, default 5).",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_fetch",
                    "description": (
                        "Fetch clean page text from a URL via DeepSeek Fetch API (truncated to protect context budget). "
                        "Timed lyric files and timestamp lines are automatically stripped."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Target webpage URL."},
                            "max_chars": {
                                "type": "integer",
                                "description": "Maximum characters to return (500-16000, default 6000).",
                            },
                        },
                        "required": ["url"],
                    },
                },
            },
        ]
