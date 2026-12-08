from __future__ import annotations

import httpx

from lazulite_agent.deepseek_search import DeepSeekSearchClient


def test_search_filters_timed_lyric_sites_and_timestamps():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/tools/search"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "LRC", "url": "https://lrclib.net/api/123", "snippet": "[00:12.34]hello"},
                    {"title": "File", "url": "https://example.com/song.ttml", "snippet": "ttml"},
                    {
                        "title": "Uta-Net",
                        "url": "https://www.uta-net.com/song/12345/",
                        "snippet": "[00:01.00]should strip\n真紅の刃（しんくのやいば）",
                    },
                ]
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = DeepSeekSearchClient(api_key="test-key", http_client=http)
    out = client.search("真紅の刃 歌詞 ふりがな", count=5)
    assert out["blocked_timed_sources"] == 2
    assert len(out["results"]) == 1
    assert out["results"][0]["title"] == "Uta-Net"
    assert "[00:01.00]" not in out["results"][0]["snippet"]
    assert "真紅の刃" in out["results"][0]["snippet"]


def test_fetch_blocks_timed_url_and_truncates():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/tools/fetch"
        return httpx.Response(
            200,
            json={"title": "Lyrics", "content": "[00:10.00]ts\n" + ("あ" * 1000)},
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = DeepSeekSearchClient(api_key="test-key", http_client=http)

    blocked = client.fetch("https://example.com/track.lrc")
    assert blocked["blocked"] is True

    fetched = client.fetch("https://utaten.com/lyric/demo/", max_chars=500)
    assert fetched["truncated"] is True
    assert fetched["removed_timestamp_lines"] == 1
    assert len(fetched["content"]) == 500
