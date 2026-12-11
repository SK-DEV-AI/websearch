import asyncio

import webtools


def test_crawl_marks_discovery_cap_as_truncated(monkeypatch):
    async def fake_fetch(url, **kwargs):
        return {"success": True, "content": "page", "status": 200}

    async def fake_links(url, **kwargs):
        if kwargs["max_links"] == 200:
            return {
                "success": True,
                "links": [{"url": f"https://example.com/{i}"} for i in range(3)],
                "truncated": True,
            }
        return {"success": True, "links": []}

    async def allow(_url):
        return True

    monkeypatch.setattr(webtools, "fetch_url", fake_fetch)
    monkeypatch.setattr(webtools, "extract_links", fake_links)
    monkeypatch.setattr(webtools.robots, "allowed", allow)

    result = asyncio.run(webtools.crawl("https://example.com", max_depth=1))
    assert result["success"] is True
    assert result["discovery_truncated"] is True
    assert result["truncated"] is True
    assert result["pages_crawled"] == 4


def test_crawl_reports_internal_discovery_bound(monkeypatch):
    async def fake_fetch(url, **kwargs):
        return {"success": True, "content": "page", "status": 200}

    async def fake_links(url, **kwargs):
        if url.endswith("/"):
            return {"success": True, "links": [
                {"url": f"https://example.com/{i}"} for i in range(15)
            ]}
        return {"success": True, "links": []}

    monkeypatch.setattr(webtools, "fetch_url", fake_fetch)
    monkeypatch.setattr(webtools, "extract_links", fake_links)
    result = asyncio.run(webtools.crawl(
        "https://example.com/", max_depth=1, max_urls=2,
        respect_robots=False,
    ))
    assert result["discovery_truncated"] is True
    assert result["truncated"] is True
    assert result["pages_crawled"] <= 2
