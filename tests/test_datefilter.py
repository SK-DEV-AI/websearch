"""Time-window behavior: parsing, validation, filtering, honest reporting.

No live network: the server-side engine test stubs the HTTP layer and asserts
the date parameters reach the API request.
"""
import asyncio
import datetime as dt

import pytest

import arxiv
import datefilter as d
import research
import search_tavily

NOW = dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.timezone.utc)


# ── relative date parsing ─────────────────────────────────────────

def test_relative_days_and_weeks():
    assert d.resolve_window("1d", now=NOW)["since"] == "2026-12-10"
    assert d.resolve_window("7d", now=NOW)["since"] == "2026-12-04"
    assert d.resolve_window("4w", now=NOW)["since"] == "2026-11-13"


def test_relative_calendar_months_and_years():
    assert d.resolve_window("3m", now=NOW)["since"] == "2026-09-11"
    assert d.resolve_window("1y", now=NOW)["since"] == "2025-12-11"


def test_month_clamps_day_for_short_months():
    # 2026-03-31 minus one month is February, which has 28 days.
    march = dt.datetime(2026, 3, 31, tzinfo=dt.timezone.utc)
    assert d.resolve_window("1m", now=march)["since"] == "2026-02-28"


def test_absolute_iso_window_roundtrip():
    r = d.resolve_window("2026-12-01", "2026-12-05", now=NOW)
    assert r["error"] is None
    assert (r["since"], r["until"]) == ("2026-12-01", "2026-12-05")


# ── invalid input is a repairable error ───────────────────────────

@pytest.mark.parametrize("since,until,fragment", [
    ("bogus", "", "since"),
    ("2026-13-40", "", "since"),
    ("2026-12-05", "2026-12-01", "earlier than"),
    ("2027-01-01", "", "future"),
    ("", "7d", "until"),
    ("", "not-a-date", "until"),
])
def test_invalid_windows_are_errors_with_fix(since, until, fragment):
    r = d.resolve_window(since, until, now=NOW)
    assert r["error"] and fragment in r["error"]
    assert r["fix"], "every repairable error must carry a fix hint"


def test_future_until_is_clamped_not_errored():
    r = d.resolve_window("2026-12-01", "2027-01-31", now=NOW)
    assert r["error"] is None
    assert r["until"] == "2026-12-11"
    assert "clamped" in r["note"]


# ── coarse bucket mapping ─────────────────────────────────────────

def test_coarse_bucket_maps_only_exact_windows():
    assert d.coarse_bucket("2026-12-10", "", now=NOW) == "d"
    assert d.coarse_bucket("2026-12-04", "", now=NOW) == "w"
    assert d.coarse_bucket("2026-11-11", "", now=NOW) == "m"
    assert d.coarse_bucket("2025-12-11", "", now=NOW) == "y"
    # an arbitrary interval has no bucket; guessing one would drop valid hits
    assert d.coarse_bucket("2026-11-20", "2026-12-01", now=NOW) == ""
    assert d.coarse_bucket("2026-11-01", "", now=NOW) == ""


# ── per-result date extraction and filtering ──────────────────────

def test_result_date_formats():
    assert d.result_date({"published": "2026-12-04"}) == dt.date(2026, 12, 4)
    assert d.result_date({"published": "Thu, 04 Dec 2026 10:00:00 GMT"}) == dt.date(2026, 12, 4)
    assert d.result_date({"created_utc": 1765000000}) == dt.date(2025, 12, 6)
    # year-only is not trustworthy at day granularity
    assert d.result_date({"date": "2024"}) is None
    assert d.result_date({}) is None


def test_client_filter_drops_out_of_window_keeps_undated():
    kept, st = d.filter_by_window(
        [{"published": "2026-12-05"}, {"published": "2019-01-01"}, {"url": "x"}],
        "2026-12-01", "")
    assert [r.get("published") for r in kept] == ["2026-12-05", None]
    assert st["dropped"] == 1 and st["undated"] == 1 and st["dated"] == 2


# ── date_filter block names what could and could not filter ───────

def test_date_filter_block_lists_unsupported_engines():
    block = d.build_date_filter_block(
        since="2026-12-04", until="",
        engines_used=["tavily", "wikipedia", "google-news-rss"],
        server_applied={"tavily"},
        coarse="w",
        client_stats={"google-news-rss": {"dated": 3, "undated": 0, "dropped": 1}},
    )
    assert block["since"] == "2026-12-04" and block["until"] is None
    assert block["applied"] == ["tavily", "google-news-rss"]
    assert block["unsupported"] == ["wikipedia"]
    assert block["detail"] == {"tavily": "server", "google-news-rss": "client"}
    assert "wikipedia" in block["note"]


def test_date_filter_block_marks_coarse_engines():
    block = d.build_date_filter_block(
        since="2026-12-04", until="", engines_used=["duckduckgo"],
        coarse="w", client_stats={})
    assert block["applied"] == ["duckduckgo"]
    assert block["detail"]["duckduckgo"] == "server-coarse"


# ── an engine that filters server-side (stubbed HTTP) ─────────────

class _Resp:
    def __init__(self, status_code=200, text="", payload=None):
        self.status_code = status_code
        self.text = text
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_arxiv_pushes_window_into_server_query(monkeypatch):
    captured = {}

    class _Client:
        async def get(self, url, params=None, headers=None, timeout=None):
            captured.update(params)
            return _Resp(text=(
                '<feed xmlns="http://www.w3.org/2005/Atom" '
                'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
                '<opensearch:totalResults>0</opensearch:totalResults></feed>'))

    monkeypatch.setattr(arxiv, "get_http_client", lambda: _Client())
    asyncio.run(arxiv.search_arxiv("transformers", count=3,
                                   since="2026-12-04", until="2026-12-11"))
    q = captured["search_query"]
    assert "submittedDate:[202612040000 TO 202612112359]" in q


def test_tavily_receives_absolute_start_and_end(monkeypatch):
    captured = {}

    class _Client:
        async def post(self, url, json=None, headers=None, timeout=None):
            captured.update(json)
            return _Resp(payload={"results": []})

    monkeypatch.setattr(search_tavily, "get_http_client", lambda: _Client())
    monkeypatch.setattr(search_tavily, "_next_tavily_key", lambda: "test-key")
    asyncio.run(search_tavily.search_tavily("mcp", n=3,
                                            start_date="2026-12-04",
                                            end_date="2026-12-11"))
    assert captured["start_date"] == "2026-12-04"
    assert captured["end_date"] == "2026-12-11"


# ── search_multi rejects a bad window before spending a request ───

def test_search_multi_bad_window_returns_error_not_empty():
    out = asyncio.run(research.search_multi("mcp", since="2026-12-31",
                                            until="2026-01-01"))
    assert out["success"] is False
    assert "earlier than" in out["error"]
    assert out["fix"]
