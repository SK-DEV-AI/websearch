"""Tests for the light-engine tier and the session cookie bridge.

Both modules are optional tiers: the tests assert the decisions they make, not
that a binary is installed (CI has none). Live coverage lives in
`python light_engine.py --selfcheck` and `python bench_render.py <url>`.
"""

import json
import time

import config
import light_engine
import session_bridge


# ── light engine: the shell detector decides every render ────────

def test_spa_mount_point_is_a_shell():
    html = ('<!doctype html><html><head><title>App</title></head><body>'
            '<div id="root"></div><script src="/a.js"></script>'
            '<script src="/b.js"></script></body></html>')
    assert light_engine.looks_like_js_shell(html)


def test_page_with_its_own_text_is_not_a_shell():
    html = ('<html><body><h1>Notes</h1><p>' + "real prose here. " * 60 +
            '</p><script src="/a.js"></script><script src="/b.js"></script>'
            '</body></html>')
    assert not light_engine.looks_like_js_shell(html)


def test_short_document_without_scripts_is_not_a_shell():
    assert not light_engine.looks_like_js_shell("<html><body>hi</body></html>")
    assert not light_engine.looks_like_js_shell("")


def test_style_and_script_bodies_are_not_visible_text():
    assert light_engine.visible_text_len(
        "<style>a{color:red}</style><p>hi</p>") == 2


def test_mode_off_disables_the_tier(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "off")
    assert light_engine.available() is False


def test_render_is_skipped_without_a_binary(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MOLI_MODE", "auto")
    monkeypatch.setattr(config, "MOLI_BIN", str(tmp_path / "missing-moli"))
    monkeypatch.setattr(light_engine, "CACHE_DIR", str(tmp_path))
    assert light_engine.binary() == ""

    import asyncio
    r = asyncio.run(light_engine.render_html("https://example.com"))
    assert r["success"] is False
    assert "not available" in r["error"]


def test_describe_reports_install_hint_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MOLI_BIN", str(tmp_path / "missing-moli"))
    monkeypatch.setattr(light_engine, "CACHE_DIR", str(tmp_path))
    info = light_engine.describe()
    assert info["installed"] is False
    assert "--install" in info["install_hint"]


def test_args_carry_timeout_headers_and_cookies():
    args = light_engine._base_args(
        "https://example.com", dump="html", timeout_s=12,
        cookies={"sid": "x"}, headers={"Accept": "*/*"}, layout=False)
    assert args[:2] == ["fetch", "https://example.com"]
    assert "12000" in args
    assert "Cookie: sid=x" in args
    assert "Accept: */*" in args


# ── session bridge: scope, precedence, no leakage ────────────────

def _rows():
    now = time.time()
    return [
        {"name": "a", "value": "1", "domain": ".example.com", "path": "/",
         "secure": False, "expires": now + 60},
        {"name": "s", "value": "3", "domain": ".example.com", "path": "/",
         "secure": True, "expires": now + 60},
        {"name": "dead", "value": "4", "domain": ".example.com", "path": "/",
         "secure": False, "expires": now - 1},
        {"name": "foreign", "value": "5", "domain": ".other.com", "path": "/",
         "secure": False, "expires": 0},
    ]


def test_only_matching_cookies_ride():
    d = session_bridge.dict_for("https://example.com/x", _rows())
    assert d.get("a") == "1"
    assert "foreign" not in d
    assert "dead" not in d, "expired cookie must not be replayed"


def test_secure_cookie_stays_on_https():
    rows = _rows()
    assert "s" not in session_bridge.dict_for("http://example.com/", rows)


def test_subdomain_match_is_on_a_label_boundary():
    rows = _rows()
    assert session_bridge.dict_for("https://api.example.com/", rows).get("a") == "1"
    assert session_bridge.dict_for("https://notexample.com/", rows) == {}


def test_longest_path_wins_for_duplicate_names():
    now = time.time()
    rows = [
        {"name": "k", "value": "root", "domain": "example.com", "path": "/",
         "secure": False, "expires": now + 60},
        {"name": "k", "value": "deep", "domain": "example.com", "path": "/a/b",
         "secure": False, "expires": now + 60},
    ]
    assert session_bridge.dict_for("https://example.com/a/b/c", rows)["k"] == "deep"


def test_status_never_exposes_values():
    session_bridge._mem.update({"at": time.time(), "cookies": _rows(),
                                "source": "test"})
    try:
        st = session_bridge.status(ttl=60)
        assert st["count"] == len(_rows())
        assert "value" not in json.dumps(st)
    finally:
        session_bridge._mem.update({"at": 0.0, "cookies": [], "source": ""})


# ── per-call render choice ─────────────────────────────────────

def test_always_renders_a_complete_page(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "auto")
    html = "<html><body>" + ("real prose. " * 400) + "</body></html>"
    assert light_engine.should_render(html, "always") is True


def test_off_never_renders_even_a_shell(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "always")
    shell = ('<html><body><div id="root"></div><script src="a.js"></script>'
             '<script src="b.js"></script></body></html>')
    assert light_engine.should_render(shell, "off") is False


def test_auto_follows_the_shell_detector(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "always")
    shell = ('<html><body><div id="root"></div><script src="a.js"></script>'
             '<script src="b.js"></script></body></html>')
    prose = "<html><body><p>" + ("words. " * 400) + "</p></body></html>"
    assert light_engine.should_render(shell, "auto") is True
    assert light_engine.should_render(prose, "auto") is False


def test_unknown_value_falls_back_to_the_configured_mode(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "off")
    shell = '<html><script src="a.js"></script><script src="b.js"></script></html>'
    assert light_engine.should_render(shell, "banana") is False
    monkeypatch.setattr(config, "MOLI_MODE", "always")
    assert light_engine.should_render(shell, "") is True


def test_no_override_uses_the_configured_mode(monkeypatch):
    monkeypatch.setattr(config, "MOLI_MODE", "auto")
    shell = ('<html><body><div id="app"></div><script src="a.js"></script>'
             '<script src="b.js"></script></body></html>')
    assert light_engine.should_render(shell) is True
