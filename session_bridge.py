"""Session cookies: borrow the user's logged-in browser for a cheap fetch.

The problem this solves
-----------------------
Every authenticated site an agent wants to read (docs, dashboards, forums,
marketplaces) needs the cookies that only the user's own browser has. The old
answer was "escalate to the Chromium over CDP", which keeps the user's browser
in the loop and costs 87-95 MiB per tab. The cheap tiers (httpx, and the moli
render tier) can do the work if they are handed the cookies.

Measured end to end before this module existed: 1,362 cookies exported from a
live Helium over CDP, 1,198 of them live again in a fresh moli process, across
491 domains. See exec/research-2026-11-29/DECISION.md.

Design rules
------------
* Read-only on the browser: this module only calls Network.getAllCookies and
  closes its own target. It never writes a cookie back into the user's browser.
* Cookies are credentials. They go to a 0600 file under ~/.cache, are never
  logged, and `status()` reports counts and domains, never values.
* Scope is enforced at use: `header_for(url)` matches domain and path the way a
  browser would, so a cookie for a.example never rides along to b.example.
* Fresh enough, not eternal: a cached export expires (default 10 min) because a
  stale session cookie produces a login page that looks like a successful fetch.

CLI: --export, --status, --clear, --selfcheck
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any
from urllib.parse import urlparse

import config

logger = logging.getLogger("session_bridge")

CACHE_PATH = os.path.expanduser(
    os.environ.get("WEBSEARCH_SESSION_CACHE",
                   "~/.cache/websearch/session-cookies.json"))
TTL = float(os.environ.get("WEBSEARCH_SESSION_TTL", "600") or 600)

_mem: dict[str, Any] = {"at": 0.0, "cookies": [], "source": ""}


# ── storage ──────────────────────────────────────────────────────

def _write_disk(payload: dict[str, Any]) -> None:
    """Persist at 0600. A directory is created with 0700 first."""
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), mode=0o700, exist_ok=True)
        tmp = CACHE_PATH + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, CACHE_PATH)
    except Exception as e:  # noqa: BLE001 - a cache write must never break a fetch
        logger.debug("session_bridge: cache write failed: %s", e)


def _read_disk() -> dict[str, Any]:
    try:
        if not os.path.isfile(CACHE_PATH):
            return {}
        with open(CACHE_PATH) as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        logger.debug("session_bridge: cache read failed: %s", e)
        return {}


def _fresh(payload: dict[str, Any], ttl: float) -> bool:
    at = float(payload.get("at") or 0)
    return bool(payload.get("cookies")) and (time.time() - at) < ttl


# ── export ───────────────────────────────────────────────────────

async def export(cdp_url: str | None = None, ttl: float | None = None) -> dict[str, Any]:
    """Read every cookie out of the running browser and cache them.

    Returns {ok, cookies, at, source, error}. Never raises: no browser is a
    normal state, not an exception, and the caller falls back to an anonymous
    fetch with a reason attached.
    """
    from cdp_client import CDPSession

    base = (cdp_url or config.HELIUM_CDP or "").rstrip("/")
    session = CDPSession()
    target_id = ""
    sid = ""
    try:
        if not await session.connect(base):
            return {"ok": False, "error": f"no CDP browser at {base}"}
        created = await session.send("Target.createTarget", {
            "url": "about:blank", "newWindow": False, "background": True})
        target_id = created.get("targetId") or ""
        attached = await session.send("Target.attachToTarget",
                                      {"targetId": target_id, "flatten": True})
        sid = attached.get("sessionId") or ""
        cookies = await session.send("Network.getAllCookies", {}, session_id=sid)
        rows = cookies.get("cookies") or []
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        # Close only the tab this module created: never the user's tabs.
        try:
            if target_id:
                await session.send("Target.closeTarget", {"targetId": target_id})
        except Exception:  # noqa: BLE001
            pass
        try:
            await session.close()
        except Exception:  # noqa: BLE001
            pass

    keep = []
    for c in rows:
        name = c.get("name") or ""
        domain = c.get("domain") or ""
        if not name or not domain:
            continue
        keep.append({
            "name": name,
            "value": c.get("value") or "",
            "domain": domain,
            "path": c.get("path") or "/",
            "secure": bool(c.get("secure")),
            "httpOnly": bool(c.get("httpOnly")),
            "expires": float(c.get("expires") or 0),
        })
    payload = {"at": time.time(), "cookies": keep, "source": base}
    _mem.update(payload)
    if keep:
        _write_disk(payload)
    logger.info("session_bridge: exported %d cookies from %s", len(keep), base)
    return {"ok": bool(keep), "cookies": keep, "at": payload["at"], "source": base,
            "error": "" if keep else "browser returned no cookies"}


def load(ttl: float | None = None) -> dict[str, Any]:
    """In-memory cache, then disk, if still fresh."""
    ttl = TTL if ttl is None else ttl
    if _fresh(_mem, ttl):
        return _mem
    disk = _read_disk()
    if _fresh(disk, ttl):
        _mem.update(disk)
        return _mem
    return {"at": 0.0, "cookies": [], "source": ""}


async def ensure(cdp_url: str | None = None, ttl: float | None = None) -> dict[str, Any]:
    """Fresh export if the cache is old, otherwise the cache."""
    cached = load(ttl)
    if cached.get("cookies"):
        return {"ok": True, **cached}
    return await export(cdp_url, ttl)


# ── use ──────────────────────────────────────────────────────────

def _domain_ok(cookie_domain: str, host: str) -> bool:
    """Browser rule: a leading dot (or no dot) covers that host and subdomains;
    a host-only cookie matches exactly."""
    cd = (cookie_domain or "").lstrip(".").lower()
    h = (host or "").lower()
    if not cd or not h:
        return False
    return h == cd or h.endswith("." + cd)


def _path_ok(cookie_path: str, path: str) -> bool:
    cp = cookie_path or "/"
    p = path or "/"
    if cp == "/":
        return True
    if p == cp:
        return True
    return p.startswith(cp if cp.endswith("/") else cp + "/")


def dict_for(url: str, cookies: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """Cookies that would ride along with a request to `url`."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or "/"
    secure = parsed.scheme == "https"
    rows = cookies if cookies is not None else load().get("cookies") or []
    now = time.time()
    picked: list[tuple[int, str, str]] = []
    for c in rows:
        if c.get("secure") and not secure:
            continue
        exp = float(c.get("expires") or 0)
        if exp and exp < now:
            continue
        if not _domain_ok(c.get("domain", ""), host):
            continue
        if not _path_ok(c.get("path", "/"), path):
            continue
        # Shortest path first, so a deeper cookie with the same name overwrites
        # it: the browser sends one value per name and the most specific path
        # wins. Sorting longest-first and filling a dict would keep the SHORTEST
        # value, which its own selfcheck caught.
        picked.append((len(c.get("path") or "/"), c.get("name", ""),
                       c.get("value", "")))
    picked.sort(key=lambda t: t[0])
    out: dict[str, str] = {}
    for _, name, value in picked:
        out[name] = value
    return out


def status(ttl: float | None = None) -> dict[str, Any]:
    """Counts and domains only. Never a cookie value."""
    cached = load(ttl)
    rows = cached.get("cookies") or []
    by_domain: dict[str, int] = {}
    for c in rows:
        d = c.get("domain", "")
        by_domain[d] = by_domain.get(d, 0) + 1
    top = sorted(by_domain.items(), key=lambda kv: -kv[1])[:10]
    age = int(time.time() - float(cached.get("at") or 0)) if rows else None
    return {
        "cached": bool(rows),
        "count": len(rows),
        "domains": len(by_domain),
        "top_domains": [{"domain": d, "cookies": n} for d, n in top],
        "age_s": age,
        "ttl_s": int(TTL if ttl is None else ttl),
        "source": cached.get("source", ""),
        "cache_path": CACHE_PATH,
    }


def clear() -> dict[str, Any]:
    _mem.update({"at": 0.0, "cookies": [], "source": ""})
    removed = False
    try:
        if os.path.isfile(CACHE_PATH):
            os.remove(CACHE_PATH)
            removed = True
    except Exception as e:  # noqa: BLE001
        return {"cleared": False, "error": str(e)}
    return {"cleared": True, "removed_file": removed}


# ── selfcheck ───────────────────────────────────────────────────

def _selfcheck() -> None:
    now = time.time()
    rows = [
        {"name": "a", "value": "1", "domain": ".example.com", "path": "/",
         "secure": False, "expires": now + 60},
        {"name": "deep", "value": "2", "domain": "example.com", "path": "/docs",
         "secure": False, "expires": now + 60},
        {"name": "s", "value": "3", "domain": ".example.com", "path": "/",
         "secure": True, "expires": now + 60},
        {"name": "old", "value": "4", "domain": ".example.com", "path": "/",
         "secure": False, "expires": now - 5},
        {"name": "other", "value": "5", "domain": ".other.com", "path": "/",
         "secure": False, "expires": 0},
    ]
    d = dict_for("https://example.com/docs/page", rows)
    assert d.get("a") == "1", d
    assert d.get("deep") == "2", d
    assert d.get("s") == "3", "secure cookie must ride on https"
    assert "old" not in d, "expired cookie must not ride"
    assert "other" not in d, "foreign domain must not ride"

    # https-only cookie must not ride on http
    http_d = dict_for("http://example.com/", rows)
    assert "s" not in http_d, "secure cookie must not ride on http"
    assert http_d.get("a") == "1"

    # subdomain matching follows the browser rule
    assert dict_for("https://api.example.com/x", rows).get("a") == "1"
    assert dict_for("https://notexample.com/x", rows) == {}, \
        "suffix match must be on a label boundary"

    # path matching is prefix-on-boundary, not raw startswith
    assert "deep" in dict_for("https://example.com/docs", rows)
    assert "deep" in dict_for("https://example.com/docs/a", rows)
    assert "deep" not in dict_for("https://example.com/docsX", rows)

    # longest path wins for duplicate names
    dupes = [
        {"name": "k", "value": "root", "domain": "example.com", "path": "/",
         "secure": False, "expires": 0},
        {"name": "k", "value": "deep", "domain": "example.com", "path": "/x/y",
         "secure": False, "expires": 0},
    ]
    assert dict_for("https://example.com/x/y/z", dupes)["k"] == "deep", \
        "longest path must override"

    # status never exposes values
    _mem.update({"at": now, "cookies": rows, "source": "test"})
    st = status(ttl=60)
    assert st["count"] == len(rows) and st["domains"] == 3, st
    assert "value" not in json.dumps(st), "status must never leak cookie values"
    _mem.update({"at": 0.0, "cookies": [], "source": ""})

    print(json.dumps({"cache_path": CACHE_PATH, "ttl_s": int(TTL)}, indent=2))
    print("session_bridge selfcheck: OK")


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    if "--selfcheck" in sys.argv:
        _selfcheck()
    elif "--export" in sys.argv:
        # Summary only: this command is run by humans and its output lands in
        # terminals and chat logs. Cookie VALUES never leave the 0600 file.
        res = asyncio.run(export())
        st = status()
        print(json.dumps({"ok": res.get("ok"), "error": res.get("error", ""),
                          "exported": len(res.get("cookies") or []),
                          "domains": st["domains"], "age_s": st["age_s"],
                          "cache_path": CACHE_PATH}, indent=2))
    elif "--status" in sys.argv:
        print(json.dumps(status(), indent=2))
    elif "--clear" in sys.argv:
        print(json.dumps(clear(), indent=2))
    else:
        print(__doc__)
