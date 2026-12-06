"""Light engine tier: one-shot browser rendering without a persistent browser.

Why this exists
---------------
The fetch ladder was httpx+trafilatura, then (on failure) the user's real
Chromium over CDP at :9222. The middle case was missing: a page whose content
only appears after JavaScript runs, which is neither a plain document nor a
hostile one. Escalating those to Chromium costs a browser that keeps 87-95 MiB
per retained tab (measured, exec/research-2026-11-29/our-browser-lane), and it
needs a browser the user must keep running.

moli is a Rust headless browser that speaks CDP but is used here as a CLI:
one process in, rendered HTML out, process gone. Measured on this machine:
1.6-2.0 s and 44-131 MiB for a full render, including SPAs. Bot walls are NOT
its job (it has no WebGL and no UA-CH, so a determined checker sees through it);
those stay on real Chromium. See exec/research-2026-11-29/DECISION.md.

Design rules
------------
* Never required. No binary, mode off, or a crash -> the caller keeps its
  previous result and the response says why (`light_engine.skipped`).
* Never silent. Every result carries the engine identity, the wall time, and
  the byte count, so a caller can tell a rendered page from a raw one.
* Bounded. One semaphore across the whole process (MOLI_CONCURRENCY) because
  the failure mode we are avoiding is a machine that stalls under fan-out.
* Never a different thing wearing our coat: we ask for HTML and hand it to our
  own extractor, so metadata, quality scoring, caching and pagination stay
  identical to every other tier.

Install (optional, never automatic at request time):
    python light_engine.py --install
    python light_engine.py --selfcheck
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Any

import config

logger = logging.getLogger("light_engine")

# Pinned: a new upstream release must be adopted deliberately (the CDP surface
# and the CLI flags are the contract, not the version number).
PINNED_VERSION = "1.1.28"
RELEASE_TEMPLATE = (
    "https://github.com/lexmount/moli/releases/download/v{ver}/"
    "moli-x86_64-unknown-linux-gnu.tar.gz"
)
CACHE_DIR = os.path.expanduser(
    os.environ.get("WEBSEARCH_MOLI_CACHE", "~/.cache/websearch/bin"))
BIN_NAME = "moli"

_VERSION_TTL = 600.0
_version_cache: tuple[float, str] = (0.0, "")
_sem: asyncio.Semaphore | None = None


# ── binary discovery ─────────────────────────────────────────────

def _candidate_paths() -> list[str]:
    out: list[str] = []
    if config.MOLI_BIN:
        out.append(os.path.expanduser(config.MOLI_BIN))
    found = shutil.which(BIN_NAME)
    if found:
        out.append(found)
    out.append(os.path.join(CACHE_DIR, BIN_NAME))
    return out


def binary() -> str:
    """Absolute path to a runnable binary, or "" when none is installed."""
    for path in _candidate_paths():
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return ""


def mode() -> str:
    """off / auto / always.

    `auto` fires only on a JS shell (2+ `<script` and <400 chars of visible
    text) and is the default because it is the only mode that cannot hurt.
    `always` is an experiment flag, NOT a recommendation. Measured on 8 pages
    (exec/bench-2026-12-06/BENCH.md) before the bare-row repair in md_convert it
    lost 1,135 chars of HN structure, 991 chars on GitHub and 0.07 quality on
    Wikipedia. After the repair HN gains 6,382 chars and 121 links (11,621 vs
    5,239), GitHub still loses 991 and Wikipedia still trades quality for +84
    chars, so the default stays `auto`.
    """
    m = (config.MOLI_MODE or "auto").strip().lower()
    return m if m in ("auto", "off", "always") else "auto"


def available() -> bool:
    """True when this tier may run at all (mode permits it and a binary exists)."""
    if mode() == "off":
        return False
    return bool(binary())


def version() -> str:
    """`moli --version` output, cached. Empty string when it cannot be run."""
    global _version_cache
    stamp, cached = _version_cache
    if cached and (time.time() - stamp) < _VERSION_TTL:
        return cached
    path = binary()
    if not path:
        return ""
    try:
        p = subprocess.run([path, "--version"], capture_output=True, text=True,
                           timeout=10, check=False)
        out = (p.stdout or p.stderr or "").strip().splitlines()
        ver = out[0].strip() if out else ""
        # "moli 1.1.28" -> "1.1.28"
        ver = ver.split()[-1] if ver else ""
    except Exception as e:  # noqa: BLE001
        logger.debug("light_engine: version probe failed: %s", e)
        ver = ""
    _version_cache = (time.time(), ver)
    return ver


def identity() -> str:
    ver = version()
    return f"{BIN_NAME}/{ver}" if ver else BIN_NAME


def describe() -> dict[str, Any]:
    """Doctor-facing status. Never runs a page."""
    path = binary()
    return {
        "engine": BIN_NAME,
        "mode": mode(),
        "installed": bool(path),
        "path": path,
        "version": version() if path else "",
        "pinned_version": PINNED_VERSION,
        "concurrency": config.MOLI_CONCURRENCY,
        "timeout_s": config.MOLI_TIMEOUT,
        "install_hint": "" if path else
            f"{os.path.join(CACHE_DIR, BIN_NAME)} missing: run "
            f"'python light_engine.py --install' in the websearch directory "
            f"(or set WEBSEARCH_MOLI_BIN)",
        "role": "renders pages that need JavaScript; bot walls stay on Chromium",
    }


def _semaphore() -> asyncio.Semaphore:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(max(1, config.MOLI_CONCURRENCY))
    return _sem


# ── the shell detector ───────────────────────────────────────────

_SCRIPT_RE = re.compile(r"(?is)<(script|style|noscript|template)\b.*?</\1>")
_TAG_RE = re.compile(r"(?s)<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Below this much visible text a document is a shell, not a page. Chosen from
# the shape of SPA documents: they carry a mount node, a bundle, and a title.
SHELL_TEXT_CHARS = 400


def visible_text_len(html: str) -> int:
    """Approximate visible text length, without parsing the document.

    Cheap on purpose: this runs on every fetch, and a real HTML parser would
    cost more than the decision is worth. It over-counts attribute values inside
    inline SVG and under-counts text split across many elements, which is fine
    because the question is "is this a shell" at a 400-character threshold.
    """
    if not html:
        return 0
    text = _SCRIPT_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", text)
    return len(_WS_RE.sub(" ", text).strip())


def should_render(html: str, requested: str = "") -> bool:
    """Decide one page's render, honouring a per-call override.

    `requested` is the caller's own choice (auto | always | off) and wins over
    WEBSEARCH_MOLI, so a caller can force a render on one table/row-heavy page
    without changing the mode for every other request - or skip it for one page
    that renders badly. An unknown value falls back to the configured mode
    rather than silently meaning "off".
    """
    want = (requested or "").strip().lower()
    if want not in ("auto", "always", "off"):
        want = mode()
    if want == "off":
        return False
    if want == "always":
        return True
    return looks_like_js_shell(html)


def looks_like_js_shell(html: str) -> bool:
    """True when the delivered document is a mount point plus a bundle.

    Deliberately conservative: needs script tags AND very little text. A static
    page with a couple of analytics scripts keeps its own text and is not
    re-rendered, and an empty 204 response is not a shell either (nothing to
    render). No length guard on purpose: a small document with two scripts and
    no text is exactly the shape of a minimal mount point, and the first version
    of this function rejected one, which its own selfcheck caught.
    """
    if not html:
        return False
    if html.count("<script") < 2:
        return False
    return visible_text_len(html) < SHELL_TEXT_CHARS


# ── running one page ─────────────────────────────────────────────

def _cookie_header(pairs: dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in pairs.items() if k and v)


async def _run(args: list[str], timeout: float, cap: int) -> tuple[bytes, str, int, int]:
    """Run the binary. Returns (stdout, stderr text, returncode, ms).

    stdout is read with a hard byte cap: a rendered page is a document, not a
    stream, and an unbounded read is how a fetch takes the machine down.
    """
    path = binary()
    if not path:
        raise RuntimeError("moli binary not installed")
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        path, *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await asyncio.wait_for(proc.stdout.read(65536), timeout=timeout)
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                chunks.append(chunk[: max(0, cap - (total - len(chunk)))])
                raise RuntimeError(f"output exceeded {cap} bytes")
            chunks.append(chunk)
        err = await asyncio.wait_for(proc.stderr.read(), timeout=10)
    except asyncio.TimeoutError:
        raise RuntimeError(f"timed out after {timeout:.0f}s")
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass
    ms = int((time.monotonic() - started) * 1000)
    return b"".join(chunks), (err or b"").decode("utf-8", "replace"), proc.returncode or 0, ms


def _base_args(url: str, *, dump: str | None, timeout_s: float,
               cookies: dict[str, str] | None, headers: dict[str, str] | None,
               layout: bool) -> list[str]:
    args = ["fetch", url]
    if dump:
        args += ["--dump", dump]
    args += ["--timeout-ms", str(int(timeout_s * 1000)), "--log-level", "error"]
    if layout:
        args.append("--layout")
    for k, v in (headers or {}).items():
        args += ["-H", f"{k}: {v}"]
    ck = _cookie_header(cookies or {})
    if ck:
        args += ["-H", f"Cookie: {ck}"]
    return args


async def render_html(url: str, *, timeout: float | None = None,
                      cookies: dict[str, str] | None = None,
                      headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Render `url` and return its post-JavaScript HTML.

    Returns {"success", "html", "engine", "ms", "bytes", "error"}. Never raises:
    a failure is a reason to keep the caller's cheaper result, not an exception.
    """
    if not available():
        return {"success": False, "error": "light engine not available",
                "skipped": "not installed or mode=off"}
    timeout_s = float(timeout or config.MOLI_TIMEOUT)
    args = _base_args(url, dump="html", timeout_s=timeout_s, cookies=cookies,
                      headers=headers, layout=False)
    async with _semaphore():
        try:
            out, err, rc, ms = await _run(args, timeout_s + 10, config.MOLI_MAX_BYTES)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"{type(e).__name__}: {e}",
                    "engine": identity()}
    if rc != 0 and not out:
        return {"success": False, "engine": identity(), "ms": ms,
                "error": (err or f"exit {rc}").strip().splitlines()[-1][:200]}
    if not out:
        return {"success": False, "engine": identity(), "ms": ms,
                "error": "empty render"}
    return {"success": True, "html": out.decode("utf-8", "replace"),
            "engine": identity(), "ms": ms, "bytes": len(out)}


async def screenshot(url: str, *, full_page: bool = False,
                     timeout: float | None = None,
                     cookies: dict[str, str] | None = None) -> dict[str, Any]:
    """PNG bytes for `url`. Requires layout, so it costs more than a text render."""
    if not available():
        return {"success": False, "error": "light engine not available"}
    timeout_s = float(timeout or config.MOLI_TIMEOUT)
    args = _base_args(url, dump="screenshot_full" if full_page else "screenshot",
                      timeout_s=timeout_s, cookies=cookies, headers=None, layout=True)
    async with _semaphore():
        try:
            out, err, rc, ms = await _run(args, timeout_s + 20, config.MOLI_MAX_BYTES)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"{type(e).__name__}: {e}"}
    if not out.startswith(b"\x89PNG"):
        return {"success": False, "engine": identity(), "ms": ms,
                "error": (err or "no PNG on stdout").strip().splitlines()[-1][:200]}
    return {"success": True, "png": out, "engine": identity(), "ms": ms,
            "bytes": len(out)}


async def pdf(url: str, *, timeout: float | None = None) -> dict[str, Any]:
    """PDF bytes for `url` (paginated, CSS backgrounds kept)."""
    if not available():
        return {"success": False, "error": "light engine not available"}
    timeout_s = float(timeout or config.MOLI_TIMEOUT)
    args = _base_args(url, dump="pdf", timeout_s=timeout_s, cookies=None,
                      headers=None, layout=True)
    async with _semaphore():
        try:
            out, err, rc, ms = await _run(args, timeout_s + 20, config.MOLI_MAX_BYTES)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"{type(e).__name__}: {e}"}
    if not out.startswith(b"%PDF"):
        return {"success": False, "engine": identity(), "ms": ms,
                "error": (err or "no PDF on stdout").strip().splitlines()[-1][:200]}
    return {"success": True, "pdf": out, "engine": identity(), "ms": ms,
            "bytes": len(out)}


# ── install (explicit, never at request time) ────────────────────

def install(release: str = PINNED_VERSION, dest_dir: str | None = None,
            force: bool = False) -> dict[str, Any]:
    """Download the pinned linux x86_64 release into CACHE_DIR.

    Not called from any tool: fetching a 46 MB binary as a side effect of a
    user's fetch is not something a search server should do unasked.

    The parameter is `release`, not `version`: a parameter named `version`
    would shadow this module's `version()` function and the first version of
    this code died on `'str' object is not callable` after a successful 46 MB
    download.
    """
    import hashlib

    import httpx

    dest_dir = dest_dir or CACHE_DIR
    os.makedirs(dest_dir, exist_ok=True)
    target = os.path.join(dest_dir, BIN_NAME)
    if os.path.isfile(target) and not force:
        return {"installed": True, "path": target, "version": version(),
                "note": "already present (use --force to replace)"}

    url = RELEASE_TEMPLATE.format(ver=release)
    logger.info("light_engine: downloading %s", url)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        tgz = os.path.join(tmp, "moli.tar.gz")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tgz, "wb") as f:
                for chunk in r.iter_bytes(1 << 16):
                    digest.update(chunk)
                    f.write(chunk)
        with tarfile.open(tgz, "r:gz") as tf:
            member = next((m for m in tf.getmembers()
                           if m.isfile() and m.name.endswith("/" + BIN_NAME)), None)
            if member is None:
                raise RuntimeError(f"no {BIN_NAME} binary in {url}")
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError(f"unreadable {BIN_NAME} member")
            with open(target, "wb") as f:
                shutil.copyfileobj(src, f)
    os.chmod(target, 0o755)
    global _version_cache
    _version_cache = (0.0, "")
    return {"installed": bool(binary()), "path": target, "version": version(),
            "release": release, "sha256": digest.hexdigest(), "source": url}


# ── selfcheck ───────────────────────────────────────────────────

def _selfcheck() -> None:
    # the detector is the whole decision surface, so it gets the tightest test
    shell = ('<!doctype html><html><head><title>App</title></head><body>'
             '<div id="root"></div><script src="/a.js"></script>'
             '<script src="/b.js"></script></body></html>')
    assert looks_like_js_shell(shell), "SPA mount point must be detected as a shell"

    static_page = ('<html><body><h1>Release notes</h1><p>' +
                   "This page has real prose in the document itself. " * 20 +
                   '</p><script src="/analytics.js"></script>'
                   '<script src="/tag.js"></script></body></html>')
    assert not looks_like_js_shell(static_page), \
        "a page with its own text must not be re-rendered"

    assert not looks_like_js_shell(""), "empty body is not a shell"
    assert not looks_like_js_shell("<html><body>short</body></html>"), \
        "a tiny static page without scripts is not a shell"

    # scripts inside comments/templates must not count as rendering evidence
    tricky = ('<html><body><template><script></script><script></script></template>'
              + "<p>" + "text " * 200 + "</p></body></html>")
    assert not looks_like_js_shell(tricky), \
        "template scripts are not a mount point"

    assert visible_text_len("<style>a{}</style><p>hi</p>") == 2, \
        f"style content must not count as text: {visible_text_len('<style>a{}</style><p>hi</p>')}"

    # config plumbing
    assert mode() in ("auto", "off", "always"), f"bad mode {mode()}"
    assert describe()["engine"] == BIN_NAME
    assert isinstance(describe()["installed"], bool)

    # header building never leaks a bare "Cookie: " with no cookies
    assert _cookie_header({}) == ""
    assert _cookie_header({"a": "1", "b": ""}) == "a=1"

    # args carry the timeout in ms and never a shell-quoted string
    args = _base_args("https://example.com", dump="html", timeout_s=12,
                      cookies={"sid": "x"}, headers={"Accept-Language": "en"},
                      layout=False)
    assert args[:2] == ["fetch", "https://example.com"], args
    assert "--dump" in args and "html" in args
    assert "12000" in args
    assert "Cookie: sid=x" in args
    assert "Accept-Language: en" in args

    eng = describe()
    print(json.dumps(eng, indent=2))
    print(f"light_engine selfcheck: OK "
          f"(mode={mode()}, installed={eng['installed']}, "
          f"version={eng['version'] or 'n/a'})")


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    if "--selfcheck" in sys.argv:
        _selfcheck()
    elif "--install" in sys.argv:
        force = "--force" in sys.argv
        print(json.dumps(install(force=force), indent=2))
    elif "--status" in sys.argv:
        print(json.dumps(describe(), indent=2))
    else:
        print(__doc__)
