"""Coordinator evidence run: does the render tier improve the extracted text?

Runs the same URL through the real fetch pipeline with the light engine off and
on, and reports content length, quality score, structure counts and wall time.
This is the measurement behind the claim "moli buys text that httpx did not
get", as opposed to "moli is faster" (it is not) or "moli is lighter" (it is,
compared with a persistent browser).

Usage: python3 bench_render.py URL [URL ...]
"""
import asyncio
import os
import re
import sys
import time

import fetch


async def one(url: str, mode: str) -> dict:
    os.environ["WEBSEARCH_MOLI"] = mode
    # config reads env at import time, so the module-level values are patched
    import config
    import light_engine
    config.MOLI_MODE = mode
    light_engine._sem = None
    t = time.monotonic()
    r = await fetch.fetch_url(url, max_chars=50000, cache_ttl=0, cache_bust=True)
    ms = int((time.monotonic() - t) * 1000)
    c = r.get("content") or ""
    return {
        "mode": mode,
        "ok": bool(r.get("success")),
        "method": r.get("method"),
        "rendered_by": r.get("rendered_by"),
        "chars": len(c),
        "quality": r.get("quality"),
        "headings": len(re.findall(r"(?m)^#", c)),
        "code_blocks": c.count("`" * 3),
        "links": len(re.findall(r"\]\(", c)),
        "ms": ms,
        "head": c[:120].replace("\n", " "),
    }


async def main(urls):
    for url in urls:
        print(f"== {url}")
        rows = []
        # off = cheap tier only, auto = render only when the document is a shell,
        # always = render every page (upper bound of what the tier can buy).
        for mode in ("off", "auto", "always"):
            rows.append(await one(url, mode))
        for row in rows:
            print("  " + " | ".join(f"{k}={v}" for k, v in row.items() if k != "mode"))
        base = rows[0]
        for row in rows[1:]:
            print(f"  {row['mode']} vs off: {row['chars'] - base['chars']:+d} chars, "
                  f"{row['ms'] - base['ms']:+d} ms, "
                  f"render={'yes' if row['rendered_by'] else 'no'}")


asyncio.run(main(sys.argv[1:]))
