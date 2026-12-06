"""Pick the in-tool model by measurement, not by name.

Sends the same small completion to every candidate and reports what actually
came back: HTTP status, wall time, whether `content` is non-empty, and the token
counts. A model that answers 200 with empty content is not usable as a writer,
and a name that 403s ("tier has ended") is how a default silently dies.

Usage: python3 probe_models.py [--large]
Reads the gateway key from ~/.jcode/config.toml (cmdcode2api block), like
distill.py does. Never prints the key.
"""
import json
import re
import sys
import time

import httpx

BASE = "http://127.0.0.1:11435/v1"
CANDIDATES = [
    "reflection/beam-contributor:free",
    "recursive/flint-v1.1:free",
    "stealth/tinsel-alpha:free",
    "deepseek/deepseek-v4.1-flash",
]
# The opencode proxy serves its own free set (no daily quota). Names overlap but
# they are different routes, so each is probed where it lives.
PROXY_BASE = "http://127.0.0.1:8787/v1"
PROXY_CANDIDATES = [
    "deepseek-v4.1-flash-free",
    "hy4-flash-free",
    "seaglass-alpha-free",
    "tinsel-alpha-free",
    "subq-savant-1.4-free",
    "nemotron-3.5-super-vl-free",
]


def key() -> str:
    text = open("/home/sk/.jcode/config.toml").read()
    block = re.search(r"\[providers\.cmdcode2api\](.*?)(?:\n\[|$)", text, re.S)
    return re.search(r'api_key\s*=\s*"([^"]+)"', block.group(1)).group(1)


def free_routes(base: str = BASE, key_value: str = "") -> list[str]:
    """The free routes on a gateway, without downloading the 9k-token list.

    `/v1/models` returns every route with full metadata (82 models, ~39 KB on
    the cmdcode2api gateway). `?free=1&ids=1` answers the only question this
    script asks in ~184 bytes, which is why it is used first. Both gateways
    still require the Authorization header on the filtered call (401 without
    it), so the key is passed through.
    """
    hdr = {"Authorization": f"Bearer {key_value}"} if key_value else {}
    try:
        r = httpx.get(f"{base}/models?free=1&ids=1", timeout=10, headers=hdr)
        if r.status_code == 200:
            rows = r.json().get("data") or []
            ids = [m.get("id") for m in rows if m.get("id")]
            # The opencode proxy ignores the filter and answers with every
            # route, so the ids are filtered here too. On a gateway that does
            # implement it this is a no-op (everything returned is free).
            free = [i for i in ids if "free" in i.lower()]
            if free or rows == []:
                return free
    except Exception:  # noqa: BLE001
        pass
    # Older gateway without the filter: fall back to the full list and filter.
    try:
        r = httpx.get(f"{base}/models", timeout=20, headers=hdr)
        rows = r.json().get("data") or []
        return [m.get("id") for m in rows
                if m.get("id") and "free" in m["id"].lower()]
    except Exception:  # noqa: BLE001
        return []


def main() -> None:
    if "--free" in sys.argv:
        print(f"{BASE}: {free_routes(BASE, key())}")
        print(f"{PROXY_BASE}: {free_routes(PROXY_BASE, 'local-dev-key')}")
        return
    large = "--large" in sys.argv
    proxy = "--proxy" in sys.argv
    base = PROXY_BASE if proxy else BASE
    models = PROXY_CANDIDATES if proxy else CANDIDATES
    # ~4k words of filler: forces the writer to actually read the input, which
    # is the failure mode a one-word prompt hides.
    filler = " ".join(f"Sentence {i} about retrieval and ranking." for i in range(400)) if large else ""
    prompt = ("Summarise in one sentence: " + filler) if large else "Reply with the single word ok."
    k = "local-dev-key" if proxy else key()
    print(f"== {base}")
    for m in models:
        body = {
            "model": m,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 60 if not large else 300,
            "reasoning_effort": "low",
            "tool_choice": "none",
        }
        t = time.time()
        try:
            r = httpx.post(base + "/chat/completions", json=body, timeout=120,
                           headers={"Authorization": f"Bearer {k}"})
            ms = int((time.time() - t) * 1000)
            if r.status_code != 200:
                try:
                    msg = r.json().get("error", {}).get("message", "")
                except Exception:
                    msg = r.text
                print(f"{m:34s} HTTP {r.status_code} {ms:6d}ms  {str(msg)[:70]}")
                continue
            d = r.json()
            msg = (d.get("choices") or [{}])[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "")
            u = d.get("usage") or {}
            print(f"{m:34s} HTTP 200 {ms:6d}ms  content={len(content):5d}ch "
                  f"reasoning={len(reasoning):6d}ch finish={d['choices'][0].get('finish_reason')} "
                  f"pt={u.get('prompt_tokens')} ct={u.get('completion_tokens')}")
            if content:
                print(f"{'':34s}   -> {content[:110]!r}")
        except Exception as e:  # noqa: BLE001
            print(f"{m:34s} EXC {type(e).__name__}: {str(e)[:60]}")


main()
