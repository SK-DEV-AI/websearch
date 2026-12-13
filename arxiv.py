from __future__ import annotations

import asyncio
import time
import xml.etree.ElementTree as ET
from typing import Any

from config import get_http_client

# arXiv's API terms ask for no more than one request every three seconds, and
# they enforce it: hammering the export API earns `HTTP 429 Rate exceeded.`
# A 2026-12-13 session reported "arXiv returns 0 results for every query and the
# API is blocked" — it was this 429, and this module was turning it into
# "0 results" (see the non-200 branch below). Throttle globally, and when the
# limit is still hit, say so.
_MIN_INTERVAL = 3.0
_RETRY_MAX = 10.0
_LAST_CALL = 0.0
# arXiv asks for an identifying UA; ours names the tool and the contact page.
_UA = "mcp-codesearch/1.0 (+https://github.com/SK-DEV-AI/codesearch)"
_FAIL_HINT = (" - arXiv rate limits per IP; retry in ~30s, or use papers() / "
              "search() whose OpenAlex, S2 and CORE lanes cover arXiv content")


async def _throttle() -> None:
    global _LAST_CALL
    wait = _MIN_INTERVAL - (time.monotonic() - _LAST_CALL)
    if wait > 0:
        await asyncio.sleep(wait)
    _LAST_CALL = time.monotonic()


def _retry_after(headers: Any) -> float:
    try:
        secs = float(headers.get("retry-after", ""))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(secs, _RETRY_MAX))


async def search_arxiv(query: str, count: int = 3, search_field: str = "all",
                       sort_by: str = "relevance", sort_order: str = "descending",
                       start: int = 0, id_list: str = "",
                       category: str = "", raw_query: str = "",
                       since: str = "", until: str = "", retries: int = 1) -> dict:
    # arXiv enforces a submission-date window server-side:
    #   submittedDate:[202612010000 TO 202612112359]
    # `since`/`until` are the same ISO vocabulary as the search tool.
    _date_q = ""
    if since or until:
        lo = (since.replace("-", "") + "0000") if since else "199101010000"
        hi = (until.replace("-", "") + "2359") if until else "299912312359"
        _date_q = f"submittedDate:[{lo} TO {hi}]"
    try:
        if raw_query:
            sq = raw_query + (f" AND {_date_q}" if _date_q else "")
            params = {"search_query": sq, "start": start,
                "max_results": min(count, 50), "sortBy": sort_by, "sortOrder": sort_order}
        elif id_list:
            # Date filtering is meaningless for an explicit ID list.
            params = {"id_list": id_list, "start": start,
                "max_results": min(count, 50), "sortBy": sort_by, "sortOrder": sort_order}
        else:
            search_q = f"{search_field}:{query}" if search_field != "all" else f"all:{query}"
            if category:
                search_q += f" AND cat:{category}"
            if _date_q:
                search_q += f" AND {_date_q}"
            params = {"search_query": search_q, "start": start,
                "max_results": min(count, 50), "sortBy": sort_by, "sortOrder": sort_order}
        c = get_http_client()
        # arXiv's 429 is a per-IP cooldown that clears: measured 2026-12-13,
        # 429 at t+0 and 200 at t+8s on the same URL. So back off geometrically
        # instead of giving up on the first refusal. `retries` is 1 for the
        # merged search (do not hold every other lane hostage) and higher for a
        # direct arxiv() call, where the caller asked for papers specifically.
        backoff = [5.0, 15.0, 30.0]
        r = None
        for attempt in range(retries + 1):
            await _throttle()
            r = await c.get("https://export.arxiv.org/api/query", params=params,
                            headers={"User-Agent": _UA}, timeout=15 + 5 * attempt)
            if r.status_code != 429:
                break
            if attempt >= retries:
                break
            await asyncio.sleep(_retry_after(r.headers)
                                or backoff[min(attempt, len(backoff) - 1)])
        if r.status_code != 200:
            # Never report an HTTP failure as "no results": that reads as
            # "arXiv has nothing on this" and sends the caller off to guess.
            body = (r.text or "").strip().replace("\n", " ")[:120]
            return {"results": [], "total_available": 0,
                    "error": f"arxiv: HTTP {r.status_code} {body or r.reason}"
                             + _FAIL_HINT}
        ns = {"atom": "http://www.w3.org/2005/Atom",
              "arxiv": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(r.text)
        total = root.findtext("opensearch:totalResults", "0",
                              {"opensearch": "http://a9.com/-/spec/opensearch/1.1/"})
        results = []
        for entry in root.findall("atom:entry", ns)[:count]:
            title = entry.findtext("atom:title", "", ns).replace("\n", " ").strip()
            summary_raw = entry.findtext("atom:summary", "", ns).replace("\n", " ").strip()
            summary_len = len(summary_raw)
            summary_text = summary_raw[:500]
            url = ""
            for link in entry.findall("atom:link", ns):
                if link.get("title") == "pdf":
                    url = link.get("href", "")
                    break
                if link.get("rel") == "alternate":
                    url = link.get("href", "")
            authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
            published = entry.findtext("atom:published", "", ns)[:10]
            updated = entry.findtext("atom:updated", "", ns)[:10]
            categories = [c.get("term", "") for c in entry.findall("atom:category", ns)]
            comment = entry.findtext("arxiv:comment", "", ns)
            journal_ref = entry.findtext("arxiv:journal_ref", "", ns)
            doi = entry.findtext("arxiv:doi", "", ns)
            pc = entry.find("arxiv:primary_category", ns)
            primary_cat = pc.get("term", "") if pc is not None else ""
            id_text = entry.findtext("atom:id", "", ns)
            arxiv_id = id_text.split("/abs/")[-1] if "/abs/" in id_text else ""
            entry_dict = {
                "title": title, "url": url, "snippet": summary_text,
                "authors": authors, "published": published, "updated": updated,
                "source": "arxiv", "arxiv_id": arxiv_id,
                "categories": categories, "primary_category": primary_cat,
            }
            if comment:
                entry_dict["comment"] = comment
            if journal_ref:
                entry_dict["journal_ref"] = journal_ref
            if doi:
                entry_dict["doi"] = doi
            if summary_len > 500:
                entry_dict["snippet_truncated"] = True
                entry_dict["original_chars"] = summary_len
            results.append(entry_dict)
        return {"results": results, "total_available": int(total)}
    except Exception as e:
        # The bare `except: return 0 results` that used to live here is why a
        # 429 looked like an empty index. Keep the results parse strict, but
        # report the failure.
        return {"results": [], "total_available": 0,
                "error": (f"arxiv: {type(e).__name__}: {e}"[:200] + _FAIL_HINT)}
