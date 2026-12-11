"""Time-window parsing, validation and filtering for the search surface.

One concept, shared by every engine: a ``since``/``until`` window. ``since``
accepts an ISO date (``2026-12-01``) or a relative shorthand (``1d``, ``7d``,
``4w``, ``3m``, ``1y``) resolved against the current UTC date; ``until``
accepts an ISO date only. Everything a caller sees is echoed back as absolute
ISO dates so the answer never depends on when it was read.

Engines differ in what they can actually do with a window, so this module also
holds the capability map and the honest ``date_filter`` block builder. An
engine that cannot filter is NAMED, never silently accepted: "you asked for
last week and got 2019" is the failure this prevents.
"""
from __future__ import annotations

import calendar
import datetime as _dt
import email.utils
import re

_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REL_RE = re.compile(r"^(\d+)\s*([dwmy])$", re.IGNORECASE)

# Engines that can enforce a window server-side, exactly.
SERVER_EXACT = frozenset({"tavily", "arxiv", "tinyfish"})
# Engines whose existing coarse time knob (timelimit / when= / freshness /
# time_filter) can narrow to a day/week/month/year bucket. Only used when the
# requested window maps exactly onto a bucket; otherwise no help.
SERVER_COARSE = frozenset({"duckduckgo", "google-news-rss", "brave", "reddit"})
# Engines whose result objects carry a trustworthy per-result date, so a
# client-side filter can enforce the exact window on them.
CLIENT_FILTERABLE = frozenset({
    "google-news-rss", "bingrss", "bingnews", "news",
    "duckduckgo", "reddit",
})

# Timelimit vocabularies per engine family (what the existing code already uses).
_COARSE_TO_TIMELIMIT = {"d": "d", "w": "w", "m": "m", "y": "y"}
_COARSE_TO_REDDIT = {"d": "day", "w": "week", "m": "month", "y": "year"}

# Result keys that may carry a date, most trustworthy first.
_DATE_KEYS = ("published", "published_at", "date", "pubdate", "updated",
              "created_utc", "created", "release_date")


class DateWindowError(ValueError):
    """Invalid since/until input. Carries a repairable ``fix`` list."""

    def __init__(self, message: str, fix: list[str] | None = None):
        super().__init__(message)
        self.fix = fix or []


def _today(now: _dt.datetime | None = None) -> _dt.date:
    if now is None:
        now = _dt.datetime.now(_dt.timezone.utc)
    if isinstance(now, _dt.datetime):
        return now.astimezone(_dt.timezone.utc).date()
    return now


def _subtract_months(d: _dt.date, months: int) -> _dt.date:
    """Calendar month arithmetic, clamping the day to the target month."""
    total = (d.year * 12 + (d.month - 1)) - months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return _dt.date(year, month, day)


def _shift(day: _dt.date, amount: int, unit: str) -> _dt.date:
    unit = unit.lower()
    if unit == "d":
        return day - _dt.timedelta(days=amount)
    if unit == "w":
        return day - _dt.timedelta(days=amount * 7)
    if unit == "m":
        return _subtract_months(day, amount)
    if unit == "y":
        return _subtract_months(day, amount * 12)
    raise DateWindowError(f"unknown relative unit {unit!r}")


def parse_since(value: str, *, now: _dt.datetime | None = None) -> _dt.date | None:
    """Parse ``since``: ISO date or ``Nd``/``Nw``/``Nm``/``Ny`` relative."""
    raw = (value or "").strip()
    if not raw:
        return None
    if _ISO_RE.match(raw):
        try:
            return _dt.date.fromisoformat(raw)
        except ValueError:
            raise DateWindowError(
                f"since={value!r} is not a valid date",
                ["use YYYY-MM-DD, e.g. 2026-12-01",
                 "or a relative shorthand: 1d, 7d, 4w, 3m, 1y"])
    m = _REL_RE.match(raw)
    if m:
        amount = int(m.group(1))
        if amount <= 0:
            raise DateWindowError(
                f"since={value!r} must be a positive interval",
                ["use 7d, not 0d"])
        return _shift(_today(now), amount, m.group(2))
    raise DateWindowError(
        f"since={value!r} is neither an ISO date nor a relative shorthand",
        ["use YYYY-MM-DD (2026-12-01) or 1d/7d/4w/3m/1y"])


def parse_until(value: str) -> _dt.date | None:
    """Parse ``until``: ISO date only (relative 'until' would be ambiguous)."""
    raw = (value or "").strip()
    if not raw:
        return None
    if not _ISO_RE.match(raw):
        raise DateWindowError(
            f"until={value!r} must be an absolute YYYY-MM-DD date",
            ["relative shorthands are accepted for since only; "
             "give until as YYYY-MM-DD"])
    try:
        return _dt.date.fromisoformat(raw)
    except ValueError:
        raise DateWindowError(
            f"until={value!r} is not a valid calendar date",
            ["use YYYY-MM-DD, e.g. 2026-12-11"])


def resolve_window(since: str = "", until: str = "",
                   now: _dt.datetime | None = None) -> dict:
    """Validate and resolve a raw window.

    Returns ``{"since": ISO|None, "until": ISO|None, "error": str|None,
    "fix": [str], "note": str}``. ``note`` records any clamping. An error is
    always repairable (invalid date, reversed range, future window).
    """
    out = {"since": None, "until": None, "error": None, "fix": [], "note": ""}
    if not (since or "").strip() and not (until or "").strip():
        return out
    try:
        since_d = parse_since(since, now=now) if (since or "").strip() else None
        until_d = parse_until(until) if (until or "").strip() else None
    except DateWindowError as e:
        out["error"] = str(e)
        out["fix"] = e.fix
        return out
    today = _today(now)
    if since_d and until_d and until_d < since_d:
        out["error"] = f"until ({until_d.isoformat()}) is earlier than since ({since_d.isoformat()})"
        out["fix"] = ["swap since and until, or widen the window"]
        return out
    if since_d and since_d > today:
        out["error"] = (f"since ({since_d.isoformat()}) is in the future; "
                        f"today is {today.isoformat()}")
        out["fix"] = ["use a past date, or a relative window such as 7d"]
        return out
    if until_d and until_d > today:
        out["note"] = (f"until clamped from {until_d.isoformat()} to "
                       f"{today.isoformat()} (future dates cannot match)")
        until_d = today
    out["since"] = since_d.isoformat() if since_d else None
    out["until"] = until_d.isoformat() if until_d else None
    return out


def window_from_iso(since: str, until: str) -> tuple[_dt.date | None, _dt.date | None]:
    s = _dt.date.fromisoformat(since) if since else None
    u = _dt.date.fromisoformat(until) if until else None
    return s, u


def coarse_bucket(since: str, until: str,
                  now: _dt.datetime | None = None) -> str:
    """Map a window onto a coarse bucket (d/w/m/y) when it maps EXACTLY.

    Only relative-style windows (``since`` with no ``until``) can map: an
    arbitrary interval has no equivalent bucket, and guessing one would
    silently drop valid results.
    """
    if not since or until:
        return ""
    try:
        since_d = _dt.date.fromisoformat(since)
    except ValueError:
        return ""
    today = _today(now)
    days = (today - since_d).days
    if days == 1:
        return "d"
    if days in (6, 7):
        return "w"
    if 28 <= days <= 31:
        return "m"
    if 364 <= days <= 366:
        return "y"
    return ""


def coarse_timelimit(bucket: str) -> str:
    return _COARSE_TO_TIMELIMIT.get(bucket, "")


def coarse_reddit_time_filter(bucket: str) -> str:
    return _COARSE_TO_REDDIT.get(bucket, "")


def result_date(result: dict) -> _dt.date | None:
    """Extract a trustworthy calendar date from a result dict.

    Returns None when there is no date or it is not trustworthy (year-only,
    unparseable). Year-only is deliberately ignored: dropping a 2026 paper
    from a December window because "2026" parsed to Jan 1 would be worse than
    declining to judge it.
    """
    if not isinstance(result, dict):
        return None
    for key in _DATE_KEYS:
        val = result.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            # Unix epoch seconds (reddit created_utc).
            try:
                return _dt.datetime.fromtimestamp(float(val), _dt.timezone.utc).date()
            except (OverflowError, OSError, ValueError):
                continue
        text = str(val).strip()
        if not text:
            continue
        if _ISO_RE.match(text[:10]):
            try:
                return _dt.date.fromisoformat(text[:10])
            except ValueError:
                continue
        if re.fullmatch(r"\d{4}", text):
            continue  # year-only: not trustworthy at day granularity
        if text.isdigit():
            try:
                return _dt.datetime.fromtimestamp(int(text), _dt.timezone.utc).date()
            except (OverflowError, OSError, ValueError):
                continue
        try:
            dt = email.utils.parsedate_to_datetime(text)
            if dt is not None:
                if dt.tzinfo is not None:
                    dt = dt.astimezone(_dt.timezone.utc)
                return dt.date()
        except (TypeError, ValueError):
            continue
    return None


def in_window(day: _dt.date, since: _dt.date | None,
              until: _dt.date | None) -> bool:
    if since is not None and day < since:
        return False
    if until is not None and day > until:
        return False
    return True


def filter_by_window(results: list, since: str, until: str) -> tuple[list, dict]:
    """Client-side exact filter over dated results.

    Undated results are RETAINED (the engine gave us nothing to judge) and
    counted, so the caller can see the limit of what was enforceable.
    Returns ``(kept, stats)`` with stats ``{"total","dated","undated",
    "dropped","kept"}``.
    """
    stats = {"total": 0, "dated": 0, "undated": 0, "dropped": 0, "kept": 0}
    if not (since or until):
        return results, stats
    s = _dt.date.fromisoformat(since) if since else None
    u = _dt.date.fromisoformat(until) if until else None
    kept = []
    for r in results:
        stats["total"] += 1
        day = result_date(r)
        if day is None:
            stats["undated"] += 1
            kept.append(r)
            continue
        stats["dated"] += 1
        if in_window(day, s, u):
            kept.append(r)
        else:
            stats["dropped"] += 1
    stats["kept"] = len(kept)
    return kept, stats


def build_date_filter_block(*, since: str, until: str,
                            engines_used: list[str],
                            server_applied: set[str] | frozenset[str] = frozenset(),
                            coarse: str = "",
                            client_stats: dict[str, dict] | None = None,
                            note: str = "") -> dict:
    """Build the ``date_filter`` block shipped in every windowed result.

    ``applied`` names engines whose output actually honored the window (an
    exact server-side filter, a server-side coarse bucket, or an exact
    client-side filter over dated results). ``unsupported`` names engines that
    returned results but could not filter, so a caller is never misled.
    """
    client_stats = client_stats or {}
    applied: list[str] = []
    unsupported: list[str] = []
    detail: dict[str, str] = {}
    seen: set[str] = set()
    for eng in engines_used:
        if eng in seen:
            continue
        seen.add(eng)
        if eng in server_applied:
            applied.append(eng)
            detail[eng] = "server"
            continue
        st = client_stats.get(eng) or {}
        if eng in CLIENT_FILTERABLE and st.get("dated", 0) > 0:
            # An exact client-side filter is stronger than a coarse bucket, so
            # it wins the label when the engine also received a bucket.
            applied.append(eng)
            detail[eng] = "client"
            continue
        if coarse and eng in SERVER_COARSE:
            applied.append(eng)
            detail[eng] = "server-coarse"
            continue
        unsupported.append(eng)

    notes: list[str] = []
    if note:
        notes.append(note)
    server_names = [e for e in applied if detail.get(e) == "server"]
    coarse_names = [e for e in applied if detail.get(e) == "server-coarse"]
    client_names = [e for e in applied if detail.get(e) == "client"]
    if server_names:
        notes.append("exact server-side filter: " + ", ".join(server_names))
    if coarse_names:
        per = {"d": "day", "w": "week", "m": "month", "y": "year"}.get(coarse, coarse)
        notes.append(f"server-side coarse bucket '{per}': " + ", ".join(coarse_names))
    if client_names:
        freed = []
        for e in client_names:
            st = client_stats.get(e) or {}
            dropped = st.get("dropped", 0)
            undated = st.get("undated", 0)
            tail = []
            if dropped:
                tail.append(f"{dropped} out-of-window dropped")
            if undated:
                tail.append(f"{undated} undated kept")
            freed.append(e + (f" ({', '.join(tail)})" if tail else ""))
        notes.append("client-side date filter: " + "; ".join(freed))
    if unsupported:
        notes.append("no date filter (results may be older than the window): "
                     + ", ".join(unsupported))
    return {
        "since": since or None,
        "until": until or None,
        "applied": applied,
        "unsupported": unsupported,
        "note": "; ".join(notes),
        "detail": detail,
    }
