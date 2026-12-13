"""Browser action tool — expose the CDP/Helium browser capabilities over MCP.

Two layers live here:

1. **Ref-based addressing** (the current contract).  ``snap`` runs one JS
   pass over the document, stamps every actionable node with
   ``data-jcode-ref="N"``, and returns a compact one-line-per-node list.  Every
   action then targets by ``ref`` > ``label`` > ``text`` > ``selector``; the
   resolver runs in the page and, when nothing matches, returns the three
   closest names instead of a bare "not found".  Refs are stable across
   snapshots of the same page (the stamp is only assigned once per element),
   so a second snapshot can be diffed against the first.

2. **The legacy program layer**.  ``steps`` still runs an ordered program in
   one tab, and ``click`` with a plain ``selector`` behaves exactly as before.

Tab lifecycle (the rule that keeps this repo leak-free):
- Every tool call acquires a page through the SAME acquisition path the
  existing browser tools use (``search_gai._get_optimized_page``) — a hidden
  background tab, registered in the CDP owned-target registry.
- The tab is closed in a ``finally`` block (plus the usual orphan sweep),
  so a call can never leak a tab. Each call therefore starts from a clean
  page — no cross-call state leaks between agents.
- ``session_id`` reuses a persistent tab (``session.get_page``) instead, which
  is what makes refs survive across calls.

SSRF discipline:
- Every URL goes through ``security.validate_url`` (public http/https only,
  private IP / DNS-rebinding blocked) BEFORE the browser is told to fetch it.
- The browser follows redirects itself, so the FINAL url is re-validated
  after navigation; a landing on a blocked address aborts the step and the
  page content is never returned.

Failure style: advisory only. Every failure returns
``{"success": false, "error": "..."}`` — the server never crashes and no
step raises out of the tool.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
import uuid
from typing import Any

from cdp_client import CDPPage
from config import HELIUM_CDP
from search_gai import _cleanup_orphan_tabs, _get_optimized_page
from security import SecurityError, validate_url

logger = logging.getLogger("cdp_actions")

# ── Surface ────────────────────────────────────────────────────────

ACTIONS = (
    "navigate",   # url             — go to a URL (SSRF-validated)
    "snap",       # max_refs?       — compact ref-stamped snapshot (replaces aria)
    "click",      # ref/label/text/selector
    "type",       # text + ref/label/selector
    "fill",       # fields{} + optional submit
    "select",     # ref/label/text + option text
    "check",      # ref/label/text  (text="off" unchecks)
    "upload",     # ref/label/selector + text=path[,path]
    "hover",      # ref/label/text/selector
    "scroll",     # ref/label/selector (into view) or text="down"/"up:600"/"top"/"bottom"
    "read",       # ref/label/text/selector (or the whole page)
    "wait",       # selector (or "!selector" for gone), text ("url:..." / visible text)
    "key",        # key
    "evaluate",   # text = JS expression
    "html",       #                — page HTML
    "text",       # selector?      — inner text (legacy name for read)
    "aria",       # alias of snap  — accessibility-tree callers keep working
    "screenshot", #                — PNG/JPEG written to a temp file
)

LOAD_STATES = ("domcontentloaded", "load", "networkidle")

MAX_STEPS = 25
MAX_STEP_TIMEOUT = 120.0
MAX_TOTAL_SECONDS = 300.0
DEFAULT_MAX_CHARS = 20000
MAX_MAX_CHARS = 200000
DEFAULT_STEP_TIMEOUT = 30.0
DEFAULT_MAX_REFS = 150
MAX_MAX_REFS = 2000
# Context budget for one snapshot, in chars (the measured target from the
# design doc). Raising max_refs above the default scales it (see
# format_snapshot): the budget is the default-economy rule, not a hard ceiling.
SNAP_CHAR_BUDGET = 1500

# Previous snapshot per state key, for changed_only. A session keeps its key
# across calls; a throwaway tab gets one key per call (so two snaps inside one
# steps program can still diff).
_SNAP_STATE: dict[str, dict] = {}
_MAX_SNAP_STATE = 32


class _StepError(Exception):
    """A single step failed — carries the step index for the caller."""

    def __init__(self, index: int, message: str, action: str = "",
                 results: list[dict] | None = None):
        super().__init__(message)
        self.index = index
        self.message = message
        self.action = action
        self.results = results or []


# ── In-page JavaScript ─────────────────────────────────────────────
#
# Kept as plain strings so the offline tests can assert their shape without a
# browser. The resolver and the snapshot share the same node vocabulary
# (kind/name/box), which is why they are written next to each other.

# Shared helpers. ``KIND`` is the role printed in a snapshot; ``ACTIONABLE`` is
# the exact node set from the design doc; ``NAME`` is label -> aria-label ->
# placeholder -> title -> text, in that order.
_JS_HELPERS = r"""
  const clean = (s) => String(s == null ? '' : s).replace(/\s+/g, ' ').trim();
  const KIND = (el) => {
    const tag = el.tagName.toLowerCase();
    const ty = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'select') return 'select';
    if (tag === 'textarea') return 'textarea';
    if (tag === 'input') {
      if (ty === 'checkbox') return 'checkbox';
      if (ty === 'radio') return 'radio';
      if (ty === 'file') return 'file';
      if (ty === 'button' || ty === 'submit' || ty === 'reset' || ty === 'image') return 'button';
      if (ty === 'password') return 'password';
      if (ty === 'search') return 'searchbox';
      return 'textbox';
    }
    if (el.isContentEditable) return 'editbox';
    if (tag === 'button') return 'button';
    if (tag === 'summary') return 'summary';
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (role) return role;
    return tag;
  };
  const ACTIONABLE = (el) => {
    const tag = el.tagName.toLowerCase();
    const ty = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && ty === 'hidden') return false;
    if (tag === 'a' && el.hasAttribute('href')) return true;
    if (tag === 'button' || tag === 'select' || tag === 'textarea' || tag === 'summary') return true;
    if (tag === 'input') return true;
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (['button','link','checkbox','radio','tab','menuitem','option','switch','combobox','searchbox','textbox'].includes(role)) return true;
    if (el.isContentEditable) return true;
    if (el.hasAttribute('onclick')) return true;
    return false;
  };
  const NAME = (el) => {
    let n = el.getAttribute('aria-label');
    if (!n && el.getAttribute('aria-labelledby')) {
      n = el.getAttribute('aria-labelledby').split(/\s+/)
        .map((id) => { const r = el.ownerDocument.getElementById(id); return r ? r.textContent : ''; })
        .join(' ');
    }
    if (!n && el.labels && el.labels.length) n = el.labels[0].textContent;
    if (!n) { const l = el.closest ? el.closest('label') : null; if (l) n = l.textContent; }
    if (!n) n = el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('alt');
    if (!n) {
      const tag = el.tagName.toLowerCase();
      const ty = (el.getAttribute('type') || '').toLowerCase();
      if ((tag === 'input' && ['button','submit','reset','image'].includes(ty))
          || tag === 'button' || tag === 'summary' || tag === 'a' || el.isContentEditable) {
        n = el.innerText || el.textContent;
      }
    }
    if (!n) n = el.getAttribute('name');
    return clean(n);
  };
  const SELECTOR = 'a[href],button,input,select,textarea,summary,[role],[contenteditable],[onclick]';
  const STRIP = (t) => { const o = {}; for (const k in t) { if (k !== 'el') o[k] = t[k]; } return o; };
"""

# The resolver. Returns {ok, el, strategy, name, kind, x, y, w, h, value,
# checked} or {ok:false, strategy, reason, candidates:[3 names]}.
# Strategy order is ref > label > text > selector. A stale ref never falls
# through to another strategy: that would silently act on the wrong element.
_JS_RESOLVE = r"""
  const RESOLVE = (d) => {
    const pool = [];
    for (const el of document.querySelectorAll(SELECTOR)) {
      if (!ACTIONABLE(el)) continue;
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) continue;
      pool.push(el);
      if (pool.length >= 600) break;
    }
    const labels = (el) => clean(NAME(el)).toLowerCase();
    const textOf = (el) => clean(el.innerText || el.textContent || '').toLowerCase();
    const score = (a, b) => {
      if (!b) return 0;
      if (a === b) return 100;
      if (a.startsWith(b) || b.startsWith(a)) return 80 - Math.abs(a.length - b.length);
      if (a.includes(b)) return 60 - Math.abs(a.length - b.length);
      const ta = new Set(a.split(/\s+/));
      let hit = 0;
      for (const tok of b.split(/\s+/)) { if (ta.has(tok)) hit += 1; }
      return hit ? 20 + 10 * hit : 0;
    };
    const closest = (q) => {
      const ql = clean(q).toLowerCase();
      return pool.map((el) => ({ el: el, s: score(labels(el), ql) }))
        .filter((x) => x.s > 0)
        .sort((a, b) => b.s - a.s)
        .slice(0, 3)
        .map((x) => KIND(x.el) + ' "' + clean(NAME(x.el)) + '"');
    };
    let el = null;
    let strategy = null;
    let tried = [];
    if (d.ref !== undefined && d.ref !== null && d.ref !== '') {
      const safe = String(d.ref).replace(/[^0-9]/g, '');
      el = safe ? document.querySelector('[data-jcode-ref="' + safe + '"]') : null;
      strategy = 'ref';
      if (!el) {
        return { ok: false, strategy: 'ref',
                 reason: 'ref ' + safe + ' no longer exists: the page changed or was replaced, re-run snap',
                 candidates: closest(d.label || d.text || '') };
      }
    }
    if (!el && d.label) {
      const ql = clean(d.label).toLowerCase();
      let exact = null; let contains = null;
      for (const c of pool) { const n = labels(c); if (n === ql) { exact = c; break; } if (!contains && n.includes(ql)) contains = c; }
      el = exact || contains;
      tried.push('label');
      if (el) strategy = 'label';
    }
    if (!el && d.text) {
      const ql = clean(d.text).toLowerCase();
      let exact = null; let contains = null;
      for (const c of pool) { const n = textOf(c); if (n === ql) { exact = c; break; } if (!contains && n.includes(ql)) contains = c; }
      el = exact || contains;
      tried.push('text');
      if (el) strategy = 'text';
    }
    if (!el && d.selector) {
      try { el = document.querySelector(d.selector); } catch (e) {
        return { ok: false, strategy: 'selector',
                 reason: 'invalid selector (' + d.selector + '): ' + e.message, candidates: [] };
      }
      tried.push('selector');
      if (el) strategy = 'selector';
    }
    if (!el) {
      const q = d.label || d.text || d.selector || '';
      return { ok: false, strategy: null,
               reason: 'target not found (tried ' + (tried.join(' > ') || 'nothing') + '): ' + clean(q),
               candidates: closest(q) };
    }
    if (d.scroll) { try { el.scrollIntoView({ block: 'center', inline: 'center' }); } catch (e) {} }
    const r = el.getBoundingClientRect();
    const kind = KIND(el);
    const out = { ok: true, el: el, strategy: strategy, name: NAME(el), kind: kind,
                  tag: el.tagName.toLowerCase(), x: r.left + r.width / 2, y: r.top + r.height / 2,
                  w: r.width, h: r.height, checked: !!el.checked };
    if (kind !== 'password' && kind !== 'file' && typeof el.value === 'string') out.value = el.value;
    if (kind === 'select') {
      const o = el.options[el.selectedIndex];
      out.options = Array.from(el.options).map((x) => clean(x.text)).slice(0, 40);
      out.selected = o ? clean(o.text) : '';
    }
    return out;
  };
"""


def _action_js(desc: dict, body: str) -> str:
    """Compose an in-page expression: helpers + resolver + *body*.

    *body* sees ``d`` (the target descriptor) and ``t`` (``RESOLVE(d)``), and
    must return a JSON-safe object. ``t.el`` is stripped automatically.
    """
    return ("(() => {\n" + _JS_HELPERS + _JS_RESOLVE
            + "\nconst d = " + json.dumps(desc) + ";\n"
            + "const t = RESOLVE(d);\n" + body + "\n})()")


SNAP_JS = ("() => {" + _JS_HELPERS + r"""
  const forms = Array.from(document.querySelectorAll('form'));
  const formName = (f) => {
    const a = f.getAttribute('aria-label');
    if (a) return clean(a);
    // Only a legend belonging to THIS form names it. httpbin's form contains a
    // fieldset legend "Pizza Size" for its radio group; using it labelled the
    // whole order form after one radio group.
    let lg = null;
    try { lg = f.querySelector(':scope > legend'); } catch (e) { lg = null; }
    if (lg) return clean(lg.textContent);
    return f.id || '';
  };
  // Refs are stable: read what this document already stamped, then clear the
  // attribute so a node that is no longer actionable cannot be resolved by a
  // stale ref. Surviving nodes get their old number back below.
  const prevRef = new Map();
  document.querySelectorAll('[data-jcode-ref]').forEach((e) => {
    prevRef.set(e, e.getAttribute('data-jcode-ref'));
    e.removeAttribute('data-jcode-ref');
  });
  let seq = window.__jcodeSeq || 0;
  const doc = document.documentElement;
  const vw = window.innerWidth || doc.clientWidth || 1280;
  const vh = window.innerHeight || doc.clientHeight || 720;
  const nodes = [];
  let total = 0, invisible = 0, rendered = 0, offscreen = 0;
  for (const el of document.querySelectorAll(SELECTOR)) {
    if (!ACTIONABLE(el)) continue;
    total += 1;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) { invisible += 1; continue; }
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' || el.hidden) { invisible += 1; continue; }
    rendered += 1;
    let ref = prevRef.get(el);
    if (!ref) { seq += 1; ref = String(seq); }
    el.setAttribute('data-jcode-ref', ref);
    const kind = KIND(el);
    const inView = r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw;
    if (!inView) offscreen += 1;
    const node = { ref: ref, role: kind, kind: kind, name: NAME(el),
                   tag: el.tagName.toLowerCase(), inView: inView,
                   disabled: !!el.disabled, required: !!el.required };
    if (kind === 'password') node.passwordLen = (el.value || '').length;
    else if (kind === 'checkbox' || kind === 'radio') node.checked = !!el.checked;
    else if (kind === 'file') {
      node.fileCount = el.files ? el.files.length : 0;
      node.fileNames = el.files ? Array.from(el.files).map((f) => f.name).slice(0, 3) : [];
    } else if (kind === 'select') {
      const o = el.options[el.selectedIndex];
      node.value = o ? clean(o.text) : '';
      node.options = Array.from(el.options).map((x) => clean(x.text)).slice(0, 40);
    } else if (el.isContentEditable) node.value = clean(el.innerText || '').slice(0, 200);
    else if (typeof el.value === 'string') node.value = el.value.slice(0, 200);
    const ph = el.getAttribute('placeholder');
    if (ph) node.placeholder = clean(ph);
    if (el.form && forms.indexOf(el.form) >= 0) node.formIdx = forms.indexOf(el.form);
    nodes.push(node);
    if (nodes.length >= 2000) break;
  }
  window.__jcodeSeq = seq;
  return { url: location.href, title: document.title || '', nodes: nodes,
           totalActionable: total, rendered: rendered, invisible: invisible,
           offscreen: offscreen, forms: forms.map(formName) };
}""")


# ── Snapshot formatting (pure, offline-testable) ───────────────────

def _q(text: Any, limit: int = 60) -> str:
    """One-line, ASCII-quoted, length-capped text."""
    s = " ".join(str(text if text is not None else "").split())
    if len(s) > limit:
        s = s[: max(0, limit - 3)] + "..."
    return s.replace('"', "'")


def format_node(node: dict) -> str:
    """Render one snapshot node as the single line the model reads."""
    ref = node.get("ref")
    role = node.get("role") or "element"
    name = _q(node.get("name") or "")
    kind = node.get("kind") or ""
    parts = [f"[{ref}] {role}"]
    if name:
        parts.append(f'"{name}"')
    if kind == "password":
        plen = int(node.get("passwordLen") or 0)
        parts.append(f"(password, {plen} chars)" if plen else "(password, empty)")
    elif kind in ("checkbox", "radio"):
        parts.append("(checked)" if node.get("checked") else "(unchecked)")
    elif kind == "file":
        count = int(node.get("fileCount") or 0)
        if count:
            names = ", ".join(_q(x, 40) for x in (node.get("fileNames") or [])[:3])
            parts.append(f"({count} file{'s' if count != 1 else ''}: {names})")
        else:
            parts.append("(no file)")
    elif kind == "select":
        value = _q(node.get("value") or "")
        parts.append(f'= "{value}"' if value else "(empty)")
        options = [_q(o, 30) for o in (node.get("options") or [])]
        if options:
            if len(options) <= 5:
                parts.append("[" + " | ".join(options) + "]")
            else:
                parts.append(f"[{len(options)} options]")
    elif kind in ("textbox", "searchbox", "textarea", "editbox"):
        value = _q(node.get("value") or "")
        parts.append(f'= "{value}"' if value else "(empty)")
        ph = _q(node.get("placeholder") or "")
        if ph and ph.lower() != name.lower():
            parts.append(f'placeholder="{ph}"')
    if node.get("disabled"):
        parts.append("[disabled]")
    if node.get("required"):
        parts.append("[required]")
    return " ".join(parts)


def format_snapshot(raw: dict, max_refs: int = DEFAULT_MAX_REFS) -> tuple[str, dict]:
    """Format a SNAP_JS payload.

    Lists what is visible in the viewport (the design's "what is now visible"
    rule — scroll, then snap again to see more), capped by BOTH *max_refs* and
    a context budget (``SNAP_CHAR_BUDGET``), and always says how many nodes
    were hidden. The budget exists because the measured target is chars, not
    lines: a dense 1080p viewport (Wikipedia's main page: 64 visible
    actionable nodes, ~2.5 KB at one 60-char line per node) cannot meet a
    ~1.5 KB target at 150 lines. A caller who wants more raises max_refs, which
    also raises the budget proportionally.

    Returns ``(text, {"map": ref->line, ...})`` where ``map`` covers every
    rendered node, so ``changed_only`` diffs real state rather than only what
    happened to be on screen.
    """
    nodes = raw.get("nodes") or []
    lines = [f"url: {raw.get('url') or ''}"]
    if raw.get("title"):
        lines[0] += f"  title: {_q(raw.get('title'), 80)}"

    node_map = {str(n.get("ref")): format_node(n) for n in nodes}
    visible = [n for n in nodes if n.get("inView")]
    offscreen = len(nodes) - len(visible)
    budget = (SNAP_CHAR_BUDGET if max_refs <= DEFAULT_MAX_REFS
              else max(SNAP_CHAR_BUDGET, max_refs * 40))

    forms = raw.get("forms") or []
    form_counts: dict[Any, int] = {}
    for n in visible:
        fi = n.get("formIdx")
        if fi is not None:
            form_counts[fi] = form_counts.get(fi, 0) + 1

    shown: list[dict] = []
    seen_forms: set = set()
    stop_reason = ""
    used = len(lines[0])
    for n in visible:
        if len(shown) >= max_refs:
            stop_reason = "cap"
            break
        line = node_map[str(n.get("ref"))]
        header = ""
        fi = n.get("formIdx")
        if (fi is not None and form_counts.get(fi, 0) >= 2
                and fi not in seen_forms):
            fname = forms[fi] if 0 <= fi < len(forms) else ""
            header = f"form[{fi}]"
            if fname:
                header += f' "{_q(fname, 40)}"'
            header += f" ({form_counts[fi]} fields)"
        add = len(line) + 1 + (len(header) + 1 if header else 0)
        # Reserve room for the mandatory "... N more" line.
        if shown and used + add > budget - 160:
            stop_reason = "budget"
            break
        if header:
            lines.append(header)
            seen_forms.add(fi)
        lines.append(line)
        shown.append(n)
        used += add

    not_shown_in_view = len(visible) - len(shown)
    hidden = not_shown_in_view + offscreen
    if hidden:
        bits = [f"shown {len(shown)} of {raw.get('totalActionable', len(nodes))} actionable"]
        if not_shown_in_view:
            if stop_reason == "budget":
                bits.append(f"{not_shown_in_view} over the ~{budget}-char budget; "
                            f"pass max_refs={max_refs * 3} for more")
            else:
                bits.append(f"{not_shown_in_view} over max_refs={max_refs}; "
                            "pass a larger max_refs for more")
        if offscreen:
            bits.append(f"{offscreen} outside the viewport — scroll then snap")
        lines.append(f"... {hidden} more (" + "; ".join(bits) + ")")

    text = "\n".join(lines)
    return text, {"map": node_map, "shown": len(shown), "lines": len(lines),
                  "chars": len(text), "hidden": hidden}


def diff_snapshots(prev: dict[str, str], cur: dict[str, str]) -> tuple[list[str], str]:
    """Diff two ref->line maps. Returns (lines, summary like '+3 -1 ~2')."""
    added = [r for r in cur if r not in prev]
    removed = [r for r in prev if r not in cur]
    changed = [r for r in cur if r in prev and cur[r] != prev[r]]
    lines = [f"+ {cur[r]}" for r in added]
    lines += [f"- {prev[r]}" for r in removed]
    lines += [f"~ {cur[r]}" for r in changed]
    return lines, f"+{len(added)} -{len(removed)} ~{len(changed)}"


# ── Step normalization + validation ────────────────────────────────

def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_step(raw: dict) -> dict:
    """Coerce one step (or the single-action call) into the internal shape."""
    text = raw.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    ref = raw.get("ref")
    ref = None if ref in (None, "") else _as_int(ref, 0) or None
    fields = raw.get("fields")
    if isinstance(fields, str):
        try:
            fields = json.loads(fields)
        except (TypeError, ValueError):
            fields = {}
    if fields is not None and not isinstance(fields, dict):
        # A list of {label|ref|selector, value} is accepted too — it is what
        # form-fill callers already send.
        converted: dict = {}
        if isinstance(fields, list):
            for item in fields:
                if not isinstance(item, dict):
                    continue
                key = (item.get("label") or item.get("ref")
                       or item.get("selector") or "")
                if key != "":
                    converted[str(key)] = item.get("value", "")
        fields = converted
    return {
        "action": str(raw.get("action", "") or "").strip().lower(),
        "url": str(raw.get("url", "") or "").strip(),
        "selector": str(raw.get("selector", "") or "").strip(),
        "ref": ref,
        "label": str(raw.get("label", "") or "").strip(),
        "text": text,
        "key": str(raw.get("key", "") or "").strip(),
        "expression": str(raw.get("expression", "") or "").strip(),
        "wait_state": str(raw.get("wait_state", "") or "domcontentloaded").strip().lower(),
        "depth": max(1, min(100, _as_int(raw.get("depth", 5), 5))),
        "fields": fields or {},
        "submit": str(raw.get("submit", "") or "").strip(),
        "max_refs": max(1, min(MAX_MAX_REFS, _as_int(raw.get("max_refs",
                                                             DEFAULT_MAX_REFS),
                                                     DEFAULT_MAX_REFS))),
        "changed_only": bool(raw.get("changed_only", False)),
        "value": raw.get("value", ""),
        "fill_and_submit": bool(raw.get("fill_and_submit", False)),
    }


def _has_target(step: dict, *, use_text: bool = True) -> bool:
    return bool(step["ref"] or step["label"] or step["selector"]
                or (use_text and step["text"]))


def _validate_step(step: dict, index: int) -> None:
    """Raise ValueError with a human-readable reason when a step is malformed."""
    action = step["action"]
    if action not in ACTIONS:
        raise ValueError(
            f"unknown action {action!r} — expected one of {', '.join(ACTIONS)}")
    if action == "navigate" and not step["url"]:
        raise ValueError("action=navigate requires a url")
    if action in ("click", "hover") and not _has_target(step):
        raise ValueError(f"action={action} requires one of ref, label, text, selector")
    if action == "type" and not step["text"]:
        raise ValueError("action=type requires text")
    if action == "fill" and not step["fields"]:
        raise ValueError(
            "action=fill requires fields: an object of label-or-ref -> value")
    if action == "select" and not _has_target(step, use_text=False):
        raise ValueError("action=select requires ref/label/selector plus the option text in text")
    if action == "select" and not (step["text"] or step["value"]):
        raise ValueError("action=select requires text (option text or value)")
    if action == "check" and not _has_target(step, use_text=False):
        raise ValueError("action=check requires ref, label, text or selector")
    if action == "upload":
        if not _has_target(step, use_text=False):
            raise ValueError("action=upload requires ref, label or selector")
        if not step["text"]:
            raise ValueError("action=upload requires text = local file path(s)")
    if action == "scroll" and not _has_target(step, use_text=False) and not step["text"]:
        raise ValueError("action=scroll requires a target or text (down/up:N/top/bottom)")
    if action == "read" and step.get("expression"):
        raise ValueError("action=read takes no expression")
    if action == "evaluate" and not (step["text"] or step["expression"]):
        raise ValueError("action=evaluate requires text = the JS expression")
    if action == "key" and not step["key"]:
        raise ValueError("action=key requires a key")
    if step["wait_state"] not in LOAD_STATES:
        raise ValueError(
            f"unknown wait_state {step['wait_state']!r} — expected one of "
            f"{', '.join(LOAD_STATES)}")


# ── Navigation (SSRF-validated) ────────────────────────────────────

async def _navigate(page: CDPPage, url: str, wait_state: str,
                    timeout: float) -> None:
    """Validate + navigate, then re-validate the landing URL.

    The browser resolves redirects itself, so the address the page actually
    ended up on is checked against ``validate_url`` before any content is
    handed back to the caller.
    """
    try:
        await validate_url(url)
    except SecurityError as e:
        raise ValueError(f"URL rejected by SSRF validation: {e}") from e

    await page.goto(url, wait_until="commit", timeout=timeout)
    if wait_state and wait_state != "commit":
        await page.wait_for_load_state(wait_state, timeout=min(timeout, 20.0))
    await asyncio.sleep(0.2)

    final = page.url
    if final and final not in ("about:blank", "") and not final.startswith("data:"):
        try:
            await validate_url(final)
        except SecurityError as e:
            raise ValueError(
                f"navigation landed on a blocked URL ({final}) — "
                f"SSRF validation failed: {e}") from e


# ── Targeting helpers ──────────────────────────────────────────────

def _target_desc(step: dict, *, text_as_match: bool = True,
                 scroll: bool = True) -> dict:
    """Build the resolver descriptor from a step.

    ``text`` is the acting payload for type/fill/select and a *matcher* for
    click/hover/read/check/scroll. The action decides, so one param serves
    both without ambiguity.
    """
    desc: dict[str, Any] = {"scroll": scroll}
    if step.get("ref"):
        desc["ref"] = step["ref"]
    if step.get("label"):
        desc["label"] = step["label"]
    if step.get("selector"):
        desc["selector"] = step["selector"]
    if text_as_match and step.get("text"):
        desc["text"] = step["text"]
    return desc


def _ref_desc(ref: Any) -> dict:
    return {"ref": ref, "scroll": True}


def _missing_target(res: dict) -> str:
    """Render the repairable not-found error (reason + 3 closest names)."""
    reason = res.get("reason") or "target not found"
    cands = res.get("candidates") or []
    if cands:
        return f"{reason} — closest: " + "; ".join(cands)
    return reason + " — no similar names on this page"


# ── New actions ────────────────────────────────────────────────────

async def _snap(page: CDPPage, step: dict, ctx: dict) -> dict:
    raw = await page.evaluate(SNAP_JS)
    if not isinstance(raw, dict):
        raise ValueError("snapshot failed: the page returned no data")
    text, meta = format_snapshot(raw, max_refs=step["max_refs"])
    state_key = ctx.get("state_key") or ""
    prev = _SNAP_STATE.get(state_key)
    changed = False
    if step["changed_only"]:
        if prev and prev.get("url") == raw.get("url"):
            lines, summary = diff_snapshots(prev.get("map") or {}, meta["map"])
            shown_lines = lines[: step["max_refs"]]
            body = "\n".join(shown_lines) if shown_lines else "(no changes)"
            if len(lines) > len(shown_lines):
                body += f"\n... {len(lines) - len(shown_lines)} more changes"
            text = f"changed_only {summary}\n{body}"
            changed = True
        else:
            why = "first snapshot" if not prev else "page changed"
            text = f"changed_only: no previous snapshot of this page ({why}) — full snapshot\n{text}"
    if state_key:
        _SNAP_STATE[state_key] = {"url": raw.get("url"), "map": meta["map"]}
        if len(_SNAP_STATE) > _MAX_SNAP_STATE:
            for key in list(_SNAP_STATE)[: len(_SNAP_STATE) - _MAX_SNAP_STATE]:
                _SNAP_STATE.pop(key, None)
    return {"action": "snap", "snapshot": text, "chars": len(text),
            "nodes": meta["shown"], "refs": len(meta["map"]),
            "hidden": meta["hidden"], "changed_only": changed,
            "url": page.url}


async def _resolve(page: CDPPage, desc: dict) -> dict:
    return await page.evaluate(_action_js(desc, "return STRIP(t);"))


async def _click(page: CDPPage, step: dict) -> dict:
    desc = _target_desc(step)
    if not (desc.get("ref") or desc.get("label") or desc.get("text")
            or desc.get("selector")):
        raise ValueError("click requires ref, label, text or selector")
    res = await _resolve(page, desc)
    if not res or not res.get("ok"):
        raise ValueError(_missing_target(res or {}))
    if not res.get("w") or not res.get("h"):
        raise ValueError(
            f"target has no box (hidden or zero-size): {res.get('name')!r}")
    await page.click_at(res["x"], res["y"])
    return {"action": "click", "strategy": res.get("strategy"),
            "name": res.get("name"), "ref": step["ref"],
            "selector": step["selector"], "clicked": True, "url": page.url}


async def _hover(page: CDPPage, step: dict) -> dict:
    res = await _resolve(page, _target_desc(step))
    if not res or not res.get("ok"):
        raise ValueError(_missing_target(res or {}))
    await page.mouse_move(res["x"], res["y"])
    await asyncio.sleep(0.25)
    return {"action": "hover", "strategy": res.get("strategy"),
            "name": res.get("name"), "hovered": True, "url": page.url}


async def _type(page: CDPPage, step: dict) -> dict:
    desc = _target_desc(step, text_as_match=False)
    if desc.get("ref") or desc.get("label") or desc.get("selector"):
        res = await page.evaluate(_action_js(desc, r"""
          if (!t.ok) return STRIP(t);
          const el = t.el;
          try { el.scrollIntoView({ block: 'center' }); } catch (e) {}
          el.focus();
          if (el.isContentEditable) {
            const r = document.createRange(); r.selectNodeContents(el);
            const s = getSelection(); s.removeAllRanges(); s.addRange(r);
          } else if (el.select) { try { el.select(); } catch (e) {} }
          return { ok: true, strategy: t.strategy, name: t.name, kind: t.kind };
        """))
        if not res or not res.get("ok"):
            raise ValueError(_missing_target(res or {}))
    elif step["selector"]:
        if not await page.query_selector(step["selector"]):
            raise ValueError(f"type target not found: {step['selector']}")
    await page.type_text(step["text"])
    return {"action": "type", "selector": step["selector"],
            "ref": step["ref"], "label": step["label"],
            "chars": len(step["text"]), "url": page.url}


def _coerce_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _field_desc(field_key: str) -> dict:
    """Map a fill() key to a resolver descriptor: ref, label or selector."""
    key = str(field_key).strip()
    low = key.lower()
    desc: dict[str, Any] = {"scroll": True}
    if key.isdigit() or low.startswith("ref:"):
        desc["ref"] = key.split(":")[-1].strip()
    elif low.startswith("label:"):
        desc["label"] = key.split(":", 1)[1].strip()
    elif key.startswith(("#", ".", "[")):
        desc["selector"] = key
    else:
        desc["label"] = key
    return desc


async def _fill_one(page: CDPPage, key: str, value: Any) -> dict:
    """Fill one field by label or ref. Never raises — reports per field."""
    raw_key = str(key).strip()
    value = _coerce_value(value)
    desc = _field_desc(raw_key)
    res = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      const el = t.el;
      const kind = t.kind;
      const v = String(d.value == null ? '' : d.value);
      if (kind === 'file') {
        return { ok: false, strategy: t.strategy, name: t.name, kind: kind,
                 reason: 'this is a file input; use action=upload with a local path' };
      }
      if (kind === 'select') {
        const opts = Array.from(el.options);
        const low = v.toLowerCase();
        const m = opts.find((o) => o.text.trim() === v)
          || opts.find((o) => o.text.trim().toLowerCase() === low)
          || opts.find((o) => o.value === v)
          || opts.find((o) => o.text.trim().toLowerCase().includes(low));
        if (!m) {
          return { ok: false, strategy: t.strategy, name: t.name, kind: kind,
                   reason: 'no <option> matches "' + v + '"',
                   options: opts.slice(0, 10).map((o) => o.text.trim()) };
        }
        const before = el.options[el.selectedIndex] ? el.options[el.selectedIndex].text.trim() : '';
        el.value = m.value;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        const after = el.options[el.selectedIndex] ? el.options[el.selectedIndex].text.trim() : '';
        return { ok: true, strategy: t.strategy, name: t.name, kind: kind,
                 before: before, value: after, y: t.y, x: t.x };
      }
      if (kind === 'checkbox' || kind === 'radio') {
        const want = !['', 'false', '0', 'off', 'no', 'unchecked'].includes(v.toLowerCase());
        return { ok: true, strategy: t.strategy, name: t.name, kind: kind,
                 checked: !!el.checked, want: want, x: t.x, y: t.y };
      }
      try { el.scrollIntoView({ block: 'center' }); } catch (e) {}
      el.focus();
      // Types whose UI is a picker/native widget do not accept insertText:
      // measured on <input type=time> (httpbin delivery time) — typing "19:30"
      // left value "". Set these through the native value setter instead.
      const itype = (el.getAttribute('type') || '').toLowerCase();
      if (['date','time','datetime-local','month','week','color','range'].includes(itype)) {
        const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement;
        const setter = Object.getOwnPropertyDescriptor(proto.prototype, 'value').set;
        setter.call(el, v);
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return { ok: true, strategy: t.strategy, name: t.name, kind: kind,
                 mode: 'set', value: el.value, x: t.x, y: t.y };
      }
      if (el.isContentEditable) {
        const r = document.createRange(); r.selectNodeContents(el);
        const s = getSelection(); s.removeAllRanges(); s.addRange(r);
      } else if (el.select) { try { el.select(); } catch (e) {} }
      return { ok: true, strategy: t.strategy, name: t.name, kind: kind,
               value_before: (typeof el.value === 'string' ? el.value : ''), x: t.x, y: t.y };
    """.replace("d.value", json.dumps(value))))
    if not res or not res.get("ok"):
        return {"field": raw_key, "ok": False, "value": value,
                "error": _missing_target(res or {})}
    kind = res.get("kind")
    if kind in ("checkbox", "radio"):
        want = bool(res.get("want"))
        if bool(res.get("checked")) != want:
            await page.click_at(res["x"], res["y"])
        after = await page.evaluate(_action_js(desc, r"""
          if (!t.ok) return STRIP(t);
          return { ok: true, checked: !!t.el.checked, name: t.name, kind: t.kind };
        """))
        return {"field": raw_key, "ok": True, "strategy": res.get("strategy"),
                "name": res.get("name"), "value": "checked" if after.get("checked") else "unchecked",
                "checked_before": bool(res.get("checked")),
                "checked_after": bool(after.get("checked"))}
    if kind == "select":
        return {"field": raw_key, "ok": True, "strategy": res.get("strategy"),
                "name": res.get("name"), "value": res.get("value"),
                "before": res.get("before")}
    if res.get("mode") == "set":
        # Native picker input (date/time/color/range): value set through the
        # prototype setter because insertText does nothing on these widgets.
        got = res.get("value") or ""
        ok = bool(got) and got.strip() == value.strip()
        out = {"field": raw_key, "ok": ok, "strategy": res.get("strategy"),
               "name": res.get("name"), "value": _q(got, 60), "mode": "set"}
        if not ok:
            out["error"] = (f"the input normalised the value (wanted {_q(value, 60)!r}, "
                            f"stored {_q(got, 60)!r})")
        return out
    # Text-like control: real typing via Input.insertText, then read back.
    await page.type_text(value)
    after = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      const el = t.el;
      const v = el.isContentEditable ? (el.innerText || '')
                                     : (typeof el.value === 'string' ? el.value : '');
      return { ok: true, value: v, length: v.length, name: t.name, kind: t.kind };
    """))
    got = after.get("value")
    ok = (got or "") == value
    out = {"field": raw_key, "ok": ok, "strategy": res.get("strategy"),
           "name": res.get("name"), "value": _q(got, 60),
           "before": _q(res.get("value_before"), 60)}
    if not ok:
        out["error"] = f"value did not stick (wanted {_q(value, 60)!r}, got {_q(got, 60)!r})"
    return out


async def _fill(page: CDPPage, step: dict) -> dict:
    fields = step["fields"] or {}
    if not isinstance(fields, dict) or not fields:
        raise ValueError("fill requires fields: an object of label-or-ref -> value")
    results = []
    for key, value in fields.items():
        try:
            results.append(await _fill_one(page, key, value))
        except Exception as e:  # noqa: BLE001 — one field never kills the call
            results.append({"field": str(key), "ok": False,
                            "error": f"{type(e).__name__}: {e}"})
    ok_count = sum(1 for r in results if r.get("ok"))
    failed = [r for r in results if not r.get("ok")]
    out: dict[str, Any] = {"action": "fill", "fields": results,
                           "filled": ok_count, "failed": len(failed),
                           "url": page.url}
    submit = step.get("submit") or ""
    if submit:
        if failed and not step.get("fill_and_submit"):
            out["submitted"] = False
            out["submit_skipped"] = (
                f"{len(failed)} field(s) failed — submit skipped "
                f"(no half-filled form is submitted; pass fill_and_submit=true "
                f"to submit anyway)")
            return out
        sub_desc = _ref_desc(submit) if str(submit).isdigit() else {
            "label": str(submit), "scroll": True}
        res = await page.evaluate(_action_js(sub_desc, r"""
          if (!t.ok) {
            // A submit is often a value= button: try the visible-text match.
            return STRIP(t);
          }
          return { ok: true, name: t.name, x: t.x, y: t.y, w: t.w, h: t.h,
                   strategy: t.strategy, kind: t.kind };
        """))
        if not res or not res.get("ok"):
            out["submitted"] = False
            out["submit_error"] = _missing_target(res or {})
            return out
        await page.click_at(res["x"], res["y"])
        out["submitted"] = True
        out["submit_name"] = res.get("name")
        out["submit_strategy"] = res.get("strategy")
        out["url"] = page.url
    return out


async def _select(page: CDPPage, step: dict) -> dict:
    wanted = step["text"] or _coerce_value(step["value"])
    desc = _target_desc(step, text_as_match=False)
    desc["value"] = wanted
    res = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      const el = t.el;
      if (el.tagName !== 'SELECT') {
        return { ok: false, name: t.name, strategy: t.strategy,
                 reason: 'target is not a <select>: ' + t.kind };
      }
      const want = String(d.value == null ? '' : d.value);
      const low = want.toLowerCase();
      const before = el.options[el.selectedIndex] ? el.options[el.selectedIndex].text.trim() : '';
      const m = Array.from(el.options).find((o) => o.text.trim() === want)
        || Array.from(el.options).find((o) => o.text.trim().toLowerCase() === low)
        || Array.from(el.options).find((o) => o.value === want)
        || Array.from(el.options).find((o) => o.text.trim().toLowerCase().includes(low));
      if (!m) {
        return { ok: false, name: t.name, strategy: t.strategy,
                 reason: 'no option matches "' + want + '"',
                 options: Array.from(el.options).slice(0, 10).map((o) => o.text.trim()) };
      }
      el.value = m.value;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      const after = el.options[el.selectedIndex] ? el.options[el.selectedIndex].text.trim() : '';
      return { ok: true, name: t.name, strategy: t.strategy, before: before,
               after: after, value: m.value };
    """))
    if not res or not res.get("ok"):
        reason = _missing_target(res or {})
        if res and res.get("options"):
            reason += " — options: " + "; ".join(res["options"])
        raise ValueError(reason)
    return {"action": "select", "strategy": res.get("strategy"),
            "name": res.get("name"), "before": res.get("before"),
            "after": res.get("after"), "value": res.get("value"),
            "url": page.url}


async def _check(page: CDPPage, step: dict) -> dict:
    uncheck = str(step["text"] or "").strip().lower() in (
        "off", "false", "0", "no", "unchecked", "uncheck")
    desc = _target_desc(step, text_as_match=False)
    res = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      if (t.kind !== 'checkbox' && t.kind !== 'radio') {
        return { ok: false, name: t.name, strategy: t.strategy,
                 reason: 'target is not a checkbox or radio: ' + t.kind };
      }
      return { ok: true, name: t.name, strategy: t.strategy, kind: t.kind,
               checked: !!t.el.checked, x: t.x, y: t.y };
    """))
    if not res or not res.get("ok"):
        raise ValueError(_missing_target(res or {}))
    before = bool(res.get("checked"))
    want = not uncheck
    if before != want:
        await page.click_at(res["x"], res["y"])
    after = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      return { ok: true, checked: !!t.el.checked };
    """))
    return {"action": "check", "strategy": res.get("strategy"),
            "name": res.get("name"), "kind": res.get("kind"),
            "before": before, "after": bool(after.get("checked")),
            "changed": before != bool(after.get("checked")), "url": page.url}


async def _upload(page: CDPPage, step: dict) -> dict:
    paths = [p.strip().strip('"').strip("'")
             for p in str(step["text"]).replace("\n", ",").split(",") if p.strip()]
    missing = [p for p in paths if not os.path.isfile(os.path.expanduser(p))]
    if missing:
        raise ValueError(f"file(s) not found on this host: {', '.join(missing)}")
    paths = [os.path.expanduser(p) for p in paths]
    desc = _target_desc(step, text_as_match=False)
    check = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      if (t.kind !== 'file') {
        return { ok: false, name: t.name, strategy: t.strategy,
                 reason: 'target is not a file input: ' + t.kind };
      }
      return { ok: true, name: t.name, strategy: t.strategy, kind: t.kind };
    """))
    if not check or not check.get("ok"):
        raise ValueError(_missing_target(check or {}))
    expr = ("(() => {\n" + _JS_HELPERS + _JS_RESOLVE
            + "\nconst t = RESOLVE(" + json.dumps(desc) + ");\n"
            + "return t.ok ? t.el : null;\n})()")
    handle = await page.evaluate_handle(expr)
    if not handle:
        raise ValueError("file input disappeared before upload")
    attached = await page.set_file_input(paths, object_id=handle)
    if not attached:
        raise ValueError("CDP refused to set files on the input")
    after = await page.evaluate(_action_js(desc, r"""
      if (!t.ok) return STRIP(t);
      const el = t.el;
      return { ok: true, fileCount: el.files ? el.files.length : 0,
               fileNames: el.files ? Array.from(el.files).map((f) => f.name) : [] };
    """))
    return {"action": "upload", "strategy": check.get("strategy"),
            "name": check.get("name"), "files": after.get("fileNames") or [],
            "file_count": int(after.get("fileCount") or 0), "url": page.url}


async def _scroll(page: CDPPage, step: dict) -> dict:
    desc = _target_desc(step, text_as_match=False)
    if desc.get("ref") or desc.get("label") or desc.get("selector"):
        res = await page.evaluate(_action_js(desc, r"""
          if (!t.ok) return STRIP(t);
          return { ok: true, name: t.name, strategy: t.strategy, y: t.y,
                   scrollY: window.scrollY || window.pageYOffset || 0 };
        """))
        if not res or not res.get("ok"):
            raise ValueError(_missing_target(res or {}))
        return {"action": "scroll", "target": res.get("name"),
                "strategy": res.get("strategy"), "scrollY": res.get("scrollY"),
                "url": page.url}
    word = str(step["text"] or "").strip().lower()
    if word in ("top", "home"):
        await page.evaluate("window.scrollTo(0, 0)")
    elif word in ("bottom", "end"):
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    elif word.startswith("up"):
        px = _as_int(word.split(":")[-1] if ":" in word else 600, 600)
        await page.evaluate(f"window.scrollBy(0, {-abs(px)})")
    elif word.startswith("down") or word == "":
        px = _as_int(word.split(":")[-1] if ":" in word else 600, 600)
        await page.evaluate(f"window.scrollBy(0, {abs(px)})")
    else:
        raise ValueError(
            f"cannot parse scroll amount {step['text']!r}; use down, up, "
            "up:600, down:800, top or bottom")
    pos = await page.evaluate("({y: window.scrollY || 0, h: document.body.scrollHeight, vh: window.innerHeight})")
    return {"action": "scroll", "by": word or "down:600",
            "scrollY": (pos or {}).get("y"), "page_height": (pos or {}).get("h"),
            "viewport": (pos or {}).get("vh"), "url": page.url}


async def _read(page: CDPPage, step: dict, max_chars: int) -> dict:
    desc = _target_desc(step)
    if desc.get("ref") or desc.get("label") or desc.get("text") or desc.get("selector"):
        res = await page.evaluate(_action_js(desc, r"""
          if (!t.ok) return STRIP(t);
          const el = t.el;
          const v = el.isContentEditable ? (el.innerText || '')
                  : (typeof el.value === 'string' && (t.tag === 'input' || t.tag === 'textarea')
                     ? el.value : (el.innerText || el.textContent || ''));
          return { ok: true, text: v, name: t.name, strategy: t.strategy };
        """))
        if not res or not res.get("ok"):
            raise ValueError(_missing_target(res or {}))
        text = res.get("text") or ""
        sel = True
    else:
        text = await page.inner_text()
        res = {}
        sel = False
    total = len(text)
    return {"action": "read", "target": res.get("name") if sel else None,
            "strategy": res.get("strategy") if sel else "page",
            "text": text[:max_chars], "chars": total,
            "truncated": total > max_chars, "url": page.url}


async def _wait(page: CDPPage, step: dict, timeout: float) -> dict:
    selector = step["selector"]
    text = step["text"] or ""
    deadline = time.monotonic() + timeout
    if text.lower().startswith("url:"):
        want = text[4:].strip()
        while time.monotonic() < deadline:
            url = page.url
            if want in url:
                return {"action": "wait", "waited_for": f"url contains {want}",
                        "matched": True, "url": url}
            await asyncio.sleep(0.15)
        return {"action": "wait", "waited_for": f"url contains {want}",
                "matched": False, "url": page.url,
                "note": "timed out; the page did not navigate there"}
    if selector:
        gone = selector.startswith("!")
        sel = selector[1:].strip() if gone else selector
        while time.monotonic() < deadline:
            found = await page.query_selector(sel)
            if found != gone:
                return {"action": "wait",
                        "waited_for": ("selector gone: " if gone else "selector: ") + sel,
                        "matched": True, "url": page.url}
            await asyncio.sleep(0.15)
        return {"action": "wait",
                "waited_for": ("selector gone: " if gone else "selector: ") + sel,
                "matched": False, "url": page.url,
                "note": "timed out waiting for the selector"}
    if text:
        needle = json.dumps(text)
        while time.monotonic() < deadline:
            hit = await page.evaluate(
                "(() => { const b = document.body ? (document.body.innerText || '') : '';"
                f" return b.includes({needle}); }})()")
            if hit:
                return {"action": "wait", "waited_for": f"text present: {_q(text, 40)}",
                        "matched": True, "url": page.url}
            await asyncio.sleep(0.2)
        return {"action": "wait", "waited_for": f"text present: {_q(text, 40)}",
                "matched": False, "url": page.url,
                "note": "timed out; the text never appeared"}
    await page.wait_for_load_state(step["wait_state"], timeout=timeout)
    return {"action": "wait", "wait_state": step["wait_state"],
            "waited_for": step["wait_state"], "matched": True, "url": page.url}


# ── Per-action execution ───────────────────────────────────────────

async def _run_step(page: CDPPage, step: dict, *, timeout: float,
                    max_chars: int, full_page: bool, image_type: str,
                    quality: int | None, ctx: dict) -> dict:
    """Execute one action on *page*. Raises on failure."""
    action = step["action"]

    if action == "navigate":
        await _navigate(page, step["url"], step["wait_state"], timeout)
        return {"action": "navigate", "url": page.url,
                "requested_url": step["url"]}
    if step["url"] and action != "navigate":
        # every other action may navigate first (fresh page per call)
        await _navigate(page, step["url"], step["wait_state"], timeout)

    if action in ("snap", "aria"):
        return await _snap(page, step, ctx)
    if action == "click":
        return await _click(page, step)
    if action == "hover":
        return await _hover(page, step)
    if action == "type":
        return await _type(page, step)
    if action == "fill":
        return await _fill(page, step)
    if action == "select":
        return await _select(page, step)
    if action == "check":
        return await _check(page, step)
    if action == "upload":
        return await _upload(page, step)
    if action == "scroll":
        return await _scroll(page, step)
    if action in ("read", "text"):
        out = await _read(page, step, max_chars)
        out["action"] = action
        return out

    if action == "key":
        await page.press_key(step["key"])
        return {"action": "key", "key": step["key"], "url": page.url}

    if action == "evaluate":
        value = await page.evaluate(step["text"] or step["expression"])
        # Cap the payload: an expression can return an arbitrarily large
        # structure (unbounded read == memory-DoS class, same as the fetch
        # tier's streaming-cap problem). Oversized results come back as a
        # truncated string instead of the raw object.
        try:
            encoded = json.dumps(value, default=str)
        except (TypeError, ValueError):
            encoded = str(value)
        if len(encoded) > max_chars:
            return {"action": "evaluate", "result": encoded[:max_chars],
                    "result_chars": len(encoded), "truncated": True,
                    "url": page.url}
        return {"action": "evaluate", "result": value, "url": page.url}

    if action == "html":
        html = await page.document_html()
        total = len(html)
        return {"action": "html", "html": html[:max_chars], "html_chars": total,
                "truncated": total > max_chars, "url": page.url}

    if action == "screenshot":
        fmt = image_type if image_type in ("png", "jpeg") else "png"
        kwargs: dict[str, Any] = {"captureBeyondViewport": bool(full_page),
                                  "format": fmt}
        if fmt == "jpeg" and quality is not None:
            kwargs["quality"] = max(0, min(100, _as_int(quality, 80)))
        data = await page.screenshot(**kwargs)
        if not data:
            raise ValueError("no screenshot captured")
        fd, path = tempfile.mkstemp(prefix="browser_action_",
                                    suffix=f".{fmt}",
                                    dir=tempfile.gettempdir())
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return {"action": "screenshot", "path": path, "bytes": len(data),
                "image_type": fmt, "url": page.url}

    if action == "wait":
        return await _wait(page, step, timeout)

    raise ValueError(f"unknown action {action!r}")


async def _run_program(page: CDPPage, program: list[dict], *,
                       step_timeout: float, max_chars: int, full_page: bool,
                       image_type: str, quality: int | None,
                       ctx: dict | None = None) -> list[dict]:
    """Run the ordered program on one page; abort on the first failure."""
    results: list[dict] = []
    ctx = ctx or {}
    for index, step in enumerate(program):
        try:
            payload = await asyncio.wait_for(
                _run_step(page, step, timeout=step_timeout, max_chars=max_chars,
                          full_page=full_page, image_type=image_type,
                          quality=quality, ctx=ctx),
                timeout=step_timeout + 5.0)
        except asyncio.TimeoutError as e:
            raise _StepError(
                index,
                f"step {index} ({step['action']}) timed out after "
                f"{step_timeout:.0f}s",
                step["action"], results) from e
        except _StepError:
            raise
        except Exception as e:
            raise _StepError(
                index,
                f"step {index} ({step['action']}) failed: "
                f"{type(e).__name__}: {e}",
                step["action"], results) from e
        results.append(payload)
    return results


# ── Tool entry point ───────────────────────────────────────────────

async def browser_action(
    action: str = "",
    url: str = "",
    selector: str = "",
    ref: int | str | None = None,
    label: str = "",
    text: str = "",
    fields: dict | list | None = None,
    submit: str = "",
    key: str = "",
    expression: str = "",
    wait_state: str = "domcontentloaded",
    steps: list | None = None,
    session_id: str = "",
    timeout: float = DEFAULT_STEP_TIMEOUT,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_refs: int = DEFAULT_MAX_REFS,
    changed_only: bool = False,
    full_page: bool = True,
    image_type: str = "png",
    quality: int | None = None,
    depth: int = 5,
    value: Any = "",
    fill_and_submit: bool = False,
) -> dict:
    """Drive a real browser page through the local Helium CDP endpoint.

    Returns ``{"success": True, ...}`` or ``{"success": False, "error": ...}``
    — never raises.
    """
    # ── Build the program (single action, or an ordered multi-step one) ──
    if steps is not None:
        if not isinstance(steps, list):
            return {"success": False,
                    "error": "steps must be a list of action objects"}
        if not steps:
            return {"success": False, "error": "steps must not be empty"}
        if len(steps) > MAX_STEPS:
            return {"success": False,
                    "error": f"too many steps (max {MAX_STEPS})"}
        raw_steps = []
        for i, s in enumerate(steps):
            if not isinstance(s, dict):
                return {"success": False,
                        "error": f"steps[{i}] must be an object"}
            raw_steps.append(s)
    else:
        if not str(action or "").strip():
            return {"success": False,
                    "error": f"action is required — one of {', '.join(ACTIONS)} "
                              "(or pass steps[] for a multi-step flow)"}
        raw_steps = [{
            "action": action, "url": url, "selector": selector, "ref": ref,
            "label": label, "text": text, "fields": fields, "submit": submit,
            "key": key, "expression": expression, "wait_state": wait_state,
            "depth": depth, "max_refs": max_refs, "changed_only": changed_only,
            "value": value, "fill_and_submit": fill_and_submit,
        }]

    program: list[dict] = []
    for i, raw in enumerate(raw_steps):
        step = _normalize_step(raw)
        try:
            _validate_step(step, i)
        except ValueError as e:
            return {"success": False, "error": f"step {i}: {e}",
                    "step_index": i}
        program.append(step)

    # ── Budgets ──
    try:
        step_timeout = float(timeout)
    except (TypeError, ValueError):
        step_timeout = DEFAULT_STEP_TIMEOUT
    step_timeout = max(1.0, min(MAX_STEP_TIMEOUT, step_timeout))
    total_budget = min(MAX_TOTAL_SECONDS, step_timeout * len(program))
    max_chars = max(200, min(MAX_MAX_CHARS, _as_int(max_chars,
                                                     DEFAULT_MAX_CHARS)))

    # ── Acquire the page (same path as the existing browser tools) ──
    # A session_id reuses a persistent tab instead of opening a throwaway one.
    # Without a session_id the behaviour is byte-for-byte what it was before:
    # fresh tab, closed in the finally block below.
    own_page = True
    state_key = f"call:{uuid.uuid4().hex}"
    if str(session_id or "").strip():
        import session as session_mod
        page, _serr = await session_mod.get_page(str(session_id).strip())
        if page is None:
            return _serr or {"success": False,
                             "error": f"session {session_id!r} is not usable"}
        own_page = False
        state_key = f"sess:{str(session_id).strip()}"
        try:
            await page.evaluate("1+1")
        except Exception as e:  # noqa: BLE001
            return {"success": False,
                    "error": f"session {session_id!r} tab is not responding: "
                             f"{type(e).__name__}: {e}",
                    "fix": "Call browser_session(action='create') for a new session."}
    else:
        try:
            page = await _get_optimized_page(block_resources=False)
        except ConnectionError:
            return {"success": False,
                    "error": f"Helium CDP connection failed at {HELIUM_CDP} — "
                              f"is the browser running with --remote-debugging-port=9222?"}
        except Exception as e:
            return {"success": False,
                    "error": f"Helium CDP connection failed at {HELIUM_CDP}: "
                              f"{type(e).__name__}: {e}"}

    results: list[dict] = []
    title = ""
    error: dict | None = None
    # Input events (click/type/key/hover) are silently DROPPED on a background
    # tab; focus emulation makes the tab behave as focused. Cheap, once per call.
    try:
        await page.enable_focus_emulation()
    except Exception:
        pass
    try:
        results = await asyncio.wait_for(
            _run_program(page, program, step_timeout=step_timeout,
                         max_chars=max_chars, full_page=full_page,
                         image_type=image_type, quality=quality,
                         ctx={"state_key": state_key}),
            timeout=total_budget)
        try:
            title = await page.title()
        except Exception:
            title = ""
    except asyncio.TimeoutError:
        error = {"success": False,
                 "error": f"browser_action timed out after {total_budget:.0f}s"}
    except _StepError as e:
        error = {"success": False, "error": e.message, "step_index": e.index,
                 "action": e.action}
        if e.results:
            error["completed_steps"] = e.results
    except Exception as e:
        error = {"success": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        # A session tab outlives the call on purpose; a throwaway tab never does.
        if own_page:
            try:
                await page.close()
            except Exception:
                pass
            asyncio.ensure_future(_cleanup_orphan_tabs())

    if error:
        return error

    if len(results) == 1:
        return {"success": True, "title": title, **results[0]}
    return {"success": True, "title": title, "steps": results,
            "final": results[-1]}
