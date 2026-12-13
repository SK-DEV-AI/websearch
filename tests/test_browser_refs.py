"""Offline tests for ref-based browser addressing (no browser, no network).

Covers the parts of the design that can be wrong without anyone noticing:

* the snapshot line format (password never leaks its value, states are shown),
* the snapshot caps: max_refs AND the char budget, with a mandatory
  "... N more" line whenever anything is hidden,
* the changed_only diff (added / removed / changed, by stable ref),
* step normalization + validation (fields as object or list, ref parsing),
* the JS builders (resolver order, ref stamping, no password value in the
  payload) — asserted as string invariants, not executed.
"""

import json

import cdp_actions as A


# ── Snapshot formatting ────────────────────────────────────────────

def _node(**kw):
    base = {"ref": "1", "role": "link", "kind": "link", "name": "Home",
            "tag": "a", "inView": True}
    base.update(kw)
    return base


def _raw(nodes, url="https://example.com/", title="Example", forms=None):
    return {"url": url, "title": title, "nodes": nodes,
            "totalActionable": len(nodes), "rendered": len(nodes),
            "invisible": 0, "offscreen": 0, "forms": forms or []}


def test_node_password_never_prints_value():
    line = A.format_node(_node(kind="password", role="password", name="Password",
                               value="hunter2", passwordLen=7))
    assert "hunter2" not in line
    assert "(password, 7 chars)" in line
    empty = A.format_node(_node(kind="password", role="password", name="Pin",
                                value="", passwordLen=0))
    assert "(password, empty)" in empty


def test_node_states_and_values():
    assert A.format_node(_node(kind="checkbox", role="checkbox",
                               name="I agree", checked=True)).endswith("(checked)")
    assert A.format_node(_node(kind="checkbox", role="checkbox",
                               name="I agree", checked=False)).endswith("(unchecked)")
    sel = A.format_node(_node(kind="select", role="select", name="Country",
                              value="United Kingdom",
                              options=["United Kingdom", "India", "France"]))
    assert '"Country" = "United Kingdom"' in sel
    assert "[United Kingdom | India | France]" in sel
    many = A.format_node(_node(kind="select", role="select", name="Country",
                               value="India", options=[str(i) for i in range(40)]))
    assert "[40 options]" in many
    file_line = A.format_node(_node(kind="file", role="file", name="Upload ID",
                                    fileCount=0))
    assert "(no file)" in file_line
    txt = A.format_node(_node(kind="textbox", role="textbox", name="Cover letter",
                              value="", placeholder="Tell us about yourself"))
    assert "(empty)" in txt and 'placeholder="Tell us about yourself"' in txt
    assert A._q('say "hi"', 40) == "say 'hi'"


def test_snapshot_header_and_form_grouping():
    nodes = [
        _node(ref="1", kind="searchbox", role="searchbox", name="Search",
              value="", formIdx=0),
        _node(ref="2", kind="button", role="button", name="Go", formIdx=0),
    ]
    text, meta = A.format_snapshot(_raw(nodes, forms=["search"]))
    assert text.startswith("url: https://example.com/")
    assert "title: Example" in text
    assert 'form[0] "search" (2 fields)' in text
    assert "[1] searchbox \"Search\" (empty)" in text
    assert meta["shown"] == 2


def test_snapshot_always_reports_hidden_nodes():
    nodes = [_node(ref=str(i), name=f"Link {i}") for i in range(1, 11)]
    text, meta = A.format_snapshot(_raw(nodes), max_refs=4)
    assert meta["shown"] == 4
    assert "... 6 more" in text
    assert "max_refs=4" in text
    # never silently truncate
    assert meta["hidden"] == 6


def test_snapshot_char_budget_bounds_a_dense_viewport():
    # 60 nodes with long names: max_refs alone would emit ~3 KB.
    nodes = [_node(ref=str(i), name="A very long navigational link name " * 2)
             for i in range(1, 61)]
    text, meta = A.format_snapshot(_raw(nodes), max_refs=A.DEFAULT_MAX_REFS)
    assert meta["chars"] <= A.SNAP_CHAR_BUDGET
    assert "... " in text and "more" in text
    assert "max_refs=450" in text  # the budget-scale hint


def test_snapshot_offscreen_not_listed_but_counted():
    nodes = [_node(ref="1", name="Visible"), _node(ref="2", name="Below", inView=False)]
    text, meta = A.format_snapshot(_raw(nodes))
    assert "[2]" not in text
    assert "1 outside the viewport" in text


def test_snapshot_no_truncation_line_when_complete():
    text, _ = A.format_snapshot(_raw([_node(ref="1", name="Only")]))
    assert "more (" not in text


# ── changed_only diff ──────────────────────────────────────────────

def test_diff_new_removed_changed():
    prev = {"1": "[1] link \"A\"", "2": "[2] link \"B\"", "3": "[3] link \"C\""}
    cur = {"1": "[1] link \"A\"", "3": "[3] link \"C!\""}  # 2 gone, 4 new, 3 changed
    cur["4"] = "[4] button \"Go\""
    lines, summary = A.diff_snapshots(prev, cur)
    assert summary == "+1 -1 ~1"
    assert any(line.startswith("+ [4]") for line in lines)
    assert any(line.startswith("- [2]") for line in lines)
    assert any(line.startswith("~ [3]") for line in lines)


def test_diff_stable_refs_means_no_noise():
    same = {"7": "[7] link \"Same\""}
    lines, summary = A.diff_snapshots(same, dict(same))
    assert lines == [] and summary == "+0 -0 ~0"


# ── Step normalization + validation ───────────────────────────────

def test_fields_accept_object_and_list():
    obj = A._normalize_step({"action": "fill", "fields": {"Name": "x"}})
    assert obj["fields"] == {"Name": "x"}
    as_list = A._normalize_step({"action": "fill", "fields": [
        {"label": "Name", "value": "x"},
        {"ref": 5, "value": "y"},
        {"selector": "#z", "value": "z"},
    ]})
    assert as_list["fields"] == {"Name": "x", "5": "y", "#z": "z"}


def test_ref_and_max_refs_normalization():
    assert A._normalize_step({"action": "click", "ref": "12"})["ref"] == 12
    assert A._normalize_step({"action": "click", "ref": ""})["ref"] is None
    assert A._normalize_step({"action": "snap", "max_refs": 99999})["max_refs"] == A.MAX_MAX_REFS
    assert A._normalize_step({"action": "snap", "max_refs": 0})["max_refs"] == 1


def test_validation_requires_per_action_params():
    def bad(step):
        try:
            A._validate_step(A._normalize_step(step), 0)
        except ValueError as e:
            return str(e)
        return ""

    assert "unknown action" in bad({"action": "nope"})
    assert "requires one of ref, label, text, selector" in bad({"action": "click"})
    assert "requires fields" in bad({"action": "fill"})
    assert "option text" in bad({"action": "select", "ref": 1})
    assert "local file path" in bad({"action": "upload", "ref": 1})
    assert "scroll requires" in bad({"action": "scroll"})
    assert "requires text" in bad({"action": "type"})
    # a valid click by ref passes
    A._validate_step(A._normalize_step({"action": "click", "ref": 3}), 0)


def test_target_descriptor_precedence_fields():
    step = A._normalize_step({"action": "click", "ref": 4, "label": "L",
                              "text": "T", "selector": "#s"})
    desc = A._target_desc(step)
    assert desc["ref"] == 4 and desc["label"] == "L"
    assert desc["text"] == "T" and desc["selector"] == "#s"
    # text is a payload for type, never a matcher
    assert "text" not in A._target_desc(step, text_as_match=False)


def test_missing_target_lists_candidates():
    msg = A._missing_target({"reason": "target not found (tried label): Search",
                             "candidates": ['link "Search"', 'button "Find"']})
    assert "closest" in msg and 'link "Search"' in msg
    assert "no similar names" in A._missing_target({"reason": "nothing"})


def test_field_key_mapping():
    assert A._field_desc("7")["ref"] == "7"
    assert A._field_desc("ref:12")["ref"] == "12"
    assert A._field_desc("label:Customer name")["label"] == "Customer name"
    assert A._field_desc("#password")["selector"] == "#password"
    assert A._field_desc("Customer name")["label"] == "Customer name"


def test_coerce_value():
    assert A._coerce_value(True) == "true"
    assert A._coerce_value(False) == "false"
    assert A._coerce_value(None) == ""
    assert A._coerce_value(42) == "42"


# ── JS builders (string invariants) ───────────────────────────────

def test_snapshot_js_stamps_and_clears_refs():
    js = A.SNAP_JS
    assert 'data-jcode-ref' in js
    assert 'removeAttribute(\'data-jcode-ref\')' in js
    assert "__jcodeSeq" in js
    # password: length only, never the value
    assert "node.passwordLen" in js
    assert "kind === 'password') node.passwordLen" in js


def test_resolver_strategy_order_is_documented_in_js():
    js = A._JS_RESOLVE
    # ref first, then label, then text, then selector
    i_ref = js.index("if (d.ref !== undefined")
    i_label = js.index("if (!el && d.label)")
    i_text = js.index("if (!el && d.text)")
    i_sel = js.index("if (!el && d.selector)")
    assert i_ref < i_label < i_text < i_sel
    # a stale ref returns immediately instead of falling through
    reason_idx = js.index("no longer exists")
    assert reason_idx < i_label
    assert "re-run snap" in js


def test_action_js_embeds_descriptor_and_strips_element():
    expr = A._action_js({"ref": 9, "scroll": True}, "return STRIP(t);")
    assert '"ref": 9' in expr
    assert "const RESOLVE" in expr
    assert "STRIP" in expr and "k !== 'el'" in expr
    # it is an IIFE, so cdp_client.evaluate must not wrap it again
    assert expr.startswith("(() => {")
    assert not __import__("cdp_client").CDPPage._is_function_def(expr)


def test_json_descriptor_is_valid_js_literal():
    desc = {"label": 'He said "hi"', "scroll": True}
    expr = A._action_js(desc, "return STRIP(t);")
    line = [ln for ln in expr.splitlines() if ln.startswith("const d =")][0]
    blob = line[len("const d = "):].rstrip(";")
    assert json.loads(blob) == desc
