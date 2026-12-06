"""Table rows without their <table> wrapper must not delete a page's links.

trafilatura's HTML serializer drops the `<table>` element and keeps its rows.
html-to-markdown answers a bare `<tr>` fragment with an EMPTY string (not an
error), and `extract_and_convert` then falls back to plain text. Measured on a
moli-rendered news.ycombinator.com: 4,071 chars and 0 links, against 11,619
chars and 151 links once the rows were wrapped. The tests pin the repair, and
pin that it does not touch a table that already has its wrapper.
"""

import md_convert


BARE_ROWS = (
    '<html><body>'
    '<tr><td>1.</td><td><a href="https://a.example/story">Story one</a></td>'
    '<td><a href="https://a.example/from?site=x">x.example</a></td></tr>'
    '<tr><td>2.</td><td><a href="https://b.example/two">Story two</a></td></tr>'
    '</body></html>'
)


def test_bare_rows_keep_their_links():
    md = md_convert.to_markdown(BARE_ROWS)
    assert "[Story one](https://a.example/story)" in md, md
    assert "[Story two](https://b.example/two)" in md, md
    assert md.count("](") >= 3


def test_bare_rows_no_longer_yield_empty_markdown():
    # The failure mode: "" and then a silent fall back to plain text.
    assert md_convert.to_markdown(BARE_ROWS or "") != ""


def test_rows_inside_a_table_are_left_alone():
    html = ('<table><tr><td><a href="https://a.example/x">x</a></td></tr>'
            '</table><p>tail text</p>')
    wrapped = md_convert.wrap_bare_rows(html)
    assert wrapped == html
    assert md_convert.to_markdown(html).count("](") == 1


def test_wrap_bare_rows_is_idempotent():
    once = md_convert.wrap_bare_rows(BARE_ROWS)
    assert md_convert.wrap_bare_rows(once) == once


def test_wrap_bare_rows_ignores_pages_without_rows():
    html = "<p>just prose with no table</p>"
    assert md_convert.wrap_bare_rows(html) == html


def test_void_anchors_do_not_become_empty_links():
    # HN's vote arrows are self-closing anchors with no text: `[](...)` noise.
    html = ('<p>hi</p><a href="https://n.example/vote?id=1"/>'
            '<p><a href="https://a.example/x">real</a></p>')
    md = md_convert.to_markdown(html)
    assert "[](" not in md, md
    assert "[real](https://a.example/x)" in md
