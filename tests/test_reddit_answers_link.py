"""The AI-answers link must never be a subreddit link.

Live evidence (2026-12-13): on
``/search/?q=why+does+my+wifi+keep+disconnecting`` the first three matches for
``a[href*="/answers/"]`` were ``/r/answers/comments/...``, ``/r/answers/`` and
``/r/answers/comments/...``. Following that link made the browser tab visibly
jump to the r/answers community and then poll 10-20 s for a streaming element
that can never appear there. The selector is now path-anchored and every
candidate goes through ``_is_answers_url``.
"""
from __future__ import annotations

import reddit


def test_subreddit_links_are_rejected():
    assert not reddit._is_answers_url("https://www.reddit.com/r/answers/")
    assert not reddit._is_answers_url(
        "https://www.reddit.com/r/answers/comments/1yhs0s7/any_idea_what_else/")
    assert not reddit._is_answers_url(
        "https://www.reddit.com/r/answers/comments/1yhs0s7/x/?sort=top")


def test_real_answers_pages_are_accepted():
    assert reddit._is_answers_url("https://www.reddit.com/answers/abc123")
    assert reddit._is_answers_url("https://reddit.com/answers/abc123?q=wifi")
    assert reddit._is_answers_url("https://www.reddit.com/answers")


def test_other_hosts_are_rejected():
    assert not reddit._is_answers_url("https://evil.example/answers/abc")
    assert not reddit._is_answers_url("https://www.reddit.com.evil.example/answers/x")
    assert not reddit._is_answers_url("")
    assert not reddit._is_answers_url("not a url")


def test_selector_is_path_anchored():
    sel = reddit._ANSWERS_LINK_SELECTOR
    # Path-anchored attribute selectors, so /r/answers/... cannot match.
    assert 'a[href^="/answers/"]' in sel
    assert "/r/answers" not in sel
    assert "*=" not in sel.split(",")[0]
