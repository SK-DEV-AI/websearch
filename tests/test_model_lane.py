"""Tests for the in-tool model lane: which name is used, and whether it lies.

The lane used to hardcode `reflection/beam:free`. When that name was retired the
gateway answered 403 on every request while doctor still reported the lane live,
because "configured" was the only thing it checked. These tests pin the three
things that fix it: a free failover list, rotation when a name is gone, and a
reachability probe that reports what actually answered.

No test here makes a network call: the rotation tests drive `_ask_one` with a
fake httpx client, and the probe tests monkeypatch the module's cache.
"""

import asyncio
import json

import pytest

import distill


# ── the failover list ────────────────────────────────────────────

def test_default_model_is_free():
    assert distill.DEFAULT_MODEL.endswith(":free")
    assert distill.DEFAULT_MODEL == distill.FAILOVER[0]


def test_every_failover_name_is_free():
    for name in distill.FAILOVER:
        assert name.endswith(":free"), name


def test_pinned_model_is_tried_first(monkeypatch):
    monkeypatch.setenv("DISTILL_MODEL", "vendor/pinned:free")
    monkeypatch.delenv("DISTILL_MODEL_FALLBACKS", raising=False)
    names = distill.models()
    assert names[0] == "vendor/pinned:free"
    assert distill.DEFAULT_MODEL in names
    assert len(names) == len(set(names))


def test_env_fallbacks_come_before_the_builtin_list(monkeypatch):
    monkeypatch.setenv("DISTILL_MODEL", "vendor/pinned:free")
    monkeypatch.setenv("DISTILL_MODEL_FALLBACKS", "vendor/second:free, vendor/third:free")
    names = distill.models()
    assert names[:3] == ["vendor/pinned:free", "vendor/second:free",
                         "vendor/third:free"]
    assert names.index("vendor/second:free") < names.index(distill.FAILOVER[0])


def test_no_duplicates_when_env_repeats_the_default(monkeypatch):
    monkeypatch.setenv("DISTILL_MODEL", distill.DEFAULT_MODEL)
    monkeypatch.setenv("DISTILL_MODEL_FALLBACKS", distill.DEFAULT_MODEL)
    assert distill.models().count(distill.DEFAULT_MODEL) == 1


def test_resolve_carries_the_whole_list(monkeypatch):
    monkeypatch.setenv("DISTILL_API_KEY", "test-key")
    monkeypatch.delenv("DISTILL_MODEL", raising=False)
    cfg = distill.resolve()
    assert cfg["ok"]
    assert cfg["models"][0] == cfg["model"]
    assert len(cfg["models"]) == len(distill.FAILOVER)


# ── "the name is gone" is not "the request is wrong" ────────────

@pytest.mark.parametrize("status,body,gone", [
    (403, "The free Beam 1.0 tier has ended.", True),
    (404, "not here", True),
    (400, '{"error":{"message":"model not found"}}', True),
    (400, '{"error":{"message":"unknown model: foo"}}', True),
    (400, "invalid temperature", False),
    (429, "slow down", False),
    (500, "boom", False),
])
def test_model_unavailable_only_fires_on_the_name(status, body, gone):
    assert distill.model_unavailable(status, body) is gone


# ── rotation inside _ask_one ────────────────────────────────────

class _Resp:
    def __init__(self, status, payload, text=None):
        self.status_code = status
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        return self._payload


class _Client:
    def __init__(self, responses):
        self.responses = list(responses)
        self.models = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None, headers=None):
        self.models.append(json["model"])
        return self.responses.pop(0)


def _ok(text):
    return _Resp(200, {"choices": [{"message": {"content": text},
                                    "finish_reason": "stop"}]})


def _drive(monkeypatch, responses, models):
    client = _Client(responses)
    monkeypatch.setattr(distill.httpx, "AsyncClient", lambda **kw: client)
    cfg = {"provider": "local", "base_url": "http://x/v1",
           "model": models[0], "models": list(models), "api_key": "k"}
    out = asyncio.run(distill._ask_one("text " * 900, "q?", cfg))
    return out, client, cfg


def test_a_retired_name_is_replaced_by_the_next(monkeypatch):
    (text, err, _), client, cfg = _drive(
        monkeypatch,
        [_Resp(403, {"error": {"message": "The free Beam 1.0 tier has ended."}}),
         _ok("summary")],
        ["reflection/beam:free", "reflection/beam-contributor:free"])
    assert text == "summary" and not err
    assert client.models == ["reflection/beam:free",
                             "reflection/beam-contributor:free"]
    # The caller reports the model that ANSWERED, not the one it asked for.
    assert cfg["model"] == "reflection/beam-contributor:free"


def test_a_bad_request_does_not_burn_the_whole_list(monkeypatch):
    # A 400 first costs one retry without `tool_choice` (the gateway may reject
    # the field), so the same name is tried twice - but the list is NOT walked,
    # because an invalid request is not a retired name.
    (text, err, _), client, _ = _drive(
        monkeypatch, [_Resp(400, {"error": {"message": "invalid temperature"}},
                            text="invalid temperature")] * 2,
        ["a:free", "b:free", "c:free"])
    assert not text and "HTTP 400" in err
    assert client.models == ["a:free", "a:free"]


def test_every_name_gone_reports_the_last_error(monkeypatch):
    responses = [_Resp(403, {"error": {"message": "has ended"}}),
                 _Resp(403, {"error": {"message": "has ended"}}),
                 _Resp(403, {"error": {"message": "has ended"}})]
    (text, err, _), client, _ = _drive(
        monkeypatch, responses, ["a:free", "b:free", "c:free"])
    assert not text
    assert client.models == ["a:free", "b:free", "c:free"]
    assert "403" in err


# ── the reachability probe ──────────────────────────────────────

def test_probe_reports_the_model_that_answered(monkeypatch):
    client = _Client([_Resp(403, {"error": {"message": "has ended"}}),
                      _ok("ok")])
    monkeypatch.setattr(distill.httpx, "AsyncClient", lambda **kw: client)
    monkeypatch.setenv("DISTILL_API_KEY", "test-key")
    monkeypatch.delenv("DISTILL_MODEL", raising=False)
    monkeypatch.setattr(distill, "_HEALTH", {})
    r = asyncio.run(distill.reachable(force=True))
    assert r["ok"] is True
    assert r["model"] == distill.FAILOVER[1]
    assert r["checked"] is True


def test_probe_is_cached(monkeypatch):
    client = _Client([_ok("ok")])
    monkeypatch.setattr(distill.httpx, "AsyncClient", lambda **kw: client)
    monkeypatch.setenv("DISTILL_API_KEY", "test-key")
    monkeypatch.setattr(distill, "_HEALTH", {})
    first = asyncio.run(distill.reachable(force=True))
    second = asyncio.run(distill.reachable())
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["ok"] is True


def test_probe_says_why_when_nothing_answers(monkeypatch):
    client = _Client([_Resp(403, {"error": {"message": "has ended"}})]
                     * len(distill.FAILOVER))
    monkeypatch.setattr(distill.httpx, "AsyncClient", lambda **kw: client)
    monkeypatch.setenv("DISTILL_API_KEY", "test-key")
    monkeypatch.setattr(distill, "_HEALTH", {})
    r = asyncio.run(distill.reachable(force=True))
    assert r["ok"] is False
    assert r["checked"] is True
    assert "403" in r["error"]


def test_probe_without_a_key_does_not_claim_a_lane(monkeypatch):
    monkeypatch.delenv("DISTILL_API_KEY", raising=False)
    monkeypatch.setattr(distill, "_config_key", lambda: "")
    monkeypatch.setattr(distill, "_HEALTH", {})
    r = asyncio.run(distill.reachable(force=True))
    assert r["ok"] is False
    assert r["checked"] is False
    assert "key" in r["error"].lower()
