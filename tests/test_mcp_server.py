"""Tests for the MCP server's IDE-facing result formatting.

The recall tool condenses engine results into a string for the IDE. The
classic trap this guards against: hybrid recall yields BM25-only candidates
with ``distance=None`` (no vector match), and a naive ``1 - distance`` does
``1 - None`` -> ``TypeError: int - NoneType``, breaking every recall that
returned a BM25-only hit. These are pure-function tests (no DB / model / HTTP).

Run:  pytest -q tests/test_mcp_server.py
"""
import io
import json
import urllib.error

import pytest

# The mcp package is an optional extra (pyproject: [project.optional-dependencies].mcp).
# Skip the whole module when it isn't installed (e.g. CI only installs ".[dev]");
# _format_recall itself is a pure function, but importing engine.mcp_server pulls
# in FastMCP at module level.
pytest.importorskip(
    "mcp", reason="mcp extra not installed (pip install '.[mcp]')"
)

from engine import mcp_server
from engine.mcp_server import _format_recall


def test_format_recall_empty():
    assert _format_recall([]) == "(no relevant memories found)"


def test_format_recall_bm25_only_distance_none():
    """Regression: a BM25-only candidate has distance=None. Must NOT crash.

    Before the fix, ``1 - m.get("distance", 0)`` evaluated to ``1 - None``
    (the default 0 is ignored because the key *exists* with value None),
    raising TypeError and killing the whole recall tool.
    """
    results = [
        {"topic": "vector hit", "summary": "v", "distance": 0.3},
        {"topic": "bm25 only", "summary": "b", "distance": None, "rrf": 0.55},
    ]
    out = _format_recall(results)
    assert "vector hit" in out
    assert "bm25 only" in out
    assert "rrf=0.55" in out          # BM25-only relevance surfaces via rrf


def test_format_recall_distance_none_without_rel_field():
    """Defensive: distance=None and no rerank/rrf falls back to sim=0.0."""
    out = _format_recall([{"topic": "x", "summary": "y", "distance": None}])
    assert "x" in out
    assert "sim=0.00" in out


def test_format_recall_rerank_branch_with_none_distance():
    """A reranked result can also carry distance=None; rerank still wins."""
    out = _format_recall([{"topic": "t", "summary": "s", "rerank": 0.91, "distance": None}])
    assert "rerank=0.91" in out


def test_format_recall_vector_hit_uses_sim():
    out = _format_recall([{"topic": "t", "summary": "s", "distance": 0.25}])
    assert "sim=0.75" in out          # 1 - 0.25


# --- social tools (formatting via monkeypatched HTTP layer) ---------------


def test_social_get_fan_formats_card(monkeypatch):
    monkeypatch.setattr(mcp_server, "_get", lambda path, params=None: {
        "fan": {"nickname": "墨迹一号", "relation": "friend", "favor": 95,
                "impressions": "第一天打卡\n连投三硬币", "traits": "爱用🐶"}
    })
    out = mcp_server.social_get_fan("bilibili", "10086")
    assert "friend" in out and "95/100" in out
    assert "墨迹一号" in out and "连投三硬币" in out


def test_social_get_fan_missing(monkeypatch):
    monkeypatch.setattr(mcp_server, "_get", lambda path, params=None: {"fan": None})
    out = mcp_server.social_get_fan("bilibili", "ghost")
    assert "no card yet" in out


def test_social_update_fan_omits_defaults(monkeypatch):
    seen = {}

    def fake_post(path, payload):
        seen.update(payload)
        return {"fan": {"relation": "fan", "favor": 55}}

    monkeypatch.setattr(mcp_server, "_post", fake_post)
    out = mcp_server.social_update_fan("bilibili", "9",
                                       favor_delta=5, impression="好人")
    assert seen["favor_delta"] == 5 and seen["impression"] == "好人"
    assert "favor" not in seen and "nickname" not in seen, "defaults must not leak"
    assert "relation=fan" in out


def test_social_mood_read_and_set(monkeypatch):
    monkeypatch.setattr(mcp_server, "_get", lambda path, params=None: {
        "current": {"label": "炸毛", "valence": -40, "arousal": 80,
                    "updated_at": "2026-10-25T20:00:00"},
        "events": [{"ts": "2026-10-25T20:00:00", "label": "炸毛",
                    "reason": "被比较"}],
    })
    out = mcp_server.social_mood()
    assert "炸毛" in out and "被比较" in out

    posted = {}

    def fake_post(path, payload):
        posted.update(payload)
        return {"mood": {"label": payload["label"], "valence": 10, "arousal": 20}}

    monkeypatch.setattr(mcp_server, "_post", fake_post)
    out = mcp_server.social_mood(label="开心", valence=10, arousal=20, reason="涨粉")
    assert posted["label"] == "开心" and "mood set" in out


def test_social_update_fan_omits_blacklist_unless_set(monkeypatch):
    """Regression: the tool always sent ``blacklist=False``, and the server
    reads an explicit False as "unblock" - so every ordinary update (favor,
    impression, ...) silently lifted a block, the opposite of the docstring.
    """
    seen = {}

    def fake_post(path, payload):
        seen.clear()
        seen.update(payload)
        return {"fan": {"relation": "fan", "favor": 55}}

    monkeypatch.setattr(mcp_server, "_post", fake_post)
    mcp_server.social_update_fan("bilibili", "9", favor_delta=5)
    assert "blacklist" not in seen                     # omit = leave as-is
    mcp_server.social_update_fan("bilibili", "9", blacklist=True)
    assert seen["blacklist"] is True
    mcp_server.social_update_fan("bilibili", "9", blacklist=False)
    assert seen["blacklist"] is False                  # explicit unblock


def test_social_update_fan_schema_keeps_blacklist_optional():
    """The advertised tool schema must let the model omit ``blacklist`` and
    still accept true/false."""
    tools = {t.name: t for t in _list_tools()}
    schema = tools["social_update_fan"].inputSchema
    assert "blacklist" in schema["properties"]
    assert "blacklist" not in schema.get("required", [])
    prop = schema["properties"]["blacklist"]
    types = prop.get("type") or [a.get("type") for a in prop.get("anyOf", [])]
    assert "boolean" in types and "null" in types


# --- behavior hints ----------------------------------------------------------

READ_ONLY_TOOLS = {"letter_read", "active_sessions", "recent", "social_get_fan"}
DESTRUCTIVE_TOOLS = {"engram_upsert"}


def _list_tools():
    import asyncio

    return asyncio.run(mcp_server.mcp.list_tools())


def test_every_tool_advertises_explicit_hints():
    """All four MCP behavior hints are set on every tool. Left unspecified,
    the protocol defaults destructiveHint to true, which would make every
    write look destructive to clients that gate on the hint."""
    tools = _list_tools()
    assert {t.name for t in tools} == set(READ_ONLY_TOOLS) | {
        "recall", "remember", "letter_write", "engram_upsert", "engram_lookup",
        "bootstrap", "register_session", "heartbeat", "finish_session",
        "social_update_fan", "social_mood"}
    for t in tools:
        a = t.annotations
        assert a is not None, t.name
        assert a.openWorldHint is False, t.name          # local engine only
        assert a.readOnlyHint is (t.name in READ_ONLY_TOOLS), t.name
        assert a.destructiveHint is (t.name in DESTRUCTIVE_TOOLS), t.name
        assert isinstance(a.idempotentHint, bool), t.name


def test_read_only_tools_never_post():
    """A tool marked readOnlyHint must not have a POST in its body. (The
    reverse is not required: recall / engram_lookup / bootstrap only GET, yet
    are not read-only because the server updates state on those calls.)"""
    import inspect

    for t in _list_tools():
        if t.annotations.readOnlyHint:
            assert "_post(" not in inspect.getsource(getattr(mcp_server, t.name)), t.name


# --- transport: bearer token + honest error reporting ------------------------

class _FakeResponse:
    def __init__(self, body=b'{"ok": true}'):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture_requests(monkeypatch, reply=None):
    """Replace urlopen; record every Request, answer with ``reply``."""
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        return _FakeResponse(reply or b'{"ok": true}')

    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", fake_urlopen)
    return seen


def test_requests_carry_the_bearer_token_when_configured(monkeypatch):
    """Regression: with AME_API_TOKEN set on the HTTP server, every MCP tool
    failed with a disguised "server not reachable" because the proxy sent no
    Authorization header."""
    monkeypatch.setenv("AME_API_TOKEN", "shared-secret")
    seen = _capture_requests(monkeypatch)
    mcp_server._get("/recent", {"k": 1})
    mcp_server._post("/remember", {"topic": "t", "summary": "s"})
    assert [r.get_header("Authorization") for r in seen] == [
        "Bearer shared-secret", "Bearer shared-secret"]


def test_requests_send_no_authorization_without_a_token(monkeypatch):
    monkeypatch.delenv("AME_API_TOKEN", raising=False)
    seen = _capture_requests(monkeypatch)
    mcp_server._get("/recent")
    assert seen[0].get_header("Authorization") is None


def test_http_401_is_reported_as_an_auth_error(monkeypatch):
    monkeypatch.setenv("AME_API_TOKEN", "wrong")
    body = json.dumps({"ok": False, "error": "unauthorized"}).encode("utf-8")

    def raise_401(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                     io.BytesIO(body))

    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", raise_401)
    for out in (mcp_server.recall("q"), mcp_server.remember("t", "s")):
        assert "401" in out and "unauthorized" in out
        assert "AME_API_TOKEN" in out                # tells the user what to do
        assert "not reachable" not in out            # it WAS reachable


def test_http_403_mentions_read_only_mode(monkeypatch):
    def raise_403(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 403, "Forbidden", {},
            io.BytesIO(b'{"ok": false, "error": "server is in read-only mode"}'))

    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", raise_403)
    out = mcp_server.remember("t", "s")
    assert "403" in out and "read-only" in out


def test_connection_refused_is_reported_as_server_down(monkeypatch):
    def refuse(req, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", refuse)
    out = mcp_server.remember("t", "s")
    assert "not reachable" in out and "python -m engine.server" in out


def test_unexpected_error_is_not_disguised_as_server_down(monkeypatch):
    def boom(path, params=None):
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(mcp_server, "_get", boom)
    out = mcp_server.recall("q")
    assert "unexpectedly" in out and "ZeroDivisionError" in out
    assert "not reachable" not in out


def test_tools_reach_a_token_protected_server(monkeypatch):
    """End to end over real HTTP: proxy and server share the token -> tools
    work; the proxy has a different token -> the tool says 401, not 'down'."""
    import threading

    from engine import server

    monkeypatch.setenv("AME_API_TOKEN", "shared-secret")
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("AME_HTTP_URL",
                           f"http://127.0.0.1:{srv.server_address[1]}")
        out = mcp_server.remember("token e2e",
                                  "stored through a token-protected server")
        assert out.startswith("created memory #"), out
        found = mcp_server.recall("stored through a token-protected server")
        assert "token-protected server" in found

        # the proxy presents a different token than the server expects
        monkeypatch.setattr(mcp_server, "_auth_header",
                            lambda: {"Authorization": "Bearer a-different-token"})
        out = mcp_server.recall("stored through a token-protected server")
        assert "401" in out and "not reachable" not in out
    finally:
        srv.shutdown()
        srv.server_close()
