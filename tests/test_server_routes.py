"""Response-shape characterization of every HTTP route.

One table pins, for each route (including the error branches that have
distinct behavior), the status code and the top-level JSON keys. The handler
used to be one long ``if`` chain per method; this is the net that let it be
split into per-route methods without changing what callers see.

Run:  pytest -q tests/test_server_routes.py
"""
import json
import re

import pytest

from engine import db, server
from engine.engram import upsert
from engine.letters import write_letter
from engine.remember import remember
from engine.social import init_social, set_mood, upsert_fan

ERR = ["error", "ok"]

# path -> (status, sorted top-level keys) or "html"
GET_SHAPES = {
    "/": "html",
    "/ui": "html",
    "/health": (200, ["db_exists", "db_path", "embed_device", "embed_dim",
                      "embed_mode", "llm_enabled", "ok", "reranker_enabled",
                      "reranker_mode", "service"]),
    "/metrics": (200, ["avg_results_per_recall", "embed_dim", "embed_mode",
                       "forgets", "last_forget_purged", "memories_total", "ok",
                       "recalls_served", "remember_merges", "remembers",
                       "uptime_seconds"]),
    "/recall?q=shape&k=3&update=false": (200, ["count", "ok", "query", "results",
                                              "updated"]),
    "/recall?q=shape&k=x": (400, ERR),
    "/recall": (400, ERR),
    "/recent?k=5": (200, ["count", "ok", "results"]),
    "/recent?k=x": (400, ERR),
    "/letters?n=3": (200, ["count", "letters", "ok"]),
    "/letters?n=x": (200, ["count", "letters", "ok"]),          # falls back to 3
    "/engram/lookup?q=shape": (200, ["count", "engrams", "ok", "query"]),
    "/engram/lookup?q=": (400, ERR),
    "/engrams?n=10": (200, ["count", "engrams", "ok"]),
    "/engrams?n=x": (200, ["count", "engrams", "ok"]),          # falls back to 10
    "/bootstrap?max_chars=3000": (200, ["ok", "pack", "stats"]),
    "/search?q=shape": (200, ["count", "ok", "query", "results"]),
    "/search?q=": (400, ERR),
    "/sessions/active": (200, ["count", "ok", "sessions"]),
    "/social/fan?platform=bilibili&uid=1": (200, ["fan", "found", "ok"]),
    "/social/fan": (400, ERR),
    "/social/fans?limit=5": (200, ["count", "fans", "ok"]),
    "/social/mood?limit=5": (200, ["current", "events", "ok"]),
    "/nope": (404, ERR),
}

# [(path, payload), (status, sorted top-level keys)]
POST_SHAPES = [
    [("/remember", {"topic": "t", "summary": "another shape summary"}),
     (200, ["action", "id", "ok", "topic"])],
    [("/remember", {"topic": "t"}), (400, ERR)],
    [("/remember", {"topic": "t", "summary": "k", "kind": "bad"}), (400, ERR)],
    [("/engram/upsert", {"concept": "c2", "state_summary": "s"}),
     (200, ["action", "concept", "ok"])],
    [("/engram/upsert", {"concept": "c3"}), (400, ERR)],
    [("/letter/write", {"body": "letter via http"}), (200, ["day", "id", "ok"])],
    [("/letter/write", {"body": ""}), (400, ERR)],
    [("/letter/write", {"body": "x" * 501}), (400, ERR)],
    [("/forget", {"purge": False}), (200, ["decayed", "kept", "ok", "purged", "total"])],
    [("/forget", {"threshold": "abc"}), (400, ERR)],
    [("/session/register", {"session_id": "s2", "task": "t2"}),
     (200, ["ok", "session_id", "task"])],
    [("/session/register", {"session_id": "s2"}), (400, ERR)],
    [("/session/heartbeat", {"session_id": "s2", "progress": "p"}),
     (200, ["ok", "session_id"])],
    [("/session/heartbeat", {"session_id": "ghost"}), (404, ERR)],
    [("/session/finish", {"session_id": "s2", "result": "r"}),
     (200, ["ok", "session_id", "status"])],
    [("/session/finish", {"session_id": "ghost"}), (404, ERR)],
    [("/social/fan", {"platform": "bilibili", "uid": "2", "favor": 10}),
     (200, ["fan", "ok"])],
    [("/social/fan", {"platform": "bilibili"}), (400, ERR)],
    [("/social/fan", {"platform": "bilibili", "uid": "2", "favor": "ten"}), (400, ERR)],
    [("/social/fan", {"platform": "bilibili", "uid": "3", "favor_delta": "x"}), (400, ERR)],
    [("/social/mood", {"label": "happy", "valence": 5}), (200, ["mood", "ok"])],
    [("/social/mood", {"label": ""}), (400, ERR)],
    [("/social/mood", {"label": "happy", "arousal": "high"}), (400, ERR)],
    [("/nope", {"a": 1}), (404, ERR)],
]


@pytest.fixture()
def seeded_http(http_server):
    remember("t", "shape probe summary")
    write_letter("shape letter")
    upsert("shape concept", "shape state")
    init_social()
    upsert_fan("bilibili", "1", nickname="n")
    set_mood("calm")
    db.register_session("s1", "task")
    return http_server


def test_get_route_shapes(seeded_http):
    for path, expected in GET_SHAPES.items():
        status, headers, body = seeded_http(path)
        if expected == "html":
            assert status == 200 and headers["Content-Type"].startswith("text/html"), path
            assert b"Agent Memory Engine" in body
            continue
        assert (status, sorted(json.loads(body).keys())) == expected, path


def test_post_route_shapes(seeded_http):
    for (path, payload), expected in POST_SHAPES:
        status, body = seeded_http.json(path, "POST", payload)
        assert (status, sorted(body.keys())) == expected, (path, payload)


def test_module_docstring_and_banner_list_every_route():
    """The endpoint list in the module docstring and the startup banner must
    not drift behind the handler (both once stopped at /forget while the
    handler grew to 22 routes)."""
    doc = server.__doc__
    for routes in (server.Handler.GET_ROUTES, server.Handler.POST_ROUTES):
        for route in routes:
            assert re.search(r"(GET|POST)\s+" + re.escape(route) + r"\b", doc), route
    banner = {(m, p) for m, p, _d in server.BANNER_ENDPOINTS}
    served = ({("GET", p) for p in server.Handler.GET_ROUTES}
              | {("POST", p) for p in server.Handler.POST_ROUTES})
    assert served == banner, served ^ banner
