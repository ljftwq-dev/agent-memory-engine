"""``--read-only`` mode: the server must not change anything that is stored.

Before the fix, ``Handler.WRITE_PATHS`` missed ``/letter/write`` and
``/engram/upsert`` (both accepted writes in read-only mode), and two GET
endpoints wrote as a side effect: ``/engram/lookup`` bumped the directory's
hit counters, and so did ``/bootstrap`` through its proactive probe.

Run:  pytest -q tests/test_readonly.py
"""
import hashlib
import inspect
import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from engine import db, embed, server
from engine.bootstrap import build_pack
from engine.engram import list_top, lookup, upsert
from engine.letters import write_letter
from engine.remember import remember
from engine.social import init_social, set_mood, upsert_fan

TABLES = ("episodic", "session", "letters", "engram",
          "social_card", "mood_state", "mood_event")

GET_PATHS = [
    "/", "/health", "/metrics",
    "/recall?q=readonly+probe+summary&k=3&update=true",     # ask for the write
    "/recent?k=5", "/search?q=readonly", "/sessions/active",
    "/letters?n=3", "/engram/lookup?q=readonly+probe+concept&k=3", "/engrams?n=10",
    "/bootstrap?max_chars=3000",
    "/social/fan?platform=bilibili&uid=1", "/social/fans", "/social/mood",
]

# (path, payload) for every POST route; each must answer 403 in read-only mode.
# The /forget payload would purge everything if it went through.
POSTS = [
    ("/remember", {"topic": "t", "summary": "must not be stored in read-only mode"}),
    ("/engram/upsert", {"concept": "sneaky concept", "state_summary": "must not land"}),
    ("/letter/write", {"body": "must not be sealed"}),
    ("/forget", {"purge": True, "threshold": 0.99}),
    ("/session/register", {"session_id": "ro-new", "task": "nope"}),
    ("/session/heartbeat", {"session_id": "ro-active", "progress": "nope"}),
    ("/session/finish", {"session_id": "ro-active", "result": "nope"}),
    ("/social/fan", {"platform": "bilibili", "uid": "1", "favor": 1,
                     "blacklist": True, "impression": "nope"}),
    ("/social/mood", {"label": "grumpy", "valence": -50}),
]


def _request(url, method="GET", data=None):
    req = urllib.request.Request(url, method=method)
    if data is not None:
        req.data = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _fingerprint():
    """Digest of every stored row of every table (order-independent)."""
    h = hashlib.sha256()
    conn = db.get_conn()
    try:
        for t in TABLES:
            rows = sorted(repr(tuple(r)) for r in conn.execute(f"SELECT * FROM {t}"))
            h.update(f"{t}:{len(rows)}\n".encode())
            for r in rows:
                h.update(r.encode("utf-8"))
    finally:
        conn.close()
    return h.hexdigest()


def _hits():
    """concept -> hit counter for the whole directory."""
    return {e["concept"]: e["hits"] for e in list_top(n=500)}


def _seed():
    """One row in every table, through the public write APIs."""
    remember(topic="readonly probe", summary="readonly probe summary")
    write_letter("a sealed letter that read-only mode must keep")
    upsert("readonly probe concept", "directory entry for the read-only tests")
    init_social()
    upsert_fan("bilibili", "1", nickname="fan registered before read-only mode")
    set_mood("calm", valence=10)
    db.register_session("ro-active", "a session registered before read-only mode")


@pytest.fixture()
def read_only_server(monkeypatch):
    _seed()
    # force the lazy social init to run through the handler (the tables
    # already exist, so it must be a no-op)
    monkeypatch.setattr(server, "_social_ready", False)
    monkeypatch.setattr(server.Handler, "_READ_ONLY", True)
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_every_post_route_is_listed_as_a_write_path():
    """Completeness guard: whatever do_POST handles must be refused in
    read-only mode. Fails as soon as a new POST route is added without
    listing it in WRITE_PATHS (how /letter/write and /engram/upsert slipped)."""
    handled = set(re.findall(r'url\.path == "([^"]+)"',
                             inspect.getsource(server.Handler.do_POST)))
    assert handled, "the regex no longer matches do_POST - update this test"
    assert handled == server.Handler.WRITE_PATHS


def test_read_only_refuses_every_post(read_only_server):
    before = _fingerprint()
    for path, payload in POSTS:
        code, body = _request(read_only_server + path, "POST", payload)
        assert code == 403, path
        assert b"read-only" in body
    assert _fingerprint() == before


def test_read_only_gets_never_write(read_only_server):
    before = _fingerprint()
    assert _hits()["readonly probe concept"] == 0
    for path in GET_PATHS:
        code, body = _request(read_only_server + path)
        assert code == 200, path
        if path.startswith("/recall"):
            assert json.loads(body)["updated"] is False
    assert _fingerprint() == before
    assert _hits()["readonly probe concept"] == 0    # the counter that moved


# --- library level: the same two switches, without HTTP ---------------------

def test_lookup_and_pack_can_skip_the_hit_counter(lock_probe):
    upsert("readonly probe concept", "state line")
    assert lookup("readonly probe concept", top_k=1)      # default: bumps
    assert _hits()["readonly probe concept"] == 1

    lock_probe.reset()
    assert lookup("readonly probe concept", top_k=1, update_hits=False)
    build_pack(update_hits=False)                          # probe reads only
    assert lock_probe.acquisitions == 0
    assert _hits()["readonly probe concept"] == 1


def test_lookup_hit_counter_commits_under_the_lock(commit_log):
    """Regression (engram.lookup): the per-row UPDATE was locked but the
    commit came after the loop, outside the lock."""
    upsert("readonly probe concept", "state line")
    commit_log.clear()
    assert lookup("readonly probe concept", top_k=1)
    assert commit_log == [True]
    assert _hits()["readonly probe concept"] == 1
    commit_log.clear()
    assert lookup("readonly probe concept", top_k=1, update_hits=False)
    assert commit_log == []                                # no write at all


def test_init_db_can_keep_an_existing_fts_index():
    """A read-only server start must not rebuild (drop + recreate) the FTS
    index. A sentinel row that only survives without a rebuild proves it."""
    remember("t", "fts rebuild probe summary")
    conn = db.get_conn()
    try:
        conn.execute("INSERT INTO episodic_fts(rowid, topic, summary) "
                     "VALUES (99999, 'sentinelword', 'sentinelword')")
        conn.commit()
    finally:
        conn.close()

    def sentinel_rows():
        c = db.get_conn()
        try:
            return c.execute("SELECT COUNT(*) FROM episodic_fts "
                             "WHERE episodic_fts MATCH 'sentinelword'").fetchone()[0]
        finally:
            c.close()

    assert sentinel_rows() == 1
    db.init_db(dim=embed.dim(), rebuild_fts=False)        # --read-only start
    assert sentinel_rows() == 1
    db.init_db(dim=embed.dim())                           # normal start rebuilds
    assert sentinel_rows() == 0
