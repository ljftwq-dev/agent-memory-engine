"""pytest configuration: isolate tests from the user's real environment.

- Points the DB at a temp file (never touches ~/.agent-memory/memory.db).
- Forces the embed model to a nonexistent name so encode() falls back to the
  deterministic hash embedder. This keeps tests fast, offline, and reproducible
  in CI without downloading BGE-m3.
- Disables LLM summarization.
"""
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

# Make the repo root importable so `from engine import ...` works.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_TMP = tempfile.mkdtemp(prefix="ame_test_")
os.environ["AME_DB_PATH"] = os.path.join(_TMP, "test.db")
os.environ["AME_EMBED_MODEL"] = "__nonexistent_model_for_test__"
os.environ["AME_EMBED_DIM"] = "64"          # small = fast hash vectors
os.environ["AME_RERANKER_MODEL"] = "__nonexistent_reranker_for_test__"  # fail fast, no network
os.environ["AME_LLM_BASE_URL"] = ""
os.environ["AME_LLM_API_KEY"] = ""
# Force HF offline so sentence-transformers fails fast (no network wait) and
# the embedder drops straight into the deterministic hash fallback.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest  # noqa: E402

from engine import db, embed, server  # noqa: E402


class LockProbe:
    """Stand-in for ``db.WRITE_LOCK`` that counts acquisitions.

    Every write path writes ``with db.WRITE_LOCK`` (attribute lookup at call
    time), so swapping the module attribute lets a test check how often a
    batch takes the lock and start competing threads while it is held.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.acquisitions = 0
        self.held = False
        self.first_acquire = threading.Event()

    def reset(self):
        self.acquisitions = 0
        self.first_acquire.clear()

    def __enter__(self):
        self._lock.acquire()
        self.acquisitions += 1
        self.held = True
        self.first_acquire.set()

    def __exit__(self, *exc):
        self.held = False
        self._lock.release()


@pytest.fixture()
def lock_probe(monkeypatch):
    probe = LockProbe()
    monkeypatch.setattr(db, "WRITE_LOCK", probe)
    return probe


@pytest.fixture()
def commit_log(monkeypatch, lock_probe):
    """Log every ``conn.commit()`` made through ``db.get_conn()`` as True /
    False: was WRITE_LOCK held at that moment? Python's sqlite3 keeps a write
    transaction open until commit, so a commit outside the lock means the
    transaction was left open without the lock."""
    real_get_conn = db.get_conn
    log = []

    class _ConnProxy:
        def __init__(self, conn):
            self._conn = conn

        def commit(self):
            log.append(lock_probe.held)
            self._conn.commit()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    monkeypatch.setattr(db, "get_conn",
                        lambda *a, **k: _ConnProxy(real_get_conn(*a, **k)))
    return log


class _Http:
    """Client for a live handler: ``http(path, method=, data=, headers=)``
    returns ``(status, headers, body)``; ``http.json(...)`` parses the body.
    HTTP errors (4xx/5xx) are returned, not raised."""

    def __init__(self, base):
        self.base = base

    def __call__(self, path, method="GET", data=None, headers=None):
        req = urllib.request.Request(self.base + path, method=method,
                                     headers=headers or {})
        if data is not None:
            req.data = json.dumps(data).encode("utf-8")
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def json(self, path, method="GET", data=None, headers=None):
        status, _, body = self(path, method=method, data=data, headers=headers)
        return status, json.loads(body.decode("utf-8"))


@pytest.fixture()
def http_server():
    """A real handler on an ephemeral port, default config (no token, writable)."""
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield _Http(f"http://127.0.0.1:{srv.server_address[1]}")
    finally:
        srv.shutdown()
        srv.server_close()

# Lazy-init domain tables live outside init_db's force-reset (which only
# drops the core episodic/session tables), so tests must drop them here or
# they leak across tests (e.g. stale engram entries breaking list_top
# ordering assertions). DROP TABLE bypasses row-level triggers, which is
# exactly what the append-only letters table needs for a test reset.
_LAZY_TABLES = ("letters", "social_card", "mood_state", "mood_event",
                "engram", "engram_vec")


@pytest.fixture(autouse=True)
def _fresh_db():
    """Wipe + re-init the DB before every test for full isolation."""
    db.init_db(dim=embed.dim(), force=True)
    conn = db.get_conn()
    try:
        with db.WRITE_LOCK:
            for t in _LAZY_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {t}")
            conn.commit()
    finally:
        conn.close()
    # reset lazy-init flags so the modules recreate their tables on next use
    from engine import engram as _engram
    from engine import letters as _letters
    _letters._ready = False
    _engram._ready = False
    yield
