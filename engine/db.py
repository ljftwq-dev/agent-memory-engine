"""db.py - SQLite + sqlite-vec storage layer.

One .db file holds both structured metadata and the vector index
(no separate service to run).

- ``episodic`` table: metadata (topic / summary / raw / strength / tau / ...)
- ``episodic_vec`` virtual table: vec0 index (FLOAT[dim]), joined to episodic by rowid
- ``episodic_fts`` virtual table: FTS5 full-text index over (topic, summary),
  used by the BM25 branch of hybrid recall. Auto-created if FTS5 is available.
- ``session`` table: registry of active agent sessions for multi-agent
  collaboration (each opencode/agent registers its current task so siblings
  can see what the others are doing).
"""
import os
import sqlite3
import threading
from datetime import datetime, timedelta

import sqlite_vec

from . import config

# Serializes every write within one process. The HTTP server is threaded
# (ThreadingHTTPServer), and SQLite + the vec0 virtual table are NOT safe under
# concurrent writes from multiple threads - the dedup-read-then-write race in
# remember() can create duplicates, and racing vec0 writes can corrupt the DB
# (we lost a production DB to this once). Every write path acquires this lock;
# reads stay concurrent. (Cross-process safety comes from running a single
# server, which the autostart guard enforces.)
WRITE_LOCK = threading.Lock()


def get_conn(db_path=None):
    """Open a connection, auto-loading the sqlite-vec extension.

    Concurrency hardening (issue #5): WAL lets readers proceed while a writer
    holds the DB, and busy_timeout makes short lock contention wait (5 s)
    instead of failing fast with "database is locked". In-process writes are
    still serialized by WRITE_LOCK below; the pragmas cover concurrent readers
    (the threaded HTTP server) and accidental cross-process access (e.g. the
    MCP stdio server talking to the same DB file).
    """
    path = db_path or config.db_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.row_factory = sqlite3.Row
    # CJK expansion for the FTS5 index side (see engine/tokenize.py; registered
    # per-connection because the sync triggers call it as a SQL function).
    from .tokenize import fts_index_text
    conn.create_function("ame_fts_index", 1, fts_index_text, deterministic=True)
    return conn


def init_db(dim=None, force=False, rebuild_fts=True):
    """Initialize schema. ``force=True`` drops existing tables (dev reset).

    Returns the dimension in use. ``rebuild_fts=False`` keeps an existing
    FTS5 index as is (the read-only server must not write at startup).
    """
    dim = dim or config.embed_dim()
    conn = get_conn()
    try:
        if force:
            conn.execute("DROP TABLE IF EXISTS episodic")
            conn.execute("DROP TABLE IF EXISTS episodic_vec")
            conn.execute("DROP TABLE IF EXISTS episodic_fts")
            conn.execute("DROP TABLE IF EXISTS session")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS episodic (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                topic TEXT NOT NULL,
                summary TEXT NOT NULL,
                raw TEXT,
                strength REAL DEFAULT 1.0,
                tau REAL DEFAULT 7.0,
                last_recall_ts TEXT,
                created_ts TEXT NOT NULL,
                session_id TEXT,             -- which agent session wrote this
                kind TEXT                    -- memory kind; NULL means episode
            )
        """)
        _migrate_episodic(conn)            # add columns old DBs predate
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS episodic_vec USING vec0(
                embedding FLOAT[{dim}]
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_episodic_ts ON episodic(ts)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session (
                session_id  TEXT PRIMARY KEY,
                task        TEXT NOT NULL,
                progress    TEXT,
                status      TEXT DEFAULT 'active',
                started_ts  TEXT NOT NULL,
                updated_ts  TEXT NOT NULL
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_updated ON session(updated_ts)"
        )
        if fts5_available():
            init_fts(conn, rebuild=rebuild_fts)
        conn.commit()
        return dim
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Lightweight additive schema migration
# ---------------------------------------------------------------------------
# CREATE TABLE IF NOT EXISTS won't add columns to an *existing* table, so a DB
# created before a column was introduced is missing it and queries referencing
# it crash (e.g. recall's `e.session_id` on a pre-a6389f0 DB). This adds any
# absent columns via ALTER TABLE ADD COLUMN. Only ADDITIVE changes belong here
# (nullable / no default so existing rows get NULL and stay backward
# compatible); renames or type changes would need a real migration.

_EPISODIC_MIGRATIONS = [
    ("session_id", "TEXT"),   # a6389f0: multi-agent anti cross-talk
    ("kind", "TEXT"),         # P1: memory typology (episode|fact|strategy|capability|error)
]


def _migrate_episodic(conn):
    """Add columns old DBs predate. Idempotent; no-op on fresh/current DBs."""
    try:
        have = {row["name"] for row in conn.execute("PRAGMA table_info(episodic)")}
    except sqlite3.Error:
        return  # table absent -> CREATE TABLE above/below handles it
    for col, typedef in _EPISODIC_MIGRATIONS:
        if col not in have:
            conn.execute(f"ALTER TABLE episodic ADD COLUMN {col} {typedef}")
            print(f"[db] migrated episodic: +{col} {typedef} (old DB was missing it)")


def get_dim(db_path=None):
    """Read vector dim from an existing DB (to align the embed module).

    Returns the configured default if the DB or vec table is empty/missing.
    """
    path = db_path or config.db_path()
    if not os.path.exists(path):
        return config.embed_dim()
    conn = get_conn(path)
    try:
        row = conn.execute("SELECT embedding FROM episodic_vec LIMIT 1").fetchone()
        if row is None:
            return config.embed_dim()
        return len(row[0]) // 4  # float32 = 4 bytes
    except sqlite3.Error:
        return config.embed_dim()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# FTS5 full-text index (for the BM25 branch of hybrid recall)
# ---------------------------------------------------------------------------

_FTS5_AVAILABLE = None


def fts5_available():
    """Cache whether the underlying SQLite engine supports FTS5."""
    global _FTS5_AVAILABLE
    if _FTS5_AVAILABLE is None:
        try:
            probe = sqlite3.connect(":memory:")
            probe.execute("CREATE VIRTUAL TABLE _probe USING fts5(x)")
            probe.close()
            _FTS5_AVAILABLE = True
        except sqlite3.Error:
            _FTS5_AVAILABLE = False
    return _FTS5_AVAILABLE


def init_fts(conn, rebuild=True):
    """Create the FTS5 external-content index over episodic + sync triggers.

    Idempotent. No-op if FTS5 is unavailable. Safe to call on every init_db.
    With ``rebuild=True`` (default) drops and rebuilds the index each time
    (cheap; also re-applies the CJK expansion to existing rows after
    upgrades). With ``rebuild=False`` an existing index is left untouched,
    so a caller that must not write (``server --read-only``) still gets the
    table created when it is missing and nothing rewritten when it exists.
    """
    if not fts5_available():
        return
    if not rebuild and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episodic_fts'"
    ).fetchone():
        return
    # Index side expands CJK runs to single chars (ame_fts_index, registered in
    # get_conn) so Chinese terms/phrases can actually match; the 'delete'
    # commands must receive the SAME expanded values that were indexed.
    #
    # The whole rebuild is ONE transaction. BEGIN IMMEDIATE takes SQLite's
    # write lock up front, so a writer in another process (a CLI call while
    # the server runs) waits for it instead of slipping in between "triggers
    # dropped" and "rows re-indexed" and ending up never indexed; and if the
    # backfill fails midway everything rolls back and the previous index and
    # triggers stay in place.
    try:
        conn.executescript("""
            BEGIN IMMEDIATE;
            DROP TRIGGER IF EXISTS episodic_fts_ai;
            DROP TRIGGER IF EXISTS episodic_fts_ad;
            DROP TRIGGER IF EXISTS episodic_fts_au;
            DROP TABLE IF EXISTS episodic_fts;
            CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
                topic, summary,
                content='episodic', content_rowid='rowid',
                tokenize='unicode61'
            );
            CREATE TRIGGER episodic_fts_ai AFTER INSERT ON episodic BEGIN
                INSERT INTO episodic_fts(rowid, topic, summary)
                VALUES (new.rowid, ame_fts_index(new.topic), ame_fts_index(new.summary));
            END;
            CREATE TRIGGER episodic_fts_ad AFTER DELETE ON episodic BEGIN
                INSERT INTO episodic_fts(episodic_fts, rowid, topic, summary)
                VALUES('delete', old.rowid, ame_fts_index(old.topic), ame_fts_index(old.summary));
            END;
            CREATE TRIGGER episodic_fts_au AFTER UPDATE ON episodic BEGIN
                INSERT INTO episodic_fts(episodic_fts, rowid, topic, summary)
                VALUES('delete', old.rowid, ame_fts_index(old.topic), ame_fts_index(old.summary));
                INSERT INTO episodic_fts(rowid, topic, summary)
                VALUES (new.rowid, ame_fts_index(new.topic), ame_fts_index(new.summary));
            END;
            INSERT INTO episodic_fts(rowid, topic, summary)
                SELECT rowid, ame_fts_index(topic), ame_fts_index(summary) FROM episodic;
            COMMIT;
        """)
    except sqlite3.Error:
        if conn.in_transaction:
            conn.rollback()
        raise


def fts5_search(conn, query, k):
    """BM25 recall via FTS5. Returns ``[(rowid, bm25_score), ...]``.

    ``bm25_score`` is FTS5's ``bm25()`` (negative; smaller = more relevant).
    Empty list on no match or error. The index side stores CJK as single chars
    (see engine/tokenize.py: fts_index_text); queries emit single chars
    (fallback) or word phrases (jieba) so MATCH works on Chinese.
    """
    if not fts5_available():
        return []
    toks = _fts_tokenize(query)
    if not toks:
        return []
    fts_query = " OR ".join(toks)  # OR => wide recall, RRF + strength refine later
    try:
        rows = conn.execute(
            "SELECT rowid, bm25(episodic_fts) AS score "
            "FROM episodic_fts WHERE episodic_fts MATCH ? "
            "ORDER BY score LIMIT ?",
            (fts_query, k),
        ).fetchall()
        return [(r["rowid"], r["score"]) for r in rows]
    except sqlite3.Error:
        return []


def _fts_tokenize(text):
    """MATCH terms for FTS5: ASCII words + CJK per-char (unicode61 behavior),
    plus multi-char Chinese words as FTS5 phrases when jieba is installed
    (see engine/tokenize.py)."""
    from .tokenize import fts_tokens
    return fts_tokens(text)


# ---------------------------------------------------------------------------
# Session registry (multi-agent collaboration)
# ---------------------------------------------------------------------------
# Each running agent (an opencode window, a claude-code session, ...) registers
# here so its siblings can see "who is doing what, how far along". This is the
# shared "working state" layer on top of the shared "episodic memory" layer.

def register_session(session_id, task):
    """Register a session, or re-register with a new task (re-activates it)."""
    conn = get_conn()
    now = datetime.now().isoformat(timespec="seconds")
    try:
        with WRITE_LOCK:
            conn.execute(
                "INSERT INTO session (session_id, task, progress, status, "
                "started_ts, updated_ts) VALUES (?, ?, NULL, 'active', ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "task=excluded.task, status='active', updated_ts=excluded.updated_ts",
                (session_id, task, now, now),
            )
            conn.commit()
    finally:
        conn.close()


def heartbeat_session(session_id, progress=None, task=None):
    """Refresh a session's liveness; optionally update task/progress.

    Returns False if the session_id is unknown (not registered).
    """
    conn = get_conn()
    now = datetime.now().isoformat(timespec="seconds")
    try:
        with WRITE_LOCK:
            cur = conn.execute(
                "UPDATE session SET updated_ts = ?, status = 'active' "
                "WHERE session_id = ?", (now, session_id),
            )
            if cur.rowcount == 0:
                return False
            if task is not None:
                conn.execute("UPDATE session SET task = ? WHERE session_id = ?",
                             (task, session_id))
            if progress is not None:
                conn.execute("UPDATE session SET progress = ? WHERE session_id = ?",
                             (progress, session_id))
            conn.commit()
            return True
    finally:
        conn.close()


def finish_session(session_id, result=None):
    """Mark a session finished; optionally stash a result summary in progress.

    Returns False if the session_id is unknown.
    """
    conn = get_conn()
    now = datetime.now().isoformat(timespec="seconds")
    try:
        with WRITE_LOCK:
            cur = conn.execute(
                "UPDATE session SET status = 'finished', updated_ts = ? "
                "WHERE session_id = ?", (now, session_id),
            )
            if cur.rowcount == 0:
                return False
            if result is not None:
                conn.execute("UPDATE session SET progress = ? WHERE session_id = ?",
                             (result, session_id))
            conn.commit()
            return True
    finally:
        conn.close()


def list_active_sessions(timeout_hours=None):
    """All active sessions with a heartbeat newer than ``now - timeout``.

    Sessions silent longer than the timeout are treated as stale and excluded.
    Defaults to ``config.SESSION_TIMEOUT_HOURS``.
    """
    if timeout_hours is None:
        timeout_hours = config.session_timeout_hours()
    cutoff = (datetime.now() - timedelta(hours=timeout_hours)).isoformat(timespec="seconds")
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT session_id, task, progress, status, started_ts, updated_ts "
            "FROM session WHERE status = 'active' AND updated_ts >= ? "
            "ORDER BY updated_ts DESC",
            (cutoff,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Online backup (safe while the server is running)
# ---------------------------------------------------------------------------
# Memories are precious and SQLite files can corrupt (we lost one to concurrent
# vec0 writes). This takes a point-in-time consistent copy via SQLite's online
# backup API, which works while writes are happening.

def backups_dir():
    return os.path.join(os.path.dirname(os.path.abspath(config.db_path())), "backups")


def backup_db(dst_path):
    """Copy the live DB to dst_path via SQLite's online backup API (consistent
    even while the server is writing). Acquires WRITE_LOCK so the copy isn't
    torn by a concurrent write."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with WRITE_LOCK:
        src = get_conn()
        try:
            dst = sqlite3.connect(dst_path)
            try:
                src.backup(dst)        # online, page-by-page, consistent
            finally:
                dst.close()
        finally:
            src.close()


def rotate_backups(keep=None):
    """Keep only the newest `keep` backups (by mtime); delete older ones."""
    if keep is None:
        keep = config.backup_keep()
    bdir = backups_dir()
    if not os.path.isdir(bdir):
        return 0
    files = [f for f in os.scandir(bdir) if f.is_file() and f.name.endswith(".db")]
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    deleted = 0
    for f in files[keep:]:
        try:
            os.remove(f.path)
            deleted += 1
        except OSError:
            pass
    return deleted


def do_backup():
    """One backup pass: rotate old, write a timestamped snapshot. Returns the
    destination path, or None if backups are disabled."""
    if not config.backup_enable():
        return None
    rotate_backups()
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = os.path.join(backups_dir(), f"memory-{ts}.db")
    backup_db(dst)
    return dst


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    d = init_db(force=force)
    print(f"DB ready at: {config.db_path()}")
    print(f"vector dim: {d}")
    fts = ("available" if fts5_available()
           else "unavailable (BM25 fallback = pure Python)")
    print(f"fts5: {fts}")
