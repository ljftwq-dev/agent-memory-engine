"""Concurrency tests (issue #5): WAL + busy_timeout under mixed read/write load.

Writers serialize through db.WRITE_LOCK; readers run concurrently against the
same SQLite file. With WAL enabled, readers must never see "database is
locked", and every write must land exactly once.
"""
import sqlite3
import threading
from datetime import datetime, timedelta

import pytest

from engine import db, embed, engram, social
from engine.forget import decay_all
from engine.letters import write_letter
from engine.recall import recall
from engine.remember import remember

WRITER_THREADS = 4
WRITES_PER_THREAD = 25
READER_THREADS = 4
READS_PER_THREAD = 25


def _seed_old_rows(n, age_days=30):
    """Insert n old episodic rows directly (decay_all reads episodic only, so
    no vectors are needed). Strength at 30 days / tau 7 is ~0.014."""
    old = (datetime.now() - timedelta(days=age_days)).isoformat(timespec="seconds")
    conn = db.get_conn()
    try:
        conn.executemany(
            "INSERT INTO episodic (ts, topic, summary, created_ts, kind) "
            "VALUES (?, ?, ?, ?, 'episode')",
            [(old, f"seed {i}", f"seeded row {i} for the decay pass", old)
             for i in range(n)])
        conn.commit()
    finally:
        conn.close()


def _count(topic_like):
    conn = db.get_conn()
    try:
        return conn.execute("SELECT COUNT(*) FROM episodic WHERE topic LIKE ?",
                            (topic_like,)).fetchone()[0]
    finally:
        conn.close()


def test_journal_mode_is_wal():
    conn = db.get_conn()
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert mode.lower() == "wal"


def test_mixed_readers_writers_no_locked_errors():
    errors = []

    def writer(tag):
        try:
            for i in range(WRITES_PER_THREAD):
                remember(topic=f"stress {tag}-{i}",
                         summary=f"concurrency stress row {tag} {i}")
        except Exception as e:  # pragma: no cover - failure path
            errors.append(("writer", repr(e)))

    def reader():
        try:
            for _ in range(READS_PER_THREAD):
                recall("concurrency stress", top_k=5, update=False)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(("reader", repr(e)))

    threads = [threading.Thread(target=writer, args=(f"t{n}",))
               for n in range(WRITER_THREADS)]
    threads += [threading.Thread(target=reader)
                for _ in range(READER_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert _count("stress %") == WRITER_THREADS * WRITES_PER_THREAD


# ---------------------------------------------------------------------------
# Batch writes must commit INSIDE the lock hold
# ---------------------------------------------------------------------------
# Regression (forget.decay_all, engram.lookup): the lock was taken per row
# but conn.commit() came after the loop. Python's sqlite3 keeps the write
# transaction open until commit, so it stayed open outside the lock: other
# threads took the lock, hit SQLite's write lock and burned the whole 5 s
# busy_timeout on "database is locked" while the loop waited for its turn.
# Measured before the fix: 4000 rows decayed in 0.08 s alone, 227 s with 42
# concurrent writes, 41 of which failed.

DECAY_ROWS = 3000
CONCURRENT_WRITERS = 3


def test_decay_pass_does_not_starve_concurrent_writers(lock_probe):
    """Writers that start while a decay pass is running must all succeed."""
    _seed_old_rows(DECAY_ROWS)
    embed.encode("warm the embedder before the threads start")
    lock_probe.reset()
    errors = []

    def decay():
        try:
            decay_all(threshold=0.05, purge=False)
        except Exception as e:  # noqa: BLE001 - failure path
            errors.append(("decay", repr(e)))

    def writer(i):
        try:
            remember(topic=f"writer-{i}",
                     summary=f"writer {i} storing during a decay pass")
        except Exception as e:  # noqa: BLE001 - failure path
            errors.append(("writer", repr(e)))

    t = threading.Thread(target=decay)
    t.start()
    assert lock_probe.first_acquire.wait(10)      # the pass holds the lock now
    writers = [threading.Thread(target=writer, args=(i,))
               for i in range(CONCURRENT_WRITERS)]
    for w in writers:
        w.start()
    for w in writers:
        w.join()
    t.join()

    assert errors == []
    assert _count("writer-%") == CONCURRENT_WRITERS


@pytest.mark.parametrize("purge", [False, True])
def test_decay_pass_holds_the_write_lock_once(lock_probe, purge):
    """The read, the recompute, the writes and the commit are ONE lock hold,
    so no other thread can interleave with a half-applied pass."""
    _seed_old_rows(50)
    lock_probe.reset()
    r = decay_all(threshold=0.05, purge=purge)
    assert r["total"] == 50
    assert (r["purged"] if purge else r["decayed"]) == 50
    assert lock_probe.acquisitions == 1


def test_decay_dry_run_neither_locks_nor_writes(lock_probe):
    _seed_old_rows(20)
    before = _strengths()
    lock_probe.reset()
    r = decay_all(dry_run=True)
    assert lock_probe.acquisitions == 0
    assert _strengths() == before
    assert r == {"total": 20, "decayed": 0, "purged": 0, "kept": 0}


def test_recall_update_holds_the_write_lock_once(lock_probe):
    """Guard for the path that was already right: the reinforcement writes
    and their commit share one lock hold."""
    remember("t", "recall update lock probe summary")
    lock_probe.reset()
    assert recall("recall update lock probe summary", top_k=1, update=True)
    assert lock_probe.acquisitions == 1


def _strengths():
    conn = db.get_conn()
    try:
        return conn.execute("SELECT rowid, strength, tau FROM episodic "
                            "ORDER BY rowid").fetchall()
    finally:
        conn.close()


# Every write API in the engine, as a callable. db.py's own docstring states
# the invariant this pins: "Every write path acquires this lock".
WRITE_CALLS = {
    "remember": lambda: remember("t", "commit sweep summary"),
    "recall_update": lambda: recall("commit sweep recall summary",
                                    top_k=1, update=True),
    "decay_all": lambda: decay_all(),
    "engram_upsert": lambda: engram.upsert("sweep concept", "state line"),
    "engram_lookup": lambda: engram.lookup("sweep concept", top_k=1),
    "write_letter": lambda: write_letter("commit sweep letter"),
    "register_session": lambda: db.register_session("sweep-2", "task"),
    "heartbeat": lambda: db.heartbeat_session("sweep"),
    "finish_session": lambda: db.finish_session("sweep"),
    "upsert_fan": lambda: social.upsert_fan("bilibili", "sweep", favor_delta=1),
    "set_mood": lambda: social.set_mood("calm"),
}


@pytest.mark.parametrize("name", sorted(WRITE_CALLS))
def test_every_write_api_commits_while_holding_the_lock(commit_log, name):
    # Warm-up: the rows the writes need, and the lazily created tables (their
    # one-time CREATE ... IF NOT EXISTS commits without the lock - no data).
    remember("t", "commit sweep recall summary")
    engram.upsert("sweep concept", "state line")
    write_letter("warm-up letter")
    db.register_session("sweep", "task")
    social.init_social()
    commit_log.clear()

    WRITE_CALLS[name]()

    assert commit_log, f"{name} committed nothing"
    assert all(commit_log), f"{name} committed outside WRITE_LOCK: {commit_log}"


# ---------------------------------------------------------------------------
# FTS index rebuild: one transaction
# ---------------------------------------------------------------------------

def _fts_count():
    conn = db.get_conn()
    try:
        return conn.execute("SELECT COUNT(*) FROM episodic_fts").fetchone()[0]
    finally:
        conn.close()


def _fts_finds(phrase, expect_rowid):
    conn = db.get_conn()
    try:
        return [rid for rid, _ in db.fts5_search(conn, phrase, 5)] == [expect_rowid]
    finally:
        conn.close()


def test_fts_rebuild_rolls_back_on_failure(monkeypatch):
    """Regression: the rebuild dropped the index, recreated it and only then
    backfilled, one autocommit statement at a time. A failure in the
    backfill left an EMPTY index with live triggers - every existing memory
    silently vanished from BM25 until the next start."""
    from engine import tokenize

    rid, _ = remember("t", "fts rollback probe summary")
    assert _fts_finds("rollback probe", rid)

    def broken(text):
        raise RuntimeError("backfill exploded")

    monkeypatch.setattr(tokenize, "fts_index_text", broken)   # new connections get it
    with pytest.raises(sqlite3.Error):
        db.init_db(dim=embed.dim())
    monkeypatch.undo()

    # the previous index AND its triggers are still in place and in sync
    assert _fts_finds("rollback probe", rid)
    rid2, _ = remember("t", "brandnew zzq token after the failed rebuild")
    assert _fts_finds("brandnew zzq", rid2)


def test_fts_rebuild_waits_for_a_concurrent_writer():
    """BEGIN IMMEDIATE up front: a write transaction held elsewhere blocks the
    rebuild until it commits, so no row can slip in unindexed."""
    rid, _ = remember("t", "rebuild wait probe summary")
    holder = db.get_conn()
    done = threading.Event()

    def rebuild():
        try:
            db.init_db(dim=embed.dim())
        finally:
            done.set()

    try:
        holder.execute("BEGIN IMMEDIATE")
        now = datetime.now().isoformat(timespec="seconds")
        holder.execute("INSERT INTO episodic (ts, topic, summary, created_ts) "
                       "VALUES (?, 't', 'committed during someone else index maintenance', ?)",
                       (now, now))
        t = threading.Thread(target=rebuild)
        t.start()
        assert not done.wait(0.5), "rebuild ran while another writer held the lock"
        holder.commit()
    finally:
        holder.close()
    assert done.wait(10)
    t.join()
    n = db.get_conn()
    try:
        rows = n.execute("SELECT COUNT(*) FROM episodic").fetchone()[0]
    finally:
        n.close()
    assert _fts_count() == rows                 # every memory is indexed
    assert _fts_finds("wait probe", rid)
    assert _fts_finds("index maintenance", rid + 1)
