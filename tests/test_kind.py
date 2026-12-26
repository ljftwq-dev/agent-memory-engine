"""P1 typology tests: kind column, per-kind tau, purge protection, merge
promotion.

Lessons (error) used to decay like ordinary episodes and get purged, so they
were exiled to hand-maintained notes outside the engine. These tests pin the
typology that lets lessons live IN the engine.
"""
import sqlite3
from datetime import datetime

import pytest

from engine import db, embed
from engine.forget import PROTECTED_KINDS, decay_all
from engine.recall import recall
from engine.remember import KIND_DEFAULT_TAU, KINDS, remember


def _get_row(rowid):
    conn = db.get_conn()
    try:
        return conn.execute(
            "SELECT kind, tau, strength FROM episodic WHERE rowid = ?",
            (rowid,)).fetchone()
    finally:
        conn.close()


def test_invalid_kind_rejected():
    with pytest.raises(ValueError):
        remember("t", "invalid kind test", kind="vibes")


def test_default_kind_is_episode():
    rid, _ = remember("t", "default kind test")
    assert _get_row(rid)["kind"] == "episode"


def test_each_kind_gets_its_tau():
    for kind in KINDS:
        rid, _ = remember("t", f"tau check {kind}", kind=kind)
        row = _get_row(rid)
        assert row["kind"] == kind
        assert row["tau"] == KIND_DEFAULT_TAU[kind]


def test_purge_protects_error_and_capability():
    # decay_all recomputes strength from timestamps (it ignores the stored
    # strength), so we age the rows by rewriting their clocks to 2020 with a
    # tiny tau: new_strength = exp(-dt/tau) ~ 0 for BOTH rows.
    OLD = "2020-01-01T00:00:00"
    rid_ep, _ = remember("t", "purge race episode", kind="episode")
    for kind in PROTECTED_KINDS:
        rid, _ = remember("t", f"purge race {kind}", kind=kind)
        conn = db.get_conn()
        with db.WRITE_LOCK:
            for target in (rid, rid_ep):
                conn.execute(
                    "UPDATE episodic SET tau = 0.01, ts = ?, created_ts = ?, "
                    "last_recall_ts = ? WHERE rowid = ?",
                    (OLD, OLD, OLD, target))
        conn.commit()
        conn.close()
        stats = decay_all(threshold=0.5, purge=True)
        assert stats["purged"] >= 1                  # the episode died
        assert _get_row(rid) is not None             # protected survived
        assert _get_row(rid)["strength"] < 0.5       # ...but still decayed
        # recreate the sacrificial episode for the next loop iteration
        rid_ep, _ = remember("t", "purge race episode")


def test_merge_promotes_kind_and_tau_floor():
    rid, _ = remember("merge promo", "identical merge promo summary", kind="episode")
    rid2, action = remember("merge promo", "identical merge promo summary",
                            kind="error")
    assert action == "merged" and rid2 == rid
    row = _get_row(rid)
    assert row["kind"] == "error"
    assert row["tau"] >= KIND_DEFAULT_TAU["error"]   # upgrade applies immediately


def test_merge_keeps_stronger_existing_kind():
    rid, _ = remember("merge keep", "identical merge keep summary", kind="error")
    rid2, action = remember("merge keep", "identical merge keep summary",
                            kind="episode")
    assert action == "merged" and rid2 == rid
    assert _get_row(rid)["kind"] == "error"          # no demotion


def test_migration_adds_kind_column():
    """An episodic table from before the typology (no ``kind`` column) gets it
    added by init_db, and the old row then reads as a plain episode.

    (The previous version skipped whenever the column was already there -
    i.e. always, on a fresh schema - so the migration was never exercised.)
    """
    now = datetime.now().isoformat(timespec="seconds")
    conn = db.get_conn()
    try:
        conn.execute("DROP TABLE IF EXISTS episodic")
        conn.execute("""CREATE TABLE episodic (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL, topic TEXT NOT NULL, summary TEXT NOT NULL,
            raw TEXT, strength REAL DEFAULT 1.0, tau REAL DEFAULT 7.0,
            last_recall_ts TEXT, created_ts TEXT NOT NULL, session_id TEXT
        )""")
        conn.execute(
            "INSERT INTO episodic (ts, topic, summary, raw, created_ts) "
            "VALUES (?, 't', 'kind migration test summary', NULL, ?)", (now, now))
        conn.commit()
    finally:
        conn.close()

    def cols():
        c = db.get_conn()
        try:
            return {r["name"] for r in c.execute("PRAGMA table_info(episodic)")}
        finally:
            c.close()

    assert "kind" not in cols()
    with pytest.raises(sqlite3.OperationalError):
        decay_all()                         # the decay SELECT names `kind`
    db.init_db(dim=embed.dim())
    assert "kind" in cols()
    # the pre-typology row is an ordinary episode: decayed like any other
    assert decay_all() == {"total": 1, "decayed": 1, "purged": 0, "kept": 0}


def test_recall_returns_kind():
    remember("kind echo", "kind echo summary", kind="fact")
    results = recall("kind echo summary", top_k=3)
    assert results
    assert results[0]["kind"] == "fact"
