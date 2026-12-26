"""reembed.py - find and repair memories stored by the hash fallback.

When the embedding model cannot load, the engine keeps running on
deterministic hash vectors ("hash-fallback", see embed.py). That keeps the
pipeline alive, but every memory stored meanwhile carries a pseudo-random
vector: it has no semantic neighbors, and only the BM25 branch can find it.
Nothing in the DB says which rows those are - until the real model is back,
they look exactly like any other memory. (The author's own production DB
picked some up from an interrupted ``pip install``.)

Detection is exact: a stored vector is compared byte-for-byte with the
hash-fallback vector of the row's summary (embed.hash_embedded_rowids), so
a real embedding is never mistaken for one.

CLI:
  python -m engine.reembed              # list the hash-embedded rows (read-only)
  python -m engine.reembed --fix        # re-embed them with the loaded model
"""
import argparse

import sqlite_vec

from . import db, embed


def fix(rowids):
    """Re-embed the given rows with the current (real) embedder.

    Returns the number of rows re-embedded. Encoding happens outside the
    write lock (it can take seconds for thousands of rows); the vec0 rows
    are then replaced under one lock hold. Refuses in hash-fallback mode:
    there would be nothing better to embed with.
    """
    if embed.mode() != "sentence-transformers":
        raise SystemExit("embedder is in hash-fallback mode - install the [embed] "
                         "extra (sentence-transformers) and load the model first; "
                         "re-embedding with the same hash vectors changes nothing.")
    rowids = list(rowids)
    if not rowids:
        return 0
    conn = db.get_conn()
    try:
        placeholders = ",".join("?" * len(rowids))
        rows = conn.execute(
            f"SELECT rowid, summary FROM episodic WHERE rowid IN ({placeholders}) "
            "ORDER BY rowid", rowids).fetchall()
        blobs = [sqlite_vec.serialize_float32(v)
                 for v in embed.encode_batch([r["summary"] for r in rows])]
        with db.WRITE_LOCK:
            for r, blob in zip(rows, blobs, strict=True):
                conn.execute("DELETE FROM episodic_vec WHERE rowid = ?", (r["rowid"],))
                conn.execute("INSERT INTO episodic_vec (rowid, embedding) VALUES (?, ?)",
                             (r["rowid"], blob))
            conn.commit()
        return len(rows)
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(
        description="Find (and optionally re-embed) memories stored by the hash fallback")
    ap.add_argument("--fix", action="store_true",
                    help="re-embed the detected rows with the loaded model")
    args = ap.parse_args()

    rowids = embed.hash_embedded_rowids()
    if not rowids:
        print("no hash-embedded memories: every stored vector came from a real model")
        return
    conn = db.get_conn()
    try:
        ph = ",".join("?" * len(rowids))
        rows = conn.execute(
            f"SELECT rowid, topic FROM episodic WHERE rowid IN ({ph}) ORDER BY rowid",
            rowids).fetchall()
    finally:
        conn.close()
    print(f"{len(rows)} memor{'y' if len(rows) == 1 else 'ies'} stored with hash-fallback "
          f"vectors (no semantics):")
    for r in rows:
        print(f"  #{r['rowid']:<6} {(r['topic'] or '')[:70]}")
    if not args.fix:
        print("\nre-embed them:  python -m engine.reembed --fix")
        return
    n = fix(rowids)
    print(f"\nre-embedded {n} memor{'y' if n == 1 else 'ies'} "
          f"({embed.mode()})")


if __name__ == "__main__":
    main()
