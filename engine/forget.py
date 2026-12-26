"""forget.py - Ebbinghaus decay loop (recommended as a nightly cron).

For each memory we recompute ``strength = exp(-dt/tau)``:
  - dt   = days since last recall (or creation)
  - tau  = time constant (days); each recall does tau *= 1.5, so frequently
           recalled memories decay slower
  - smaller strength -> closer to "forgotten"

By default only ``strength`` is updated (reversible). Use ``--purge`` to
actually delete memories below the threshold (and their vector rows).

P1 typology: ``error`` and ``capability`` memories are never purged — their
strength still decays (and recall still refreshes it), but the rows survive.
A lesson forgotten is a lesson relearned the hard way; deleting it from the
DB is how the engine ended up with lessons exiled to hand-maintained notes.

CLI:
  python -m engine.forget                 # decay only
  python -m engine.forget --dry-run       # preview
  python -m engine.forget --purge         # decay + purge weak unprotected memories
"""
import argparse
import math
import os
from datetime import datetime

from . import config, db
from .remember import KINDS  # noqa: F401  (re-export convenience)

# kinds that decay but are never DELETEd by --purge
PROTECTED_KINDS = ("error", "capability")

_SELECT = ("SELECT rowid, ts, topic, summary, strength, tau, "
           "last_recall_ts, created_ts, kind FROM episodic")


def _parse_ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _decide(r, now, threshold, purge, min_age_days):
    """What should happen to one row.

    Returns ``None`` (leave it alone: no parseable timestamp, or younger than
    ``min_age_days``) or ``(new_strength, delta_days, tau_days, kind,
    do_purge)``.
    """
    ref = (_parse_ts(r["last_recall_ts"])
           or _parse_ts(r["created_ts"])
           or _parse_ts(r["ts"]))
    if ref is None:
        return None
    delta_days = (now - ref).total_seconds() / 86400.0
    if delta_days < min_age_days:
        return None
    tau_days = max(r["tau"] or 7.0, 0.001)
    new_strength = math.exp(-delta_days / tau_days)
    kind = r["kind"] or "episode"
    do_purge = bool(purge and new_strength < threshold
                    and kind not in PROTECTED_KINDS)
    return new_strength, delta_days, tau_days, kind, do_purge


def decay_all(threshold=0.05, purge=False, dry_run=False, min_age_days=0):
    """Walk all memories, recompute strength, optionally purge.

    Returns ``{total, decayed, purged, kept}``.

    The whole pass (read + recompute + write + commit) runs inside ONE hold of
    ``db.WRITE_LOCK``. Python's sqlite3 keeps a write transaction open from the
    first UPDATE/DELETE until ``commit()``; taking the lock per row while
    committing after the loop left that transaction open *outside* the lock,
    so other threads took the lock, hit SQLite's write lock and burned the
    whole 5 s ``busy_timeout`` on ``database is locked`` while this loop
    waited for its next turn. Measured before the fix: 4000 rows took 0.09 s
    alone but 231 s with 42 concurrent writes, all 42 of which failed; after
    it the same run takes 0.2 s and every write lands.
    """
    if not os.path.exists(config.db_path()):
        return {"total": 0, "decayed": 0, "purged": 0, "kept": 0}

    conn = db.get_conn()
    now = datetime.now()
    try:
        if dry_run:
            rows = conn.execute(_SELECT).fetchall()
            touched = 0
            for r in rows:
                d = _decide(r, now, threshold, purge, min_age_days)
                if d is None:
                    continue
                touched += 1
                new_strength, delta_days, tau_days, kind, do_purge = d
                tag = ("PROT " if kind in PROTECTED_KINDS
                       else "PURGE" if do_purge else "keep ")
                print(f"  [{tag}] #{r['rowid']:>4}  s {r['strength']:.3f}"
                      f"->{new_strength:.3f}  tau={tau_days:.1f}d  dt={delta_days:.1f}d  "
                      f"{kind:<10}  {(r['topic'] or '')[:40]}")
            return {"total": len(rows), "decayed": 0, "purged": 0,
                    "kept": len(rows) - touched}

        with db.WRITE_LOCK:
            rows = conn.execute(_SELECT).fetchall()
            decayed = purged = kept = 0
            for r in rows:
                d = _decide(r, now, threshold, purge, min_age_days)
                if d is None:
                    kept += 1
                    continue
                new_strength, _, _, _, do_purge = d
                if do_purge:
                    conn.execute("DELETE FROM episodic WHERE rowid = ?", (r["rowid"],))
                    conn.execute("DELETE FROM episodic_vec WHERE rowid = ?", (r["rowid"],))
                    purged += 1
                else:
                    conn.execute("UPDATE episodic SET strength = ? WHERE rowid = ?",
                                 (new_strength, r["rowid"]))
                    decayed += 1
            conn.commit()
        return {"total": len(rows), "decayed": decayed, "purged": purged, "kept": kept}
    finally:
        conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ebbinghaus decay loop (nightly)")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="purge threshold (default 0.05)")
    ap.add_argument("--purge", action="store_true",
                    help="actually delete low-strength memories (default: decay only)")
    ap.add_argument("--dry-run", action="store_true", help="preview, don't write")
    ap.add_argument("--min-age", dest="min_age_days", type=float, default=0,
                    help="only touch memories older than N days (protect new ones)")
    args = ap.parse_args()

    if args.dry_run:
        print(f"=== DRY RUN (threshold={args.threshold}, purge={args.purge}) ===")
    r = decay_all(threshold=args.threshold, purge=args.purge,
                  dry_run=args.dry_run, min_age_days=args.min_age_days)
    if not args.dry_run:
        print(f"total={r['total']} decayed={r['decayed']} "
              f"purged={r['purged']} kept={r['kept']}")
