"""Hash-fallback repair: detect memories stored with hash vectors, re-embed.

In this test environment the embedder IS the hash fallback (conftest), so
every stored row is a "hash-embedded" row - which makes detection easy to
check. For the repair path a stand-in "real" model (deterministic hashed
bag-of-words vectors) is installed so the vectors actually change.

Run:  pytest -q tests/test_reembed.py
"""
import hashlib
import re

import numpy as np
import pytest
import sqlite_vec

from engine import db, embed, reembed
from engine.recall import recall
from engine.remember import remember

DIM = 64   # conftest sets AME_EMBED_DIM=64


class _BagOfWords:
    """Deterministic stand-in for a real embedder: hashed bag-of-words."""

    def encode(self, text, normalize_embeddings=True):
        texts = [text] if isinstance(text, str) else list(text)
        out = []
        for t in texts:
            v = np.zeros(DIM, np.float32)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int.from_bytes(hashlib.md5(w.encode()).digest()[:4], "big") % DIM] += 1.0
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.stack(out) if isinstance(text, list) else out[0]

    def get_sentence_embedding_dimension(self):
        return DIM


@pytest.fixture()
def real_embedder():
    """Pretend the real model loaded; restore the singleton afterwards
    (tests may flip it back to the fallback in between)."""
    saved = (embed._MODEL, embed._MODE, embed._DEVICE)
    embed._MODEL, embed._MODE, embed._DEVICE = _BagOfWords(), "sentence-transformers", "cpu"
    yield
    embed._MODEL, embed._MODE, embed._DEVICE = saved


def _use_hash_fallback():
    embed._MODEL, embed._MODE = None, "hash-fallback"


def _vector(rid):
    conn = db.get_conn()
    try:
        return bytes(conn.execute("SELECT embedding FROM episodic_vec WHERE rowid = ?",
                                  (rid,)).fetchone()[0])
    finally:
        conn.close()


def test_every_row_is_hash_embedded_under_the_fallback():
    r1, _ = remember("a", "first hash fallback detection summary")
    r2, _ = remember("b", "second hash fallback detection summary")
    assert sorted(embed.hash_embedded_rowids()) == sorted([r1, r2])


def test_a_real_vector_is_not_flagged(real_embedder):
    remember("a", "stored with a real model summary")
    assert embed.hash_embedded_rowids() == []          # bag-of-words != hash vector
    _use_hash_fallback()
    hashed, _ = remember("b", "stored while the model was down summary")
    assert embed.hash_embedded_rowids() == [hashed]    # exact: only the hash one


def test_fix_refuses_while_still_in_hash_fallback_mode():
    remember("a", "cannot repair without a real model")
    with pytest.raises(SystemExit, match="hash-fallback"):
        reembed.fix(embed.hash_embedded_rowids())


def test_fix_reembeds_detected_rows(real_embedder):
    """Memories stored under the fallback get real vectors; rows that already
    had real vectors are untouched, unknown rowids are ignored."""
    _use_hash_fallback()
    stale, _ = remember("stale", "stored during the outage token zzq")
    embed._MODEL, embed._MODE = _BagOfWords(), "sentence-transformers"   # model is back
    fresh, _ = remember("fresh", "stored with the model back online token wwq")
    assert embed.hash_embedded_rowids() == [stale]
    fresh_before = _vector(fresh)

    assert reembed.fix([stale, 999999]) == 1
    assert embed.hash_embedded_rowids() == []
    assert _vector(fresh) == fresh_before               # not touched
    # both are semantic now: a word-overlapping query reaches both through
    # the vector branch (gate widened on purpose for this check)
    results = recall("stored token", top_k=5, threshold=1.2, hybrid=False)
    assert {r["rowid"] for r in results} == {stale, fresh}


def test_cli_lists_without_fixing(capsys, monkeypatch):
    remember("topic one", "cli listing of hash embedded rows")
    monkeypatch.setattr("sys.argv", ["reembed"])
    reembed.main()
    out = capsys.readouterr().out
    assert "1 memory stored with hash-fallback vectors" in out
    assert "topic one" in out and "python -m engine.reembed --fix" in out
    assert len(embed.hash_embedded_rowids()) == 1          # listing is read-only


def test_fixed_vectors_have_the_configured_dim(real_embedder):
    _use_hash_fallback()
    rid, _ = remember("a", "dimension check after re-embed summary")
    embed._MODEL, embed._MODE = _BagOfWords(), "sentence-transformers"
    assert reembed.fix([rid]) == 1
    blob = _vector(rid)
    assert len(blob) == 4 * embed.dim()
    assert blob != sqlite_vec.serialize_float32(
        embed._hash_encode("dimension check after re-embed summary"))
