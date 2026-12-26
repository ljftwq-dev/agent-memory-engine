"""embed.py - shared embedding provider.

Design:
- Singleton model (loaded once on first call, then reused -> low memory).
- Default: BGE-m3 (``BAAI/bge-m3``)
    * multilingual (incl. Chinese), 1024-dim
    * first call downloads to ~/.cache/modelscope or ~/.cache/huggingface
    * local & free, runnable on CPU
- Hash-based fallback: if the model fails to load, a deterministic
  pseudo-random vector is produced from the text hash. The same text always
  yields the same vector (reproducible), so the pipeline still runs end-to-end
  in dev/test environments without the real model. It has NO semantic power.
"""
import hashlib
import os
import threading

import numpy as np

from . import config

_MODEL = None
_MODE = None
_DEVICE = None
_LOAD_LOCK = threading.Lock()


def _local_modelscope_path(model_name):
    """Resolve a model to its local ModelScope snapshot dir without network.

    Layout: {MODELSCOPE_CACHE}/models/{ns}--{name}/snapshots/{rev}/
    Returns the revision dir path if it has config.json, else None.
    """
    cache = os.environ.get("MODELSCOPE_CACHE")
    if not cache:
        return None
    ns_name = model_name.replace("/", "--")
    snap_root = os.path.join(cache, "models", ns_name, "snapshots")
    if not os.path.isdir(snap_root):
        return None
    try:
        revs = sorted(os.listdir(snap_root))
    except OSError:
        return None
    ordered = (["master"] if "master" in revs else []) + [r for r in revs if r != "master"]
    for rev in ordered:
        cand = os.path.join(snap_root, rev)
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    return None


def _load_model():
    global _MODEL, _MODE
    if _MODE is not None:          # fast path: already attempted (no lock)
        return
    # Double-checked locking: under ThreadingHTTPServer two concurrent recalls
    # could both miss the fast path and load the model twice. The lock makes
    # the (expensive) load happen exactly once across threads.
    with _LOAD_LOCK:
        if _MODE is not None:      # re-check under the lock
            return
        model_name = config.embed_model()
        global _DEVICE
        try:
            from sentence_transformers import SentenceTransformer
            path = _local_modelscope_path(model_name)
            if path:
                print(f"[embed] local cache hit: {path}", flush=True)
            else:
                # Loud stdout notice BEFORE the (possibly minutes-long) download:
                # snapshot_download progress only goes to stderr, so without this
                # a first start on a fresh box looks like a hang.
                print(f"[embed] no local cache - downloading {model_name} "
                      f"(~2.3GB), first start can take several minutes", flush=True)
                try:
                    from modelscope import snapshot_download
                    path = snapshot_download(model_name)
                except Exception:
                    path = model_name  # SentenceTransformer falls back to HF hub
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                print("[embed] WARNING: CUDA not available at load time "
                      "(driver race? GPU busy?) - running on CPU, recalls will be slow")
            try:
                _MODEL = SentenceTransformer(path, device=device)
            except Exception as dev_err:
                if device == "cuda":
                    print(f"[embed] WARNING: CUDA load failed ({dev_err}); "
                          "falling back to CPU explicitly")
                    device = "cpu"
                    _MODEL = SentenceTransformer(path, device="cpu")
                else:
                    # CPU load failed too - re-raise so the outer handler can
                    # degrade to hash-fallback instead of continuing with
                    # _MODEL=None while claiming mode=sentence-transformers.
                    raise
            _DEVICE = device
            _MODE = "sentence-transformers"
            print(f"[embed] loaded {model_name} (mode={_MODE}, device={_DEVICE})")
        except Exception as e:
            _MODEL = None
            _MODE = "hash-fallback"
            _DEVICE = None
            print(f"[embed] WARNING: model load failed: {e}")
            print("[embed] falling back to hash pseudo-embedding (no semantics)")


def encode(text):
    """Encode a string into a vector (default 1024-dim), np.float32."""
    _load_model()
    if _MODE == "sentence-transformers":
        vec = _MODEL.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)
    return _hash_encode(text)


def encode_batch(texts):
    """Batch encode (faster). Returns (N, dim) np.float32."""
    _load_model()
    if _MODE == "sentence-transformers":
        vecs = _MODEL.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)
    return np.stack([_hash_encode(t) for t in texts])


def _hash_encode(text, dim=None):
    """Deterministic pseudo-random vector: same text -> same vector, no semantics.

    For fallback use only.
    """
    dim = dim or config.embed_dim()
    h = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(h[:4], "big")   # 32-bit seed for np RandomState
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def hash_embedded_rowids():
    """Rowids whose stored vector is exactly the hash-fallback vector of their
    summary - memories stored while the real model was unavailable (the
    interrupted-install case). They sit in the index as noise: no semantic
    neighbors, only BM25 can find them. Exact byte comparison, so a real
    embedding is never mistaken for one.

    Read-only. Feeds the startup warning and ``python -m engine.reembed``.
    """
    import sqlite_vec

    from . import db

    conn = db.get_conn()
    try:
        rows = conn.execute(
            "SELECT e.rowid AS rowid, e.summary AS summary, v.embedding AS embedding "
            "FROM episodic e JOIN episodic_vec v ON v.rowid = e.rowid").fetchall()
    finally:
        conn.close()
    hits = []
    for r in rows:
        blob = r["embedding"]
        dim = len(blob) // 4
        if blob == sqlite_vec.serialize_float32(_hash_encode(r["summary"], dim)):
            hits.append(r["rowid"])
    return hits


def dim():
    """Actual vector dim: read from the loaded model, else the configured default."""
    if _MODEL is not None:
        try:
            return _MODEL.get_sentence_embedding_dimension()
        except Exception:
            pass
    return config.embed_dim()


def mode():
    _load_model()
    return _MODE


def device():
    """Device the embedding model actually landed on ('cuda'/'cpu'/None).

    Exposed via /health so degradation (silent CPU fallback) is observable.
    """
    _load_model()
    return _DEVICE


if __name__ == "__main__":
    print(f"mode: {mode()}")
    print(f"dim: {dim()}")
    v1 = encode("how to optimize a momentum factor")
    v2 = encode("how to optimize a momentum factor")
    v3 = encode("the weather is nice today")
    print(f"v1 shape: {v1.shape}, dtype: {v1.dtype}")
    print(f"same text same vec: {np.allclose(v1, v2)}")
    print(f"cos(v1, v3) = {float(v1 @ v3):.4f}  (near 0 = unrelated)")
