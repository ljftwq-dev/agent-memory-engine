"""config.py - centralize all settings (read from .env / env vars).

No hardcoded paths / secrets. Every user-specific knob comes from here.

Env var convention: prefix ``AME_`` (e.g. ``AME_DB_PATH``).
A lightweight .env loader is bundled so users don't need python-dotenv.
"""
import os

DEFAULTS = {
    "DB_PATH": os.path.join(os.path.expanduser("~"), ".agent-memory", "memory.db"),
    "API_TOKEN": "",            # empty = HTTP auth disabled; set to require Bearer token
    "EMBED_MODEL": "BAAI/bge-m3",
    "EMBED_DIM": "1024",
    "LLM_BASE_URL": "",          # empty = LLM summarization disabled
    "LLM_API_KEY": "",
    "LLM_MODEL": "glm-4-flash",
    "RECALL_THRESHOLD": "0.9",   # distance upper bound (larger = looser gate)
    "RECALL_POOL": "15",         # stage-A wide recall count (vector path)
    "ALPHA": "0.5",              # strength weight in rerank score
    "MIN_STRENGTH": "0.05",
    "DEDUP_THRESHOLD": "0.45",   # distance <= this => merge into existing memory
    "HYBRID_ENABLE": "1",        # 1 = vector+BM25 hybrid recall, 0 = vector only
    "BM25_POOL": "15",           # stage-A BM25 recall count (hybrid mode)
    "RERANKER_ENABLE": "0",      # 1 = cross-encoder precision rerank after hybrid fusion
    "RERANKER_MODEL": "BAAI/bge-reranker-v2-m3",   # multilingual cross-encoder
    "RERANKER_POOL": "0",        # how many fused candidates to rerank (0 = all)
    "BACKUP_ENABLE": "1",        # 1 = periodic safe snapshots of the memory DB
    "BACKUP_INTERVAL_HOURS": "6",  # how often to snapshot
    "BACKUP_KEEP": "5",          # keep only the newest N backups
    "SESSION_TIMEOUT_HOURS": "2",  # session goes stale after this long w/o heartbeat
    "JIEBA_WORDS": "",            # comma-separated extra words for jieba (domain terms)
    "RECALL_UPDATE": "1",         # 1 = GET /recall refreshes strength/tau unless ?update=0
    "TAU_MAX_DAYS": "0",          # cap for tau (days); 0 = unlimited
    "CORS_ORIGIN": "",            # Access-Control-Allow-Origin; empty = none, "*" = old
    "DEBUG_ERRORS": "0",          # 1 = include the Python traceback in HTTP 500 bodies
}

_loaded = False


def _load_dotenv():
    """Minimal .env parser (no python-dotenv dependency)."""
    candidates = []
    env_override = os.environ.get("AME_ENV_FILE")
    if env_override:
        candidates.append(env_override)
    candidates.append(os.path.join(os.getcwd(), ".env"))
    for env_path in candidates:
        if not env_path or not os.path.isfile(env_path):
            continue
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                os.environ.setdefault(key, val)
        return


def _ensure():
    global _loaded
    if not _loaded:
        _load_dotenv()
        _loaded = True


def get(key, default=None):
    """Read AME_{KEY} env var > DEFAULTS[key] > default."""
    _ensure()
    env_key = "AME_" + key
    val = os.environ.get(env_key)
    if val is not None and val != "":
        return val
    return DEFAULTS.get(key, default)


def db_path():
    return get("DB_PATH")


def api_token():
    """Optional bearer token protecting the HTTP API (AME_API_TOKEN).

    Empty (default) = auth disabled, which is fine for the default
    localhost-only bind. When set, every request must carry
    ``Authorization: Bearer <token>`` — except /health and /metrics,
    which stay open so health checks keep working.
    """
    return get("API_TOKEN")


def embed_model():
    return get("EMBED_MODEL")


def embed_dim():
    return int(get("EMBED_DIM"))


def llm_base_url():
    return get("LLM_BASE_URL")


def llm_api_key():
    return get("LLM_API_KEY")


def llm_model():
    return get("LLM_MODEL")


def llm_enabled():
    return bool(llm_base_url() and llm_api_key())


def recall_threshold():
    return float(get("RECALL_THRESHOLD"))


def recall_pool():
    return int(get("RECALL_POOL"))


def alpha():
    return float(get("ALPHA"))


def min_strength():
    return float(get("MIN_STRENGTH"))


def dedup_threshold():
    return float(get("DEDUP_THRESHOLD"))


def hybrid_enable():
    return get("HYBRID_ENABLE") in ("1", "true", "yes", "on")


def bm25_pool():
    return int(get("BM25_POOL"))


def reranker_enable():
    return get("RERANKER_ENABLE") in ("1", "true", "yes", "on")


def reranker_model():
    return get("RERANKER_MODEL")


def reranker_pool():
    return int(get("RERANKER_POOL"))


def backup_enable():
    return get("BACKUP_ENABLE") in ("1", "true", "yes", "on")


def backup_interval_hours():
    return float(get("BACKUP_INTERVAL_HOURS"))


def backup_keep():
    return int(get("BACKUP_KEEP"))


def session_timeout_hours():
    return float(get("SESSION_TIMEOUT_HOURS"))


def recall_update_default():
    """Whether GET /recall refreshes strength/tau when the request does not
    say (``?update=0/1``). On by default - that reinforcement is the
    use-it-or-lose-it design. Turn it off for a deployment where recall
    traffic is not "the agent using a memory" (monitoring, dashboards)."""
    return get("RECALL_UPDATE") in ("1", "true", "yes", "on")


def tau_max_days():
    """Upper bound for tau in days; 0 (default) means unlimited.

    Every recall multiplies tau by 1.5 and nothing capped it, so a memory
    recalled ~20 times kept a tau of years and effectively never faded."""
    return max(float(get("TAU_MAX_DAYS")), 0.0)


def cors_origin():
    """Value for ``Access-Control-Allow-Origin``, or None for no CORS header.

    Empty (default) = same-origin only: the server is a localhost API, and
    with ``*`` any web page the user visits could read it and POST to it.
    The bundled dashboard is served from this origin and needs no CORS.
    Set an origin such as ``http://localhost:3000``, or ``*`` for the
    previous behavior."""
    return (get("CORS_ORIGIN") or "").strip() or None


def debug_errors():
    """1 = echo the Python traceback in HTTP 500 bodies (local debugging).
    Off by default: it exposes file paths and source to the caller."""
    return get("DEBUG_ERRORS") in ("1", "true", "yes", "on")


def jieba_words():
    """Extra domain words to register in jieba (AME_JIEBA_WORDS, comma-separated).

    e.g. AME_JIEBA_WORDS="机器学习,因子库,回补" makes those terms single
    word-level tokens even if jieba's stock dictionary splits them.
    """
    return [w.strip() for w in get("JIEBA_WORDS", "").split(",") if w.strip()]
