# Architecture

![Agent Memory Engine architecture](images/architecture.png)

## What the engine stores

The engine implements the **episodic** layer of the classic agent memory
model, plus a few thin layers that live *on top of* episodic memories and
would otherwise be hand-maintained notes. The other layers stay outside this
repo (in your agent's host):

| Layer | What | Where in this engine |
|---|---|---|
| **Working memory** | The current turn's context window | Not stored - that's the agent host's job |
| **Episodic memory** | "What happened in past sessions", typed by `kind` (`episode` / `fact` / `strategy` / `capability` / `error`) | **`episodic` table - the core.** `kind` sets the decay policy: default tau 7 / 30 / 90 / 180 / 365 days, and `error` + `capability` memories are never purged |
| **Narrative history** | First-person letters from today's self to tomorrow's | `letters` - append-only (`BEFORE UPDATE/DELETE` triggers abort), <= 500 chars each |
| **Concept directory** | "What do we know about X, overall": one row per concept with a current-state summary and its member rowids | `engram` + `engram_vec` - a *living* index (refresh rewrites the state line), embedded on the concept name only |
| **Social memory** | Fan cards and a persistent mood, for persona agents | `social_card`, `mood_state`, `mood_event` |
| **Collaboration** | Which agent session is doing what right now | `session` (heartbeat-based) |
| **Semantic memory** | Structured facts / knowledge base | Out of scope; point your agent at any KB (Obsidian, Notion, a vector DB...) |
| **Procedural memory** | Skills / how-to (your `skills/` files) | Out of scope; the agent's filesystem |

The engine is not a general knowledge base on purpose: episodic memory is
the core, and every other layer is an index or a narrative *over* it.

## Storage layout

A single SQLite database file holds everything. Core tables are created at
startup; the domain tables (letters, engram, social) are created lazily on
first use, so a deployment that never touches them keeps a pristine DB.

```
memory.db
├── episodic          (table)      topic / summary / raw / strength / tau /
│                                  last_recall_ts / created_ts / session_id / kind
├── episodic_vec      (vec0)       FLOAT[dim] embedding, joined by rowid
├── episodic_fts      (fts5)       BM25 index over topic + summary, kept in
│                                  sync by triggers; rebuilt in one transaction
│                                  on every (non-read-only) server start
├── session           (table)      active agent sessions
├── letters           (table, lazy) append-only mailbox
├── engram            (table, lazy) concept directory
├── engram_vec        (vec0, lazy) concept-name embeddings
└── social_card, mood_state, mood_event (tables, lazy)
```

`sqlite-vec` provides the `vec0` virtual table and KNN via
`WHERE embedding MATCH ? AND k = N`. No separate vector server, no extra
process - copy the `.db` file and you have the whole memory.

Schema changes are **additive only** (`ALTER TABLE ... ADD COLUMN` in
`db._migrate_episodic`): a database written by an older version keeps
opening.

## Module map

```
config.py      reads .env / env vars; every knob lives here (no hardcoded paths)
db.py          connection + schema init + additive migration; vec0 + FTS5; sessions; backups
embed.py       singleton embedder (BGE-m3 by default); deterministic hash fallback + repair scan
bm25.py        pure-Python BM25, only when SQLite has no FTS5
tokenize.py    ASCII + CJK tokenization (word-level with the optional jieba extra)
recall.py      hybrid retrieval + gating + RRF fusion + Ebbinghaus rerank     [the core]
reranker.py    optional cross-encoder (bge-reranker-v2-m3); lazy, graceful fallback
remember.py    store + optional LLM summary + dedup-merge + memory kinds
forget.py      nightly decay loop; optional purge of weak, unprotected memories
reembed.py     find and re-embed memories stored by the hash fallback
letters.py     append-only letters to the future self
engram.py      concept-level directory (lookup, upsert, overview)
consolidate.py nightly clustering, rank-up-only retyping, engram distillation
bootstrap.py   cold-start pack: letters + directory + error lessons + sessions
social.py      fan cards + persistent mood
server.py      stdlib HTTP server + web dashboard
mcp_server.py  stdio MCP proxy to the HTTP server (never opens the DB)
```

## Retrieval pipeline

```
query
  │
  ├── Stage A (wide recall) ──┐
  │     vector KNN (pool=15)  │── candidates (~dozens)
  │     BM25/FTS5 (pool=15)   │     each with distance + keyword rank
  │                           │
  ├── Gate : drop distance > threshold (BM25 hits bypass)
  │
  ├── Fuse : RRF merges vector + BM25 rankings -> rrf in [0,1]
  │
  ├── Rerank (optional) : cross-encoder re-scores (query, candidate)
  │                        pairs -> replaces rrf with a precise score
  │                        (off by default; skipped if model unavailable)
  │
  └── Score : score = alpha*strength + (1-alpha)*relevance ; take top-k
              strength_now = exp(-dt/tau)   (real-time Ebbinghaus decay)
```

A recall has a side effect unless `update=false` (or the server runs with
`--read-only` / `AME_RECALL_UPDATE=0`): every returned memory gets
`last_recall_ts = now`, `strength = 1.0` and `tau *= 1.5` (capped by
`AME_TAU_MAX_DAYS` when set). That is the use-it-or-lose-it design.

## Writes and concurrency

One server process owns the database file. Inside it, **every write takes a
single in-process lock (`db.WRITE_LOCK`) and commits inside that lock**, so
writers queue and readers never block (WAL mode). The lock is per process:
the CLIs (`python -m engine.remember`, ...) are second processes and rely
only on SQLite's 5 s `busy_timeout`. The MCP proxy is not a writer - it is a
stdio-to-HTTP proxy and never opens the database.

## Data flow (one turn)

```
user message
   │
   ▼
agent plugin ──► GET /recall?q=<user msg>  ──► engine
                                                  │  Stage A: KNN + BM25
                                                  │  Gate   : drop distance > threshold
                                                  │  Fuse   : RRF
                                                  │  Score  : strength + relevance, top-k
                                                  ▼
agent plugin ◄── returns related memories
   │
   │ injects memories into system prompt
   ▼
LLM answers
   │
   ▼
session idle ──► POST /remember {topic, summary, kind?}  ──► engine stores
                                                             (dedup-merge or create;
                                                             optional LLM summary first)
```

## Why SQLite + sqlite-vec

- **Zero ops**: one file, no server process (vs Chroma / Qdrant / Milvus).
- **Good enough at this scale**: episodic memory for a personal agent is
  hundreds to low-thousands of rows, not millions. SQLite handles that trivially.
- **Portable**: the entire memory is a single copyable `.db` file.
- **Upgrade path**: if you outgrow it, swap `db.py` for a Postgres+pgvector
  backend without touching `recall.py` / `remember.py`.
