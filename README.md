# Agent Memory Engine

[![CI](https://github.com/ljftwq-dev/agent-memory-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ljftwq-dev/agent-memory-engine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-memory-engine-ljf.svg)](https://pypi.org/project/agent-memory-engine-ljf/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

**中文文档：[README-zh.md](README-zh.md)**

![Agent Memory Engine architecture](docs/images/architecture.png)

_Architecture overview — see [docs/architecture.md](docs/architecture.md) for the full breakdown._

![Dashboard](docs/images/screenshots/dashboard.png)

_Web dashboard — recall a query, browse recent memories, and watch live multi-agent sessions._

A **long-term memory engine** for coding agents (opencode / claude-code / any
HTTP-speaking agent). Lets an agent "remember" past sessions across restarts:
each new turn auto-recalls related history, each finished turn auto-stores a new
memory.

> **Why?** Coding agents forget — every new session starts blind, with past
> decisions, fixes, and conventions gone. This engine gives them cheap,
> persistent memory: each turn auto-recalls related history, each finished turn
> auto-stores a new memory.
>
> Inspired by SJTU's [MemRL paper](https://arxiv.org/abs/2601.03192), with an
> engineering tradeoff: borrow its **two-stage retrieval + gating**, drop the
> full RL (dialogue has no clean reward signal - see [design.md](docs/design.md)).

> **Dogfooded hard, not a demo.** The author's daily-driver setup has
> accumulated **3,300+ real memories** across **140+ agent sessions** over
> **4.5 months** of continuous multi-agent use. The hard parts of this design —
> near-dup merging, "semantic anchor" short queries, session isolation — were
> all shaped by that production workload, not a whiteboard.

---

## How it differs (vs Mem0 / Zep)

Most memory layers do **pure semantic recall** - nearest neighbors go straight
into the prompt. This engine is different:

![How it differs — us vs Mem0 vs Zep](docs/images/comparison.png)
_Honest tradeoffs at a glance. We optimize for local, zero-ops, no write-path
LLM cost — pick by your constraint, not by star count._

| Feature | What it buys you |
|---|---|
| **Two-stage retrieval + gating** | Wide KNN recall (15) → drop pure noise → rerank by `score = α·strength + (1-α)·sim` → top-k. **No more "semantically-adjacent-but-useless" junk in your prompt.** |
| **Hybrid recall (vector + BM25)** | Vector KNN for semantic match + FTS5 BM25 for keyword match, fused via RRF. Catches keyword hits the vector path alone would miss. Disable with `AME_HYBRID_ENABLE=0`. |
| **Cross-encoder rerank (optional)** | After hybrid fusion, a cross-encoder (bge-reranker-v2-m3) re-scores `(query, candidate)` pairs for precise relevance — the classic two-stage IR pattern (cheap wide recall → expensive precise rerank). Off by default; gracefully skipped if the model isn't loaded. Enable with `AME_RERANKER_ENABLE=1`. |
| **Multi-agent collaboration** | Sessions register their current task; siblings see "who's doing what" via `GET /sessions/active`. A fast-finishing agent can pick up a sibling's in-progress work without you writing a handoff doc. |
| **LLM summarization** | Optionally condenses each turn into a semantic sentence *before* embedding (better retrieval than raw dialogue). Falls back to raw text if no LLM is configured. |
| **Ebbinghaus decay** | Frequently-recalled memories decay slower (`τ *= 1.5` per recall, optional ceiling `AME_TAU_MAX_DAYS`). Long-unused ones naturally fade. Use-it-or-lose-it, no RL training needed. |
| **Single SQLite file** | Structured data + vector index in one `.db`. No separate vector server, no extra process - just copy the file. |
| **Agent & LLM agnostic** | Plain HTTP. Default embedder is BGE-m3 (local, free); LLM summary uses any OpenAI-compatible endpoint (GLM / OpenAI / Ollama). |

---

## Benchmark

A retrieval-quality ablation on 40 coding-agent memories + 24 hand-labeled
queries (graded relevance). Decay is neutralized so the numbers reflect pure
retrieval/reranking quality. Full method: [`benchmark/README.md`](benchmark/README.md).

| Condition | nDCG@5 | Recall@5 |
|---|---|---|
| pure-vector | 0.842 | 0.875 |
| hybrid (vector + BM25, RRF) | 0.868 | 0.896 |
| **hybrid + cross-encoder rerank** | **0.927** | **0.979** |

Each stage earns its keep:

| step | nDCG@5 gain | Recall@5 gain |
|---|---|---|
| +hybrid (RRF fusion) | +0.026 | +0.021 |
| +reranker (cross-encoder) | +0.059 | +0.083 |

The cross-encoder is the biggest single win — reading `(query, candidate)`
jointly beats encoding them separately, exactly as IR theory predicts.

What this benchmark does not show: 24 hand-labeled queries over 40 memories is
a small sample from one dataset labeled by the author, so differences of a few
hundredths are noise; it needs the real models, so it does not run in CI; and
it measures ranking quality, not latency. The reranker's scores are relative
within a batch (see [Limitations](#known-limitations)).

_Reproduced 2026-07-28 (BGE-m3 + bge-reranker-v2-m3). Run it yourself:
`python benchmark/run_benchmark.py`._

---

## Quick start

> **Live demo (no install):** https://ljftwq-dev.github.io/agent-memory-engine/demo/
> Runs `all-MiniLM-L6-v2` in your browser — real semantic recall over demo data.

**From PyPI:**
```bash
pip install agent-memory-engine-ljf
```

**From source:**
```bash
git clone https://github.com/ljftwq-dev/agent-memory-engine
cd agent-memory-engine
pip install -e ".[all]"        # core + real embeddings + dev deps
cp .env.example .env           # adjust if needed (defaults work out of the box)

python -m engine.server        # start HTTP server (default :8765)
```

**One-line install** (PyPI + extras, no clone needed):
```bash
curl -fsSL https://raw.githubusercontent.com/ljftwq-dev/agent-memory-engine/main/install.sh | bash
```

**Windows** (PowerShell, one line too):
```powershell
irm https://raw.githubusercontent.com/ljftwq-dev/agent-memory-engine/main/install.ps1 | iex
```

**Docker** (isolated server, memory DB persisted to a volume):
```bash
docker build -t agent-memory-engine .
# publish to localhost only; expose further only together with AME_API_TOKEN
docker run -p 127.0.0.1:8765:8765 -v ame-data:/data agent-memory-engine
```

The engine works in two modes:

- **No embedding model installed** → automatic hash-fallback (deterministic,
  reproducible, *no real semantics*). Great for trying the API, bad for recall
  quality. To get real semantics install the `[embed]` extra (BGE-m3).
  Memories stored in this state keep their hash vectors afterwards; once the
  real model is back, `python -m engine.reembed` lists them (the server also
  prints the count at startup) and `--fix` re-embeds them.
- **BGE-m3 installed** → full multilingual semantic embeddings.

Any agent talks to it over HTTP:

```
GET  /health                 service status
GET  /metrics                usage counters (observability)
GET  /recall?q=&k=3          two-stage semantic recall (the core)
GET  /recent?k=5             latest k memories (by time)
GET  /search?q=              keyword LIKE match
GET  /letters?n=3            latest letters, oldest-first
GET  /engram/lookup?q=       concept-directory lookup ("what do we know about X")
GET  /engrams?n=10           concept directory, most confident first
GET  /bootstrap              cold-start pack (letters + directory + lessons + sessions)
GET  /sessions/active        other agents' current tasks
GET  /social/fan             one fan card (?platform=&uid=)
GET  /social/fans            fan cards, most-favored first
GET  /social/mood            current mood + recent mood events
POST /remember               store a memory {topic, summary, raw?, kind?}
POST /forget                 run an Ebbinghaus decay pass {purge?, threshold?}
POST /letter/write           append a letter to the future self
POST /engram/upsert          register/refresh a concept
POST /session/register       announce a session {session_id, task}
POST /session/heartbeat      refresh a session {session_id, progress?, task?}
POST /session/finish         mark a session done {session_id, result?}
POST /social/fan             create/update a fan card
POST /social/mood            set the mood {label, valence?, arousal?}
```

Tuning the gate threshold / pool sizes / decay? Watch usage over time:

```bash
curl -s http://127.0.0.1:8765/metrics
# {"ok": true, "memories_total": 412, "recalls_served": 89,
#  "avg_results_per_recall": 2.7, "remembers": 64, "remember_merges": 9,
#  "forgets": 12, "last_forget_purged": 3, "embed_mode": "...", ...}
```

### Security

The server binds to `127.0.0.1` only — by default nothing outside your machine
can reach it. Whenever you expose it further (Docker publish beyond localhost,
a reverse proxy, a shared host), switch on bearer-token auth:

```bash
export AME_API_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python -m engine.server
curl -s -H "Authorization: Bearer $AME_API_TOKEN" http://127.0.0.1:8765/recall?q=test
```

With `AME_API_TOKEN` set, every endpoint requires the `Authorization: Bearer`
header — except `/health` and `/metrics`, which stay open so health checks
keep working.

The MCP proxy (`agent-memory-mcp`) is a separate process: pass it the same
`AME_API_TOKEN` in the MCP server's `env` block and it forwards the header.
Without it every tool answers `engine HTTP server answered 401 Unauthorized`.

What that token is — and is not: a single shared secret sent as a plain
header. On localhost that is enough; the token is *not* per-user, and HTTP
here has no TLS, so anything beyond localhost belongs behind a TLS reverse
proxy or a tunnel. The MCP proxy speaks stdio, which carries no
`Authorization` at all: its security boundary is the process that launched
it (your IDE). Binding a non-loopback address without a token prints a
warning at startup.

### Read-only mode

`python -m engine.server --read-only` answers 403 to every POST endpoint, and
the GET endpoints that normally write as a side effect (`/recall` refreshes
strength/τ, `/engram/lookup` and `/bootstrap` bump hit counters) become pure
reads — for a dashboard or an inspection port over a DB another process owns.

### Concurrency model

One server process owns the database file. Inside it every write takes a
single in-process lock and commits *inside* that lock, so writers queue and
readers (all threads) never block behind a writer; connections use WAL mode.

The 5 s `busy_timeout` only covers *short* contention from another process:
the CLIs (`python -m engine.remember`, `engine.forget`, ...) are separate
processes that write without that lock. A CLI write that lands while the
server holds the database for longer than 5 s fails with `database is
locked` — nothing is corrupted, retry. Do not run two servers on one file.
The MCP proxy is **not** a second writer: it is a stdio→HTTP proxy and never
opens the database.

(Counters are process-local - they reset on server restart.)

Want LLM summarization? Set `AME_LLM_BASE_URL` + `AME_LLM_API_KEY` in `.env`
(any OpenAI-compatible endpoint). Leave them empty and it's a pure retrieval
engine - still fully usable.

### Device health (GPU vs silent CPU fallback)

`GET /health` reports `embed_device` — the device the embedding model actually
landed on:

| `embed_device` | Meaning | Action |
|---|---|---|
| `cuda` | Normal — GPU fast path (recalls in ~0.1 s) | none |
| `cpu` | Degraded — CUDA was unavailable at load time | restart the server once the system is warm |
| `null` + `embed_mode: hash-fallback` | Model failed to load entirely | check the log, fix the model path |

The loader pins the device explicitly and logs a loud `WARNING` when it falls
back to CPU — degradation is visible in the log and in `/health`, not silent
slowness. A CUDA failure mid-load retries once on CPU explicitly: slow-but-alive
beats dead.

**Windows autostart tip:** if you register the server as a logon task, add a
~2-minute trigger delay. Launching the instant you log in races the GPU driver
and is the most common cause of a CPU-degraded (or CUDA-broken) engine.

Seed some demo data and try it:

```bash
python examples/seed_demo.py
python -m engine.recall "vector search" -k 3
```

---

## Repository layout

```
agent-memory-engine/
├── engine/            core engine
│   ├── config.py      .env / env-var loader (no hardcoded paths)
│   ├── db.py          SQLite + sqlite-vec schema, FTS5 index, sessions, backups
│   ├── embed.py       BGE-m3 embedder + deterministic hash fallback
│   ├── bm25.py        pure-Python BM25 (only when SQLite has no FTS5)
│   ├── tokenize.py    ASCII + CJK tokenization (jieba optional)
│   ├── recall.py      hybrid retrieval + gating + Ebbinghaus rerank (core)
│   ├── reranker.py    optional cross-encoder precision rerank
│   ├── remember.py    store + optional LLM summary + dedup-merge + memory kinds
│   ├── forget.py      Ebbinghaus decay loop (nightly cron)
│   ├── reembed.py     find / repair memories stored by the hash fallback
│   ├── letters.py     append-only letters to the future self
│   ├── engram.py      concept-level directory (engram layer)
│   ├── consolidate.py nightly clustering, retyping, distillation
│   ├── bootstrap.py   cold-start pack
│   ├── social.py      fan cards + persistent mood (persona agents)
│   ├── server.py      stdlib HTTP server + web dashboard
│   └── mcp_server.py  stdio MCP proxy to the HTTP server
├── benchmark/         dataset + metrics + run_benchmark.py
├── examples/          opencode plugin, Claude Code / Cursor MCP configs, seed_demo.py
├── tests/             pytest suite (hash-fallback embedder, temp DBs)
└── docs/              architecture.md, design.md, images, live demo
```

_(A test keeps this list equal to the modules in `engine/`.)_

---

## How the design works (in one paragraph)

**Problem**: pure semantic match causes *context pollution* - "semantically
close" ≠ "useful", so you shovel adjacent junk into the prompt.
**Solution (wide in, strict out)**:
1. **Gate only kills pure noise** (distance > threshold). In hybrid mode, BM25 hits bypass the gate.
2. **Fuse + rerank decides relevance**: in hybrid mode relevance = RRF-fused vector + BM25 rank; otherwise `sim = 1 - distance`. If the cross-encoder reranker is on, it replaces that relevance with a precise `(query, candidate)` score. Final `score = α·strength + (1-α)·relevance`, take top-k.
3. **`strength` is lightweight utility**: Ebbinghaus `exp(-Δt/τ)`, where each
   recall does `τ *= 1.5` (uncapped by default; `AME_TAU_MAX_DAYS` sets a
   ceiling). Frequently-recalled memories stay strong. This
   replaces MemRL's Q-value without needing reward data.
4. **No full RL**: dialogue has no clean reward signal; a fabricated proxy adds
   more noise than the Q-value is worth.

Full writeup: [`docs/design.md`](docs/design.md).

---

## Known limitations

- **Reranker scores are relative.** With the cross-encoder on, its raw scores
  are min-max normalized within each batch, so the best candidate is always
  1.0 — even when nothing in the batch is relevant. The distance gate is what
  keeps noise out; the reranker only orders what survives it.
- **BM25 hits bypass the distance gate** (by design: that is the hybrid
  rescue). A query sharing one common word with an unrelated memory can pull
  it in. Lower `AME_BM25_POOL`, or set `AME_HYBRID_ENABLE=0` to compare.
- **Hash-fallback leaves a mark.** Memories stored while the model was
  unavailable carry pseudo-random vectors; `python -m engine.reembed` finds
  and repairs them once the model is back.
- **One process, one user.** A single server process owns the DB file; the
  token is shared (no per-user auth); other writers are covered only by
  SQLite's 5 s busy timeout (see [Concurrency model](#concurrency-model)).
- **Small benchmark.** See the note under [Benchmark](#benchmark).

---

## Configuration (`.env`)

| Key | Default | Meaning |
|---|---|---|
| `AME_DB_PATH` | `~/.agent-memory/memory.db` | database path |
| `AME_EMBED_MODEL` | `BAAI/bge-m3` | embedding model (local & free) |
| `AME_EMBED_DIM` | `1024` | vector dim (must match the model) |
| `AME_LLM_BASE_URL` | (empty = off) | OpenAI-compatible API base |
| `AME_LLM_API_KEY` | (empty) | LLM key |
| `AME_LLM_MODEL` | `glm-4-flash` | model name for summarization |
| `AME_RECALL_THRESHOLD` | `0.9` | distance gate (larger = looser) |
| `AME_RECALL_POOL` | `15` | stage-A wide recall count |
| `AME_ALPHA` | `0.5` | strength weight in rerank (0..1) |
| `AME_MIN_STRENGTH` | `0.05` | drop memories below this real-time strength |
| `AME_DEDUP_THRESHOLD` | `0.45` | on store, distance ≤ this merges into existing |
| `AME_HYBRID_ENABLE` | `1` | vector + BM25 hybrid recall (0 = vector only) |
| `AME_BM25_POOL` | `15` | stage-A BM25 recall count (hybrid mode) |
| `AME_RERANKER_ENABLE` | `0` | cross-encoder precision rerank after fusion (opt-in) |
| `AME_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | cross-encoder model (multilingual) |
| `AME_RERANKER_POOL` | `0` | how many gated candidates to rerank (0 = all) |
| `AME_BACKUP_ENABLE` | `1` | periodic safe snapshots of the memory DB |
| `AME_BACKUP_INTERVAL_HOURS` | `6` | how often to snapshot |
| `AME_BACKUP_KEEP` | `5` | keep only the newest N backups |
| `AME_SESSION_TIMEOUT_HOURS` | `2` | session goes stale after this long w/o heartbeat |
| `AME_JIEBA_WORDS` | (empty) | comma-separated domain words jieba must keep whole (e.g. `机器学习,因子库`) |
| `AME_RECALL_UPDATE` | `1` | `GET /recall` refreshes strength/τ unless `?update=0` (`0` = reads never reinforce) |
| `AME_TAU_MAX_DAYS` | `0` | ceiling for τ in days (`0` = unlimited, the historical behavior) |
| `AME_CORS_ORIGIN` | (empty) | `Access-Control-Allow-Origin` for a browser UI on another origin; empty = same-origin only, `*` = allow any page |
| `AME_DEBUG_ERRORS` | `0` | `1` = include the Python traceback in HTTP 500 bodies |

---

## Tests

```bash
pip install -e ".[dev,mcp,jieba]"
pytest -q
ruff check .
```

Tests run on the hash-fallback embedder (no model download) so they're fast and
CI-friendly. With only `.[dev]` the MCP and jieba tests are skipped, so CI has
one job that installs every extra and fails if anything is skipped. They cover:
create, exact-match recall, gating, dedup-merge, Ebbinghaus decay, recall-time
reinforcement, vector-dim consistency, hybrid RRF rescue/normalization, the
reranker fallback + mock-promote behavior, memory kinds, letters, the concept
directory, read-only mode, bearer-token auth, write-lock discipline (every
write commits while holding the lock), the HTTP routes' response shapes, and
the MCP proxy.

---

## Versioning

`0.x`: a minor release may change behavior - the CHANGELOG says when; a patch
release only fixes. Changes are recorded under `[Unreleased]` in
[CHANGELOG.md](CHANGELOG.md) before a release, and security fixes land on
`main` and in the next release. Supported versions: the latest release.

---

## License

MIT
