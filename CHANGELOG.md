# Changelog

All notable changes to this project are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] - 2026-12-29

**Two behaviour changes** (details under *Fixed* / *Changed*, upgrade notes at the end):
- **CORS headers are off by default.** Before, every response carried
  `Access-Control-Allow-Origin: *`, which let any web page read the API and POST to a
  local engine. Set `AME_CORS_ORIGIN=<origin>` (or `*` for the old behaviour) if a
  browser UI on another origin talks to the engine.
- **In `social_update_fan`, omitting `blacklist` now means "leave it as it is."**
  It used to mean "unblock".
- `requires-python` is `>=3.10` (PyPI still said `>=3.9` for 0.5.1; the code already
  assumed it).

### Fixed
- `agent-memory-mcp` without the `[mcp]` extra prints how to install it
  (`pip install 'agent-memory-engine-ljf[mcp]'`) instead of a `ModuleNotFoundError`
  traceback. The entry point ships with the base package; the `mcp` package does not.
- **Concurrent writes no longer fail with `database is locked` during a
  decay pass or a directory lookup.** `forget.decay_all` and `engram.lookup`
  took `WRITE_LOCK` per row but committed only after the loop, so the write
  transaction stayed open outside the lock: other threads took the lock, hit
  SQLite's write lock and burned the whole 5 s `busy_timeout` while the loop
  waited for its next turn. Measured before the fix: 4000 rows decayed in
  0.09 s alone, 231 s with 42 concurrent writes, all 42 of which failed;
  after the fix the same run takes 0.2 s and every write lands. Each
  pass now runs read + write + commit inside ONE lock hold.
- **`--read-only` is actually read-only.** `WRITE_PATHS` missed
  `/letter/write` and `/engram/upsert` (both accepted writes), and
  `GET /engram/lookup` + `GET /bootstrap` bumped the directory's hit
  counters on every call. All POST routes answer 403, the two GETs skip the
  counter, and a read-only server start no longer rebuilds the FTS index.
- **MCP server works against a token-protected engine.** The proxy sent no
  `Authorization` header, so with `AME_API_TOKEN` set every tool failed -
  and the 401 was wrapped as "server not reachable". It now sends
  `Authorization: Bearer $AME_API_TOKEN`, reports HTTP errors with their
  status and the server's own message, and only says "not reachable" on
  transport failures.
- **`social_update_fan` no longer lifts a block on ordinary updates.** The
  tool always sent `blacklist=False`, which the server treats as an explicit
  "unblock"; the flag is now omitted unless the caller sets it (what the
  docstring promised).
- `engine.__version__` was still `0.1.0` while the package was at 0.5.1
  (now in sync - not a version bump). `requires-python` is `>=3.10`, which
  `mcp_server.py` already needed (`X | None` annotations). The `reranker.py`
  docstring no longer mentions a personal machine path.
- `test_migration_adds_kind_column` skipped on every fresh schema, so the
  `kind` migration was never exercised; it now builds a pre-typology table
  and checks the migration for real.
- **`POST /forget` with `{"purge": "false"}` no longer purges.** It was
  `bool(data.get("purge"))` and `bool("false")` is `True`, so a
  string-valued flag (what shells and many clients send) deleted every weak
  memory. Booleans now parse as booleans (`true/false/1/0/yes/no/on/off`);
  a non-numeric `threshold` is a 400, not a 500.
- **500 responses no longer echo the Python traceback.** It exposed file
  paths and source to any caller; the traceback still goes to the server
  log, and `AME_DEBUG_ERRORS=1` puts it back in the body for local
  debugging.
- **The FTS index rebuild is one transaction** (`BEGIN IMMEDIATE`). It used
  to drop the index, recreate it and backfill row by row with autocommit,
  so a failure in the backfill left an empty index with live triggers (every
  memory gone from BM25 until the next start), and a write from another
  process could slip in unindexed between the statements.
- A non-integer `favor` / `favor_delta` / `valence` / `arousal` in a social
  POST is a 400; it used to surface as a 500 from inside `social.py`.
- Fresh databases no longer print `migrated episodic: +kind` at every start
  (the `kind` column is part of `CREATE TABLE`; the additive migration stays
  for databases that predate it).

### Added
- CI: a `test-extras` job installs `.[dev,mcp,jieba]` and fails if any test
  is skipped (the MCP and jieba tests were only ever skipped in CI), plus a
  `lint` job (`ruff check .`; config in `pyproject.toml`).
- `lookup(update_hits=False)` / `build_pack(update_hits=False)` for strictly
  read-only callers; `init_db(rebuild_fts=False)`.
- MCP tools carry behavior hints (`readOnlyHint` / `destructiveHint` /
  `idempotentHint` / `openWorldHint`), all set explicitly so clients that
  gate approvals on them see the truth: four tools are read-only, only
  `engram_upsert` is destructive (a refresh overwrites the state line), and
  `recall` / `engram_lookup` / `bootstrap` are *not* read-only because the
  server updates strength/tau or hit counters on those calls.
- `AME_RECALL_UPDATE=0`: GET /recall stops refreshing strength/tau unless a
  request says `?update=1` (for dashboards and monitoring; default unchanged).
- `AME_TAU_MAX_DAYS`: ceiling for tau in days, `0` = unlimited (default,
  unchanged). Uncapped, ~20 recalls take a 7-day tau past 30 years; with a
  cap, an overgrown tau is pulled back to the cap on its next reinforcement.
- The server prints a warning when it binds a non-loopback address without
  `AME_API_TOKEN` (anyone who can reach the port can rewrite the memories).
- **`python -m engine.reembed`**: finds memories that were stored while the
  embedding model was unavailable - they carry deterministic hash vectors
  and are detected by exact byte comparison with the hash vector of their
  summary - and `--fix` re-embeds them with the loaded model. The server
  prints how many it found at startup once the real model is up.

### Changed
- **No CORS headers by default** (was `Access-Control-Allow-Origin: *`, which
  let any web page in the user's browser read the API and POST to it). The
  bundled dashboard is same-origin and needs none; set `AME_CORS_ORIGIN`
  (an origin, or `*` for the old behavior) for a browser UI on another
  origin.
- README "Concurrency model" now states what actually holds: one server
  process writes; the CLIs are second processes without the in-process lock
  (covered only by the 5 s `busy_timeout`); the MCP proxy never opens the
  DB (it is a stdio-to-HTTP proxy, not the "second process" the text named).
  README and SECURITY.md say what the token is and is not (shared secret,
  no TLS, stdio boundary).
- `.gitignore` also covers SQLite WAL/SHM sidecar files and tool caches.
- **The HTTP handler is split into one method per route** (`do_GET` and
  `do_POST` used to be ~180-line `if` chains). No response changed: a
  characterization test pins the status and JSON keys of every route,
  including its error branches. `WRITE_PATHS` is now derived from the route
  table, so a new POST route cannot be left writable on a read-only server.
- The startup banner lists all routes (it stopped at `/forget` while the
  handler grew), and a test keeps the banner, the module docstring and the
  handler equal.
- Docs caught up with the code: `docs/architecture.md` describes what the
  engine stores now (typed episodic memories, letters, the concept
  directory, social memory) instead of "episodic only"; `docs/design.md`
  covers hybrid recall, the cross-encoder and the tau cap; README (en/zh)
  has the full module map, a "Known limitations" section, a note on what the
  benchmark does not show, and a versioning statement. Tests tie the README
  module list, the config tables and the endpoint list to the code.
- CHANGELOG: a missing `[0.2.0]` entry was reconstructed from the git
  history, and every version heading now has a working link (0.5.0 / 0.5.1
  point at their release commits - they were published without tags).

### Upgrade notes
- Restart MCP clients after upgrading so they reload the tool list: the
  tools gained behavior hints and `social_update_fan`'s `blacklist` is
  optional (omit it to leave a fan's block status unchanged).
- CORS is off by default now. A browser UI on another origin needs
  `AME_CORS_ORIGIN=<its origin>`; `AME_CORS_ORIGIN=*` restores the old headers.
- Python 3.9 is no longer supported (`requires-python >= 3.10`).

## [0.5.1] - 2026-10-28

### Added
- **Cold-start boot pack** (`engine/bootstrap.py`): one call assembles what a
  fresh session reads first — recent letters (narrative arc), directory
  overview, top error lessons, active sibling sessions, plus a proactive
  probe (session-start-scan pattern): the directory is looked up with the
  last stored memory, so returned concepts are relevant to NOW rather than
  globally top-ranked. Compact key:value lines, hard character budget with
  line-then-char trimming, and a CJK-aware token estimate. HTTP:
  `GET /bootstrap?max_chars=3000`; MCP: `bootstrap` (call once at session
  start instead of five assembling calls); CLI: `python -m engine.bootstrap`.

## [0.5.0] - 2026-10-27

The long-term-memory architecture pass: what kind of thing a memory IS now
determines how it forgets; the agent can keep an append-only first-person
history (letters to the future self); and a concept-level directory (engram
layer) with nightly consolidation answers "what do we know about X overall".

### Added
- **Memory typology** (`kind` on every episodic memory):
  `episode | fact | strategy | capability | error`, additive schema
  migration, exposed through `remember()` / `POST /remember` /
  MCP `remember`.
  - Per-kind decay policy: default tau 7 / 30 / 90 / 180 / 365 days.
  - `error` and `capability` memories are **never purged** — lessons were
    being decayed away like ordinary episodes, which is why they ended up
    exiled to hand-maintained notes. `engine.forget` keeps decaying their
    strength but refuses to delete them.
  - Merge promotion: a new memory landing on a near-duplicate row upgrades
    to the stronger kind (rank-up-only) and floors tau at the new kind's
    default. Invalid kinds raise `ValueError` (a lesson stored under the
    wrong type silently loses purge protection — fail loudly instead).
- **Append-only letters mailbox** (`engine/letters.py`): one short
  first-person letter per day to the future self, <=500 chars (rejected,
  never silently truncated). Immutability is structural: `BEFORE
  UPDATE/DELETE` triggers `RAISE(ABORT)` — the past physically cannot be
  rewritten, by design. Reads are oldest-first (narrative order for
  cold-start). HTTP: `POST /letter/write`, `GET /letters`; MCP:
  `letter_write`, `letter_read`; CLI: `python -m engine.letters`.
- **Engram concept directory** (`engine/engram.py`): one row per concept
  with a one-line current-state summary and member memory rowids — the
  missing layer that answers "what do we know about X overall" without
  paging through fragments. A living directory (refresh rewrites state and
  unions members, unlike letters). Confidence: manual registration nudges
  toward 1.0; automated consolidation starts at 0.4 and (via
  `confidence_floor`) can never dilute a manually earned value. Vectors
  embed the concept name only — summary text diluted retrieval in
  production. HTTP: `POST /engram/upsert`, `GET /engram/lookup`, `GET
  /engrams`; MCP: `engram_upsert`, `engram_lookup`; CLI: `python -m
  engine.engram`.
- **Nightly consolidation** (`engine/consolidate.py`): average-linkage
  agglomerative clustering over the last N days (single-link was tried
  first and chained 416/606 memories into one blob on production data),
  LLM cluster naming + conservative kind judging (rank-up-only), engram
  distillation with name-level dedup (folds near-duplicate concept names
  into the incumbent), and an evidence-anchored letter draft (drafts are
  hand-sealed via `letter_write`, never auto-sealed). Per-night cluster
  budget (30) with overflow deferred to the next window. Graceful
  degradation without an LLM. CLI: `python -m engine.consolidate`.
- `include_raw` on recall: `/recall` and `recall()` no longer return each
  memory's full `raw` text — opt in with `?include_raw=1` / CLI `--raw`.
  API callers naively dumping recall JSON into a prompt were one refactor
  away from injecting unbounded text.

### Fixed
- **Unbounded `raw` growth on the dedup-merge path** — merging appended
  `old_raw + new_raw` forever; a hot memory merged hundreds of times grew
  into a token bomb. Raw is now capped at write time (8192 chars, FIFO
  drop of the oldest with a visible truncation marker). `summary` gets a
  hard 500-char cap (long summaries ride along in every injected recall
  result).
- Test isolation: lazy-init domain tables (letters / social / engram) are
  not covered by `init_db(force=True)` and leaked across tests; the
  conftest now drops and re-creates them per test.

### Tests
- Suite grows to 110 (typology, mailbox immutability attacks, size caps,
  engram directory, consolidation mechanics).

## [0.4.0] - 2026-10-25

### Added
- **Social memory layer** (`engine/social.py`): structured audience memory for
  persona agents, layered on the same SQLite file / write lock as episodic
  memories. Purely additive - existing tables and code paths untouched.
  - `social_card` table: per (platform, uid) fan cards with relation tier
    (stranger/fan/regular/friend + manual master/blocked), favor score
    (0-100, auto-maps to tier), impressions & traits logs (last 20 lines).
  - `mood_state` singleton + `mood_event` log: persistent agent mood for
    cross-session emotional continuity (save on exit, restore on wake).
  - API: `init_social / upsert_fan / get_fan / list_fans / bump_favor /
    set_mood / get_mood / recent_mood_events`.
  - HTTP endpoints: `GET /social/fan|fans|mood`, `POST /social/fan|mood`
    (write paths honor read-only mode; `social_writes` metric added).
  - MCP tools: `social_get_fan`, `social_update_fan`, `social_mood`.
  - Tables are created lazily on first social call - deployments that never
    use the layer keep a pristine DB.

## [0.3.1] - 2026-10-20

Install-and-startup reliability pass — fixes reported by a fresh install on a
clean Windows 11 + Python 3.13 machine, plus one hidden regression caught by
the resulting test run.

### Added
- **`embed_device` in `GET /health`** — the device the embedding model actually landed on (`cuda` / `cpu` / `null`), so silent degradation is observable at a glance (see README "Device health").

### Fixed
- **Regression in the device-pin fix (unreleased)**: when the embedding model failed to load on a **CPU-only** machine, the inner `except` swallowed the error and the engine kept running with `mode=sentence-transformers` but `_MODEL=None` — every later `encode()` crashed with `AttributeError` instead of degrading to hash-fallback. The except now re-raises on CPU so the outer handler performs the proper fallback. This was invisible in CI (no sentence-transformers installed there) and broke 30 tests on real ST machines.
- **`mcp` dependency capped to `<2`** — the `[mcp]`/`[all]` extras used `mcp>=1.0` uncapped; pip now resolves mcp 2.x, where `FastMCP` was renamed to `MCPServer`, so `agent-memory-mcp` crashed on startup with `ModuleNotFoundError: mcp.server.fastmcp`. Fresh installs get a working mcp 1.x again (reported on a clean Win11 + Python 3.13 box).
- **First-start "look-dead" fix** — the server banner now prints (with `flush=True`) *before* the embedding model loads, and a loud stdout notice announces the ~2.3GB BGE-m3 download before it starts (progress previously only visible on stderr; a first start looked like an 8-minute hang).
- **Loud hash-fallback warning at startup** — an interrupted `pip install [all]` leaves the engine running on pseudo-random hash vectors with only a subtle hint; the startup banner now prints a full-width `!! WARNING` block with the exact reinstall command (hash-fallback is also still visible via `embed_mode` in `/health` and `/metrics`).
- **Silent CPU fallback** — the embedding model is now loaded with an explicitly pinned device: `cuda` when available, else `cpu` with a loud `WARNING` log; a CUDA failure mid-load retries once on CPU instead of crashing into hash-fallback. Most common trigger: Windows logon-autostart racing the GPU driver (add a ~2 min trigger delay).

## [0.3.0] - 2026-09-09

Hardening & platforms pass — security, concurrency, and Windows are now first-class.

### Added
- **Bearer-token auth** for the HTTP API (`AME_API_TOKEN`, opt-in): when set, every endpoint requires `Authorization: Bearer` — except `/health` and `/metrics`, which stay open for health checks. Constant-time compare, `WWW-Authenticate` on 401. Docker example now publishes to localhost only.
- **`GET /metrics`** endpoint — usage counters (`memories_total`, `recalls_served`, `avg_results_per_recall`, `remember_merges`, `forgets`, `embed_mode`, ...) for lightweight observability.
- **Windows support** — one-line `install.ps1` installer + `windows-latest` in CI (hash-fallback path).
- **Pluggable jieba tokenization** — word-level Chinese BM25 indexing (`[jieba]` extra; per-char fallback stays default); fixes CJK FTS indexing.
- **Cursor MCP integration example** (`examples/cursor/` — mcp.json + agent rules).
- **Auth & concurrency contract documented** in README (when to enable the token, WAL semantics).

### Changed
- Server binds to `127.0.0.1` only by default — nothing outside the machine can reach it unless you explicitly publish further.
- README positioning: "agent-agnostic HTTP memory API, MCP-ready".

### Fixed
- **WAL + `busy_timeout` on every connection** — concurrent readers never block behind a writer; cross-process access (e.g. MCP stdio against the same DB file) degrades gracefully instead of raising `database is locked`. Ships with an N-thread write stress test.
- Engine robustness: validate `k` param, honor read-only mode on recall, auto-repair NULL `tau` rows.

## [0.2.0] - 2026-08-14

_(Reconstructed from the git history `v0.1.1..v0.2.0`; no entry was written
at release time.)_

### Added
- **Docker + one-line installers** (`Dockerfile`, `install.sh`,
  `install.ps1`), the comparison card ("us vs Mem0 vs Zep") and issue
  templates.
- Client-side live demo (Transformers.js + MiniLM) under `docs/demo`,
  deployed to GitHub Pages by a workflow; falls back to hf-mirror.com when
  the Hugging Face host times out.
- Claude Code integration example (`.mcp.json` + `CLAUDE.md` snippet).
- `CONTRIBUTING.md` and `SECURITY.md`.

### Fixed
- Engine robustness: validate the `k` param, honor read-only mode on
  recall, auto-repair NULL `tau` rows.

## [0.1.1] - 2026-07-28

Project "storefront" pass — the repo now shows what it does, not just describes it.

### Docs
- **Architecture diagram**: 4-layer overview (agent host → interface → engine core → storage) with the two-stage retrieve + write pipelines. Reproducible matplotlib source (`docs/make_architecture.py`).
- **Web dashboard screenshot** on the README — recall results, recent memories, and live multi-agent sessions, rendered from `seed_demo` data.
- **Benchmark results surfaced on the README** — nDCG@5 / Recall@5 for pure-vector vs hybrid vs hybrid+reranker, plus per-stage gains.
- **Social preview card** (1200×630) + generator (`docs/make_social_card.py`) for GitHub social preview / OG image.

## [0.1.0] - 2026-07-25

Initial public release. A long-term memory engine for coding agents.

### Added
- **Two-stage retrieval + gating** — wide KNN recall → drop pure noise → rerank by `score = α·strength + (1-α)·relevance` → top-k. Stops semantically-adjacent-but-useless junk polluting the prompt.
- **Hybrid recall** — vector KNN + FTS5 BM25, fused via reciprocal rank fusion (RRF). Catches keyword hits the vector path misses.
- **Cross-encoder precision rerank** (optional) — `bge-reranker-v2-m3` re-scores `(query, candidate)` pairs after fusion. The classic two-stage IR pattern.
- **Ebbinghaus decay** — `strength = exp(-Δt/τ)`, each recall does `τ *= 1.5`. Use-it-or-lose-it, no RL training needed.
- **Web dashboard** — `GET /` serves a single-page HTML UI (recall / recent / active sessions). No new deps.
- **Multi-agent collaboration** — sessions register their task; siblings query `/sessions/active` to see who's doing what. Ships with an opencode plugin reference (`examples/opencode/memory.ts`).
- **MCP server** (stdio) — expose the engine to MCP-capable IDEs (opencode / ZCode / Claude Code).
- **Retrieval benchmark** — 40 coding-agent memories × 24 hand-labeled queries, graded relevance, nDCG@5 / Recall@5 ablation across the three configs.
- **LLM summarization** (optional) — condense each turn into a semantic sentence before embedding. Any OpenAI-compatible endpoint.
- **Single SQLite file** storage via `sqlite-vec` — structured data + vector index in one `.db`, zero ops.
- **CI** (GitHub Actions, pytest) + **Chinese README** (`README-zh.md`).

### Fixed
- Reranker now reranks **all** gated candidates instead of a top-N subset (Recall jumped 0.771 → 0.979).
- Additive schema migration for databases from older versions.
- Serialized DB writes + automatic periodic backups (safe snapshots via SQLite online backup).
- Multi-agent `session_id` tagging to prevent cross-talk between sessions.

<!-- v0.5.0 and v0.5.1 were published without git tags, so their links compare
     the release commits instead of tags (0a0a8d7 = 0.5.0, 9da8c30 = 0.5.1). -->
[Unreleased]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/ljftwq-dev/agent-memory-engine/compare/9da8c30...v0.6.0
[0.5.1]: https://github.com/ljftwq-dev/agent-memory-engine/compare/0a0a8d7...9da8c30
[0.5.0]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.4.0...0a0a8d7
[0.4.0]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ljftwq-dev/agent-memory-engine/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ljftwq-dev/agent-memory-engine/releases/tag/v0.1.0
