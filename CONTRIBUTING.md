# Contributing

Thanks for your interest in improving agent-memory-engine! This is a small
project, but contributions are welcome — bug reports, fixes, docs, benchmark
cases, and new integration examples all help.

## Reporting bugs / suggesting features

Open an [issue](https://github.com/ljftwq-dev/agent-memory-engine/issues). A
good report includes: what you did, what you expected, what happened, and the
engine version (check `GET /health` or `python -c "from engine import config; print(config.db_path())"`).

## Development setup

```bash
git clone https://github.com/ljftwq-dev/agent-memory-engine
cd agent-memory-engine
pip install -e ".[all]"        # core + real embeddings + reranker + dev deps
cp .env.example .env           # defaults work out of the box
pytest -q                      # should be green before you start
ruff check .                   # lint (config in pyproject.toml)
```

Tests run on the hash-fallback embedder (no model download), so they're fast
and CI-friendly. Install `.[dev,mcp,jieba]` to run the tests behind the
optional extras too - with only `.[dev]` they are skipped (CI has one job
that installs everything and fails on any skip).

## Pull requests

1. Fork → feature branch (`feat/...`, `fix/...`, `docs/...`).
2. Keep commits focused; follow the existing
   [Conventional Commits](https://www.conventionalcommits.org/) style
   (`feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `test:`, ...). The repository's
   commit messages are in English.
3. Add or update tests for behavior changes. New tests use `tmp_path` or the
   temp DB from `conftest.py` - never a real `~/.agent-memory` database.
4. Make sure `pytest -q` and `ruff check .` pass locally.
5. Update `CHANGELOG.md` under `[Unreleased]` - and say why, not only what.
6. Open a PR describing **what** and **why** (link any related issue).

## Code style

- Python: PEP 8; type hints welcome where they aid clarity. `ruff check .`
  (rules `E,F,W,I,B,UP,C4`, line length 100) is the lint gate; target is
  Python 3.10+.
- Keep the engine dependency-light (stdlib first; heavy models stay optional
  behind the `[embed]` / `[reranker]` extras).
- Every config knob lives in `engine/config.py` - no hardcoded paths or
  secrets - and is listed in both READMEs and `.env.example`
  (`tests/test_docs.py` checks that).
- Schema changes are additive and go through `db._migrate_episodic`: an
  existing database must keep opening.
- Every write path holds `db.WRITE_LOCK` and commits inside it
  (`tests/test_concurrency.py` sweeps all of them).
- Secrets never go in code.

## Adding to the benchmark

The benchmark lives in `benchmark/`. Memories and queries are plain Python
lists in `dataset.py` — append and re-run `python benchmark/run_benchmark.py`.
Hand-labeled graded relevance (2 = highly relevant, 1 = partial) is what makes
the numbers meaningful, so label carefully.
