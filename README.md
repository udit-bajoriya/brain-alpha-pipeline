# WorldQuant BRAIN Hybrid Alpha-Mining Pipeline

Native macOS (Apple Silicon 16 GB Unified Memory) implementation of the WorldQuant BRAIN Regular + Power Pool alpha-mining pipeline.

## Key Components (Phase 1)

- **PostgreSQL 16 + Region-Partitioned Parquet Store** (`src/db/`): Normalized metadata ledger, lineage, dedup partial unique index, and NaN-safe daily return correlation store.
- **Canonical FastExpr AST Engine** (`src/ast_engine/`): Single-expression lexer/parser, commutative & `A - B` / `B - A` sign-absorption canonicalizer, post-wrap Power Pool validator (`<= 8` ops, `<= 3` non-grouping fields), `trade_when` guard, and deterministic field/lookback slot expander.
- **Resilient BRAIN API Gateway & Theme Sync** (`src/gateway/`, `src/mining/theme_sync.py`): Shared `httpx.AsyncClient` + `asyncpg`, Persona biometric auto-open & bounded 600s polling (`reauth`/`resume`), multi-sim packing with smart `400` bisect & async per-child handling, correlation `202` cooldowns, and `ThemeSyncManager` with canary verification & 48h expiry guard.
- **Local Ollama Client & Bake-Off** (`src/llm/`, `src/cli/brainctl.py`): Static `num_ctx 4096` (`think: false`), `brain-bonsai` vs `brain-gemma` bakeoff (`brain-local` alias), bootstrapper (`sync-fields`, `sync-alphas`, `themes sync`, `seed-blueprints`), and `caffeinate -is` soak worker.

## Quickstart

```bash
cd "/Users/uditbajoriya/Desktop/worldquant/brain-alpha-pipeline"
source .venv/bin/activate
cp config/.env.example .env
brainctl init-db
brainctl bakeoff
pytest
```
