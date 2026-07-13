# DubStudio — Hindi → English Video Dubber

A web app that dubs Hindi videos into English, replacing all Hindi speech with English TTS while preserving background music. Supports multiple character voices using pyvideotrans (github.com/jianchang512/pyvideotrans).

## Run & Operate

- `pnpm --filter @workspace/api-server run dev` — run the Express API server (port 8080)
- `pnpm --filter @workspace/dubbing-app run dev` — run the React frontend (port 22895, preview at `/`)
- `pnpm run typecheck` — full typecheck across all packages
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- Required env: `DATABASE_URL` — Postgres connection string (pre-configured)

## Dubbing Pipeline

The dubbing worker (`artifacts/api-server/dubbing_worker.py`) calls pyvideotrans CLI via `uv run python cli.py` from the cloned repo at `./pyvideotrans/`.

Free providers used (no API keys needed):
- `--recogn_type 0` → faster-whisper (local ASR, Hindi)
- `--translate_type 0` → Google Translate web (free, no API key)
- `--tts_type 0` → Edge-TTS (Microsoft Edge free TTS)
- `--is_separate` → separate vocals from background music

First run: pyvideotrans will install its dependencies via `uv sync` automatically. Whisper models are downloaded on first use (~140MB for `base`, ~1.5GB for `large-v3`).

## Stack

- pnpm workspaces, Node.js 24, TypeScript 5.9
- Frontend: React + Vite (artifacts/dubbing-app)
- API: Express 5 (artifacts/api-server)
- DB: PostgreSQL + Drizzle ORM (`dubbing_jobs` table)
- Dubbing Engine: pyvideotrans (cloned at ./pyvideotrans, uses uv for Python env)
- API codegen: Orval (from OpenAPI spec in lib/api-spec/openapi.yaml)

## Where things live

- `pyvideotrans/` — cloned pyvideotrans repo (the dubbing engine)
- `artifacts/api-server/dubbing_worker.py` — Python worker that calls pyvideotrans CLI
- `artifacts/api-server/src/routes/jobs.ts` — job CRUD + file upload + worker spawn
- `artifacts/api-server/src/routes/voices.ts` — Edge-TTS voice list
- `lib/db/src/schema/jobs.ts` — `dubbing_jobs` table schema
- `lib/api-spec/openapi.yaml` — API contract (source of truth)
- `uploads/` — uploaded video files (created at runtime)
- `jobs/` — per-job output directories with progress.json, result.json, dubbed video

## User Preferences

_Populate as you build._

## Gotchas

- pyvideotrans requires Python 3.10. uv manages this automatically via `.python-version` in the pyvideotrans directory.
- On first dubbing job, uv will sync pyvideotrans dependencies (can take several minutes). Subsequent jobs are faster.
- Whisper models are cached in `~/.cache/huggingface/hub/` after first download.
- Speaker diarization (`--enable_diariz`) requires a HuggingFace token and is NOT used — speaker detection is done via pyvideotrans built-in segmentation.
- The `jobs/` and `uploads/` directories are created at runtime in `process.cwd()` of the api-server.
