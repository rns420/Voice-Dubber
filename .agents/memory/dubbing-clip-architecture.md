---
name: Dubbing clip-based parallel architecture
description: The dubbing pipeline splits the video into short clips early and processes them in parallel — replaces the old 60s sequential "parts" approach.
---

## Architecture (as of July 2026)

**Global sequential phase** (needs full audio for consistency):
1. Demucs vocal separation on full video → vocals_16k.wav + bg.wav
2. faster-whisper ASR on full vocals → transcript
3. resemblyzer + K-Means speaker detection → per-segment labels + reference clips
4. Google Translate → English segments

**Parallel clip phase** (`ThreadPoolExecutor`, `MAX_WORKERS = cpu_count//2`, capped at 4):
- Segments grouped into ~9s clips by `_group_into_clips(translated, CLIP_S=9.0)`
- Each clip runs `_process_clip()`: TTS → FFmpeg rubberband stretch → `assemble_audio_clip_based` mix
- TTS calls serialized via `_tts_lock` (ChatterBox not thread-safe)
- FFmpeg subprocesses (stretch, mix) run fully in parallel across workers
- Clip fallback: failed clip → original Hindi audio slice; rest of video unaffected

**Concat phase**: `ffmpeg -f concat` in timestamp order → final_audio.wav → mux with video

## Key decisions

**Why threads not processes:**
- ChatterBox loaded once in main thread, shared (no N×4GB RAM)
- GIL released during torch inference and FFmpeg subprocess calls
- No IPC overhead

**Why `_tts_lock` not a Semaphore(N):**
- ChatterBox is not thread-safe (shared PyTorch buffers)
- Only FFmpeg work benefits from parallelism — that happens outside the lock

**Why ~9s clips:**
- Matches typical spoken sentence length
- TTS fills the slot naturally (stretch ratio near 1×)
- rubberband handles residual ±30% cleanly

**Why:** Old 60s "parts" created segments where the Hindi speaker took 30s for one utterance → English TTS only 14s → 2× stretch → bad quality even with rubberband. Short clips eliminate this structurally.
