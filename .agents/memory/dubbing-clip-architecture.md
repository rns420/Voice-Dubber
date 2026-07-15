---
name: Dubbing pipeline architecture
description: The dubbing pipeline processes the full video in one pass — no clip splitting. Clips were removed July 2026 due to seam artifacts and the clip fallback silently playing original Hindi audio.
---

## Architecture (current — no clips)

**Sequential global phases:**
1. Demucs vocal separation on full video → vocals_16k.wav + bg.wav
2. faster-whisper ASR on full vocals → transcript
3. resemblyzer + K-Means speaker detection → per-segment labels + reference clips
4. Google Translate → English segments

**TTS + stretch phase (sequential TTS, parallel FFmpeg):**
- One shared ChatterBox/XTTS model loaded once in main thread before the loop
- Segments processed one-by-one (TTS serialised via `_tts_inference_lock` inside `tts_clone_segment`)
- Each `time_stretch` (FFmpeg rubberband) submitted to a `ThreadPoolExecutor` immediately after TTS → runs while next TTS call executes
- All dubbed segments collected in timeline order after `_stretch_pool.shutdown(wait=True)`

**Single assembly pass:**
- `assemble_audio_clip_based(dubbed_segs, vid_dur, bg_path, 0.0, final_audio, output_dir)`
- Covers entire video timeline as ONE part — no clip boundaries, no seam artifacts
- Segments have absolute timeline positions; `part_abs_start=0.0`
- Gap windows filled with background music slice; dialogue windows use sidechain ducking

## Stretch quality guard (critical)

**MAX_SLOWDOWN = 1.7×  (TEMPO_FLOOR ≈ 0.588)**

Whisper sometimes groups a long continuous Hindi utterance into one 10–20s segment.
The English TTS generates 5–7s of natural speech for that text.
Without a cap, rubberband stretches at tempo=0.35 (2.86× slowdown) → sounds completely robotic.

Fix in `time_stretch()`: if unclamped ratio < TEMPO_FLOOR, cap at TEMPO_FLOOR,
apply rubberband at that rate, then `apad=whole_dur={target_sec}` to pad the remaining
gap with silence → assembler fills silence with background music automatically.

**Why:** Confirmed on job 1ff1286b, seg 12 (30.0–46.54s): raw TTS 5.78s stretched to 16.54s = 0.35× tempo. Audible as extreme slow-motion robot voice.

## Key decisions

**Why clips were removed:**
- Clips required a per-clip fallback that used original Hindi audio on any clip failure
- Old `_tts_lock` was never defined → NameError → every clip failed → whole video played Hindi
- Clip seams created audible artifacts in the assembled audio
- No real parallelism benefit: TTS was serialized anyway; only FFmpeg was parallel (preserved via stretch pool)

**Why one shared TTS model (not per-thread):**
- ChatterBox ≈ 2-4 GB; loading N copies for N workers stacks RAM and creates 20+ min load hang
- `_model_load_lock` prevents concurrent downloads; `_tts_inference_lock` serialises inference
- Real parallelism: FFmpeg stretch/mix via `_stretch_pool` overlaps with TTS on the next segment

**Why log() writes to worker.log:**
- The Python worker prints to stdout captured by the Node.js subprocess — never persisted
- Set `LOG_FILE = output_dir/worker.log` at the top of `run_dubbing()` so every log() call
  also appends to disk → debuggable after job completes
