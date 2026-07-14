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

**Timeout guards:**
- Whisper: `_run_whisper_safe()` runs generator in thread, timeout = max(300s, 6× chunk duration)
- TTS inference: `_TTS_INFERENCE_TIMEOUT = 180s` per segment via ThreadPoolExecutor future
- edge-tts: `asyncio.wait_for(..., timeout=45)`
