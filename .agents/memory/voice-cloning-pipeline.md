---
name: Voice cloning pipeline
description: How the Hindi→English dubbing worker does voice cloning, package install constraints on NixOS/Replit
---

## Rule
All Python packages for the dubbing worker must be installed into the dedicated venv at
`artifacts/api-server/.venv` using `uv pip install --python .venv/bin/python`.
System pip (`pip3 install`) is blocked on NixOS Replit (PEP 668 externally-managed).

**Why:** Replit uses NixOS. pip cannot install to the system Python without `--break-system-packages` (risky). uv manages isolated venvs cleanly.

**How to apply:** Any new Python dependency for the dubbing worker must be installed via:
```bash
uv pip install --python /home/runner/workspace/artifacts/api-server/.venv/bin/python <pkg>
```
The Node.js job runner auto-detects the venv python: if `.venv/bin/python` exists, it uses it; otherwise falls back to `python3`.

## Installed packages (venv)
- torch 2.13.0+cpu (CPU-only, from https://download.pytorch.org/whl/cpu)
- TTS (Coqui XTTS v2) — voice cloning model, downloads ~1.9GB on first job run
- resemblyzer — speaker embedding for per-speaker detection
- scikit-learn — K-means clustering for speaker grouping  
- soundfile — audio I/O
- faster-whisper — Hindi ASR (same as pyvideotrans uses)
- edge-tts — fallback TTS if XTTS fails
- requests — Google Translate free web API

## Pipeline stages (dubbing_worker.py)
1. extracting — FFmpeg: get audio WAV + background separation
2. transcribing — faster-whisper on 16kHz mono
3. detecting_speakers — resemblyzer embeddings → K-means clusters
4. extracting_refs — best 10–30s reference clip per speaker saved to `ref_speaker_N.wav`
5. translating — Google Translate free (batched, 5/call, 0.3s sleep)
6. cloning_voices — Coqui XTTS v2 with `speaker_wav=ref_speaker_N.wav` per segment
7. assembling — FFmpeg adelay timeline + optional background mix + video mux

## Fallback
Cloning order per segment is ChatterBox → XTTS-v2 → generic edge-tts voice (last resort only, with 2 retries per cloning engine before giving up). `result.json` records `segments_cloned` vs `segments_fallback` so the UI can show how many lines actually used the real speaker's voice.

## Batched translation must verify segment count after split
`deep_translator`/Google Translate can mangle a custom separator inserted between batched segments (drop it, alter spacing/punctuation around it, or merge short lines) — this silently produced an empty translated line that then skipped voice-cloning entirely for that segment, with no error raised anywhere.
**Why:** found via an end-to-end test job — `segments_total` didn't match `segments_cloned + segments_fallback`, tracing back to a batch where the split delimiter count didn't match the input count.
**How to apply:** after splitting a batch-translated response, always verify `len(parts) == len(input_batch)`; if not, retranslate that batch's segments individually rather than assuming positional alignment held.

## Known-broken engine: XTTS-v2 import fails in this venv
`TTS==0.22.0` (Coqui) imports `BeamSearchScorer` from `transformers`, which was removed in `transformers==5.2.0`. XTTS-v2 load always throws `ImportError` in this env — do not rely on it. ChatterBox (`chatterbox-tts`) works fine and is the verified primary cloning engine (~130s one-time model load, ~30s/segment on CPU). The worker caches the XTTS failure after the first attempt so it doesn't retry a doomed import every segment.
**Why:** discovered by directly testing `TTS.api.TTS(...)` load in the venv — it downloaded the 1.9GB model then crashed on import, while ChatterBox loaded and cloned successfully in the same venv.
**How to apply:** don't "fix" this by upgrading TTS/transformers without retesting both engines together — a version bump for one can silently break the other. If XTTS is needed again, pin `transformers` to a version that still exports `BeamSearchScorer` in a separate venv or resolve the compat shim first.

## Speaker reference clips
Served at `/api/jobs/:id/speakers/:speakerId/sample` as audio/wav.
Path stored in `jobs/<id>/speakers.json[].refWav`.

## Reference-clip picker could silently produce an empty/0-duration ref (breaks cloning for that speaker on every line)
`extract_references()` used to sort a speaker's merged speech clips by duration (descending) to decide what to stitch into a reference, then took `stitched[0][0]`..`stitched[-1][1]` as one time window. For a speaker with short, scattered lines (common in short 10–30s clips with fast back-and-forth dialogue), the shortest clip can occur earlier in time than the longest one, making `best_e < best_s` → an empty/reversed slice → a near-zero-byte reference wav. Every ChatterBox/XTTS clone attempt for that speaker then fails identically with `min(): Expected reduction dim to be specified for input.numel() == 0` regardless of the line's text, and silently falls back to a generic voice for every one of that speaker's lines.
**Why:** found by reproducing the exact failing text against the exact ref wav from a real failed job outside the pipeline — the ref file was 78 bytes / 0.0s duration. Confirmed by testing the same texts against a properly-built ref (worked immediately), proving it wasn't a text-length or engine issue.
**How to apply:** the fix concatenates the actual selected clips' real audio samples in chronological order (`np.concatenate`) to build the reference, never a `wav[min_start:max_end]` slice — this can't go negative and doesn't pull in other speakers'/silence audio between clips. Don't reintroduce a single wide time-window slice for stitched multi-clip references.

## VAD filtering silently dropped whole dialogue lines from transcription
`transcribe()`'s faster-whisper call had `vad_filter=True` with `min_silence_duration_ms=300, threshold=0.5` (added for transcription speed). On a real 58s clip this misclassified ~27 continuous seconds of clearly audible dialogue as non-speech and dropped it entirely — the user saw this as "missing words/dialogue" in the dubbed output, not as an error.
**Why:** confirmed by RMS-energy-checking the vocals track across the missing window (real speech energy present throughout) and re-transcribing the same file with `vad_filter=False`, which recovered nearly all of it.
**How to apply:** keep `vad_filter=False` for this pipeline — correctness matters more than the speed win. A separate, smaller residual gap can still occur on noisy/background-music-heavy stretches purely from whisper's own segmentation (not VAD) — `no_speech_threshold=0.3` was tried and did not change it; chunking the audio into fixed windows before transcribing was also tried to bound this and made it *worse* (mid-sentence cuts gave whisper a cold start per chunk, producing near-empty output for whole chunks) — don't reintroduce fixed-window chunking without also solving the cold-start-per-chunk problem (e.g. real overlap-aware stitching, not just ffmpeg -ss/-to slices fed in isolation).

## Multi-speaker cloning + fallback
Each detected speaker gets their own reference clip (`ref_speaker_N.wav`) and the TTS loop clones per-segment against that speaker's own ref — verified correct with a real 2-speaker test (each character kept their own voice). The emergency edge-tts fallback (used only when cloning fails outright) is assigned per speaker from a diverse voice pool (`DEFAULT_FALLBACK_VOICES`) so multiple characters don't collapse into one generic voice; any voice a user hand-picks per speaker via the UI is persisted in `speakers.json` and reused on re-dub.

## OOM risk: worker exits with code=null mid-stage (no Python traceback)
The Node parent only saw `code: null` on `child.on("exit")` with no error logged from Python — this is the signature of the OS OOM-killer sending SIGKILL, which a Python `try/except` cannot catch, not a normal crash.
**Why:** demucs + faster-whisper (large-v3) run back-to-back in one long-lived process without releasing memory between stages, and unbounded BLAS/torch thread pools multiply peak RAM; this container only has ~8GB total shared with the dev servers.
**How to apply:** worker now caps `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`torch.set_num_threads` to ≤4, chunks demucs separation (`segment=8`) so peak memory doesn't scale with video length, and explicitly `del`+`gc.collect()`s the demucs/whisper models right after each stage finishes. `jobs.ts`'s exit handler now also captures the `signal` argument and surfaces an actionable "likely ran out of memory, try a smaller Whisper model" message instead of a generic failure when `code === null`.

## Speeding up faster-whisper large-v3 on CPU without dropping the model
User explicitly wants large-v3 (not a smaller/distilled model) but on this ~8GB container it runs right at the OOM edge (observed <400MB free during transcribe/cloning) and is slow. Verified working combo: `compute_type="int8"` + `beam_size=1` + `best_of=1` + `condition_on_previous_text=False` + `word_timestamps=False` (the pipeline never consumed word-level timestamps downstream — pure overhead) + `vad_filter=True` to skip silence.
**Why:** beam_size=5 (faster-whisper default) multiplies decode compute for a model this size; word-level alignment passes are wasted work if nothing downstream reads `words`. Verified end-to-end on the real failing 98s/2-speaker video: completed in ~23 min total (large-v3 transcribe + full pipeline) with no OOM kill, vs. previously OOM-killed at 18% transcribing.
**How to apply:** don't re-add word_timestamps or raise beam_size on this pipeline without re-checking free memory headroom first (`free -h` during a run) — this container has no swap, so it fails hard (SIGKILL) rather than degrading gracefully.
