---
name: faster-whisper silently skips entire windows of real dialogue
description: A single-pass whisper transcribe() call over a whole file can mark an entire ~30s internal decode window as "no speech" and emit zero segments for it, even though that window is at normal speech loudness — not silence.
---

Confirmed by direct testing on this project's dubbing pipeline: with
`vad_filter=False` and a single continuous `model.transcribe(full_audio)`
call, two stretches (~14s and ~30s) of coherent, normal-volume Hindi
dialogue produced zero transcribed segments. Isolating those exact spans
into their own clip and transcribing them alone (same model, same settings)
worked perfectly. RMS/loudness in the "gap" windows was statistically the
same as in windows that did transcribe correctly — so it is not a silence
or VAD-threshold problem, it's whisper's own per-window no-speech/logprob
heuristic misfiring on a long continuous decode.

**Why this matters:** lowering `no_speech_threshold` (e.g. 0.6 → 0.3) or
disabling VAD only reduces how often this fires — it does not eliminate it.
Any pipeline that assumes "no segment returned for this span == silence"
will silently drop real dialogue (in a dubbing pipeline this shows up as
dead-silent stretches in the output where the original had speech).

**How to apply — two-layer fix that worked:**
1. Bound each continuous decode span so a single bad window can't swallow
   30s of audio: use faster-whisper's built-in VAD (`vad_filter=True`) with
   *lenient* parameters tuned to avoid the opposite failure (VAD itself
   dropping quiet/noisy speech) — e.g. `threshold=0.2,
   min_silence_duration_ms=700, speech_pad_ms=400, max_speech_duration_s=20`.
   Aggressive VAD defaults (threshold=0.5, min_silence_duration_ms=300) are
   known to misclassify real speech as silence — don't reuse those.
2. Add an energy-based safety net independent of whisper's own segments:
   compute simple frame-level RMS/dB on the source audio, find spans well
   above the file's noise floor (e.g. floor+12dB), and diff those against
   the union of whisper's returned segment timestamps. Any uncovered
   "audibly active" span >= ~1s is re-decoded in isolation (in memory, no
   temp files needed — faster-whisper accepts a numpy array) and spliced
   back in. This catches whatever the tuned VAD still misses without
   depending on VAD parameters being perfectly tuned.
