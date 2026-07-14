---
name: Chunked transcription + Groq AI hybrid fallback
description: How the dubbing worker bounds Whisper decode blast radius and recovers dialogue when vocal/background separation fails to fully isolate vocals.
---

The dubbing worker (`artifacts/api-server/dubbing_worker.py`) never runs Whisper over a whole video's audio in one continuous decode. It first splits the vocals track into ~70s chunks at silence-snapped boundaries, transcribes each independently, then merges — this bounds how much dialogue any single bad decode window can swallow, and keeps memory/latency predictable regardless of video length.

Separation quality is tracked explicitly: `separate_vocals_demucs`/`_fallback_separate` return a `used_true_separation` bool. When demucs fails and the fallback (or raw) path is used, the "vocals" track still has background music mixed in — this is passed to `transcribe(..., mixed_background=True)`.

When `mixed_background` is True, Groq (hosted `whisper-large-v3` + `llama-3.3-70b-versatile`, called via plain REST with `GROQ_API_KEY`) is used as a second opinion in two ways:
1. For energy-detected gaps where local whisper's own re-decode still produces nothing, Groq's hosted Whisper is tried before giving up — different infra/decoding than the local int8 CPU model, and empirically caught dialogue local whisper missed on the same clip.
2. An LLM pass (`_groq_flag_garbled_segments`) reads the merged transcript in context and flags segments whose text looks like gibberish/hallucination (a different failure mode than missing dialogue — the energy safety net can't see it because audio coverage looks fine but the text is wrong). Flagged segments are re-decoded via Groq Whisper.

**Why:** the energy-based gap safety net (see `whisper-window-skip-dialogue-drop.md`) only catches *silent* gaps in Whisper's output. When music bleeds into the vocals track, Whisper can also emit a present-but-garbled segment that the energy scan is blind to — an LLM reading transcript context is needed to catch that case.

**How to apply:** if the user reports garbled/wrong-language segments in dubbed output for a video with mixed background music (not just missing dialogue), check whether `GROQ_API_KEY` is set and whether `_groq_flag_garbled_segments`/`_groq_transcribe_clip` actually fired in the worker logs — both silently no-op (log a one-time warning) if the key is absent, so the pipeline still runs Whisper-only.

The user declined the managed Gemini AI Integration (requires account upgrade) and supplied their own Groq API key as a regular secret instead — Groq was used in place of Gemini for this feature.
