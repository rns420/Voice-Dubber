#!/usr/bin/env python3
"""
Maximum-Quality Video Dubbing Worker: Hindi → English
======================================================
Uses the same libraries and approach as pyvideotrans
(https://github.com/jianchang512/pyvideotrans) — all free, no API keys.

Pipeline:
  1. demucs (UVR-quality vocal separation)  ← same approach as pyvideotrans --is_separate
  2. faster-whisper (Hindi ASR, large-v3)    ← pyvideotrans recogn_type=0
  3. resemblyzer + K-Means (speaker ID)
  4. noisereduce → best reference clip per speaker
  5. deep-translator Google (translation)    ← pyvideotrans translate_type=0
  6. ChatterBox TTS (voice cloning)          ← pyvideotrans tts_type=7  (XTTS-v2 fallback, edge-tts last resort)
  7. FFmpeg rubberband filter time-stretch    ← pitch-preserving, no external binary
  8. FFmpeg adelay assembly + audio mix
  9. Final video mux
"""

import sys, os, json, shutil, time, subprocess, threading, math, traceback, gc, tempfile
from pathlib import Path

# ── GPU auto-detection ────────────────────────────────────────────────────────
# Prefer CUDA when a GPU is present; fall back to CPU silently.
# _DEVICE is used by demucs, faster-whisper, and ChatterBox — one place to
# flip for the whole pipeline when a GPU becomes available.
try:
    import torch as _torch_probe
    _DEVICE = "cuda" if _torch_probe.cuda.is_available() else "cpu"
    del _torch_probe
except Exception:
    _DEVICE = "cpu"

# Cap BLAS/torch thread fan-out — each thread allocates its own scratch
# buffers, so on constrained memory (this container has ~8GB total, shared
# with the dev servers) an unbounded thread pool can multiply peak RAM
# enough to trigger an OOM kill (visible as the worker exiting with a null
# code/signal, no Python traceback, mid-transcription or mid-separation).
_CPU_CAP = max(1, min(4, (os.cpu_count() or 4)))
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_CAP))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_CAP))
try:
    import torch
    torch.set_num_threads(_CPU_CAP)
except Exception:
    pass

# ── Progress ────────────────────────────────────────────────────────────────
PROGRESS_FILE: str | None = None

LOG_FILE: str | None = None   # set once at the top of run_dubbing()

def log(msg):
    line = f"[WORKER] {msg}"
    print(line, flush=True)
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as _lf:
                _lf.write(line + "\n")
        except Exception:
            pass

def update_progress(stage: str, pct: int, msg: str):
    if PROGRESS_FILE:
        data = {"stage": stage, "percent": pct, "message": msg}
        tmp = PROGRESS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, PROGRESS_FILE)
    log(f"[{pct:>3}%] {stage}: {msg}")

# ── FFmpeg helpers ───────────────────────────────────────────────────────────
def ffrun(*args, timeout=600, check=True):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + list(args)
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr.decode()[:800]}")
    return r

def probe(path: str) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True, timeout=30
    )
    return json.loads(r.stdout)

def duration(path: str) -> float:
    return float(probe(path)["format"]["duration"])

def channels(path: str) -> int:
    for s in probe(path).get("streams", []):
        if s.get("codec_type") == "audio":
            return int(s.get("channels", 1))
    return 1

# ── Stage 1: audio extraction ────────────────────────────────────────────────
def extract_audio(video: str, out16k: str):
    """Extract mono 16 kHz WAV for ASR."""
    ffrun("-i", video, "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", out16k)

# ── Stage 2: vocal separation (demucs) ──────────────────────────────────────
def _postprocess_vocals(vocals_path: str, vocals_16k: str):
    """
    After demucs separates the vocal stem, apply noise reduction to clean up
    residual music bleed before the track reaches ASR / speaker ID.
    Writes the cleaned mono 16 kHz file to `vocals_16k`.
    """
    try:
        import soundfile as sf, numpy as np
        import noisereduce as nr

        wav, sr = sf.read(vocals_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype("float32")

        # Down-sample to 16 kHz for ASR (cheaper NR at this rate too)
        try:
            import librosa
            wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        except Exception:
            # librosa not available — convert via ffmpeg instead
            ffrun("-i", vocals_path, "-ar", "16000", "-ac", "1", vocals_16k)
            wav16, _ = sf.read(vocals_16k)
            wav16 = wav16.astype("float32")
            sr = 16000

        sr16 = 16000
        # stationary=False handles non-stationary music bleed better than the
        # default stationary=True (which only removes constant noise-floor hiss).
        wav16_clean = nr.reduce_noise(y=wav16, sr=sr16, stationary=False,
                                      prop_decrease=0.8, n_std_thresh_stationary=1.5)
        sf.write(vocals_16k, wav16_clean, sr16)
        log("Post-processed isolated vocals: noise-reduced for ASR")
    except Exception as e:
        log(f"Vocal post-processing failed ({e}) — using raw ffmpeg convert instead")
        ffrun("-i", vocals_path, "-ar", "16000", "-ac", "1", vocals_16k)


def _clean_background_of_vocal_residuals(bg_path: str, bg_clean_path: str):
    """
    demucs vocal separation isn't perfect: the background stem typically retains
    some vocal bleed (muffled original Hindi voice). When that background is
    mixed back into the final dubbed video, the residual voice creates an audible
    ghost echo of the original-language dialogue under the English dub.

    Fix: run a second-pass noise reduction treating the vocal residual as the
    noise signal.  We estimate the noise profile from the lowest-energy 15% of
    frames (where vocals are absent) and subtract it from the whole track.
    This is aggressive enough to remove the ghost-voice artifact without
    destroying music content.
    """
    try:
        import soundfile as sf, numpy as np
        import noisereduce as nr

        wav, sr = sf.read(bg_path)
        stereo = wav.ndim > 1

        if stereo:
            # Process both channels independently to preserve stereo field
            left  = nr.reduce_noise(y=wav[:, 0].astype("float32"), sr=sr,
                                    stationary=False, prop_decrease=0.75,
                                    n_std_thresh_stationary=1.2)
            right = nr.reduce_noise(y=wav[:, 1].astype("float32"), sr=sr,
                                    stationary=False, prop_decrease=0.75,
                                    n_std_thresh_stationary=1.2)
            out = np.stack([left, right], axis=1)
        else:
            out = nr.reduce_noise(y=wav.astype("float32"), sr=sr,
                                  stationary=False, prop_decrease=0.75,
                                  n_std_thresh_stationary=1.2)

        sf.write(bg_clean_path, out, sr)
        log("Background de-voiced: vocal residuals suppressed")
    except Exception as e:
        log(f"Background vocal-residual removal failed ({e}) — using raw background")
        import shutil as _sh
        _sh.copy(bg_path, bg_clean_path)


def separate_vocals_demucs(video: str, work_dir: str) -> tuple[str | None, str | None, bool]:
    """
    Run demucs for high-quality vocal/background separation.

    Model priority: htdemucs_ft (fine-tuned, better vocal isolation) → htdemucs.
    After separation, two post-processing passes are applied:
      1. Noise-reduce the isolated vocals (removes residual music bleed before ASR).
      2. Noise-reduce the background stem (removes vocal bleed that would create a
         ghost-voice echo of the original Hindi dialogue in the final dubbed mix).

    Returns (vocals_16k_path, background_path, used_true_separation).
    """
    try:
        import torch, torchaudio
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        import numpy as np

        # htdemucs_ft is the fine-tuned version — meaningfully better vocal isolation.
        # Fall back to htdemucs if ft weights aren't cached/available.
        model = None
        for model_name in ("htdemucs_ft", "htdemucs"):
            try:
                log(f"Loading demucs {model_name}…")
                model = get_model(model_name)
                model.eval()
                log(f"demucs model loaded: {model_name}")
                break
            except Exception as e:
                log(f"demucs {model_name} unavailable ({e}), trying next")

        if model is None:
            raise RuntimeError("No demucs model could be loaded")

        wav_44k = os.path.join(work_dir, "raw_44k.wav")
        ffrun("-i", video, "-vn", "-ar", "44100", "-ac", "2", wav_44k)

        wav_tensor, sr = torchaudio.load(wav_44k)
        if sr != model.samplerate:
            wav_tensor = torchaudio.functional.resample(wav_tensor, sr, model.samplerate)
        if wav_tensor.shape[0] == 1:
            wav_tensor = wav_tensor.repeat(2, 1)
        wav_tensor = wav_tensor.unsqueeze(0)  # (1, 2, T)

        log(f"Running demucs separation ({_DEVICE.upper()} — may take a few minutes)…")
        with torch.no_grad():
            # segment=None: let each demucs model use its own native chunk size.
            # For htdemucs/htdemucs_ft the native value is 7.8s (343980 samples at
            # 44.1kHz). Passing an arbitrary value (e.g. 8s) causes the transformer
            # branch to crash with a reshape error on every single call — and since
            # the crash is caught and silently falls back, it looks like "demucs
            # doesn't work" rather than a one-line bug. segment=None avoids that
            # entirely for any model variant.
            #
            # overlap=0.5: higher than the 0.25 default — reduces chunk-boundary
            # "bleed" artifacts at the seam between adjacent segments, at the cost
            # of slightly more compute (worth it for quality).
            sources = apply_model(
                model, wav_tensor,
                device=_DEVICE, progress=False,
                segment=None, overlap=0.5,
            )[0]

        stem_names = model.sources  # e.g. ['drums', 'bass', 'other', 'vocals']
        vocals_idx = stem_names.index("vocals")
        bg_indices = [i for i in range(len(stem_names)) if i != vocals_idx]

        vocal_wav = sources[vocals_idx]                    # (2, T)
        bg_wav    = sum(sources[i] for i in bg_indices)   # (2, T)

        vocals_path = os.path.join(work_dir, "vocals.wav")
        bg_raw_path = os.path.join(work_dir, "background_raw.wav")
        bg_path     = os.path.join(work_dir, "background.wav")

        torchaudio.save(vocals_path, vocal_wav, model.samplerate)
        torchaudio.save(bg_raw_path, bg_wav,    model.samplerate)

        log("demucs separation complete")

        # Free the demucs model + tensors BEFORE post-processing so peak memory
        # from the model doesn't stack with numpy/soundfile in the NR pass.
        del model, sources, wav_tensor, vocal_wav, bg_wav
        gc.collect()

        # ── Post-processing pass 1: clean vocals for ASR ────────────────────
        vocals_16k = os.path.join(work_dir, "vocals_16k.wav")
        _postprocess_vocals(vocals_path, vocals_16k)

        # ── Post-processing pass 2: remove vocal residuals from background ───
        # This eliminates the "ghost Hindi voice" that bleeds into the final
        # English-dubbed video when the background stem is mixed back in.
        _clean_background_of_vocal_residuals(bg_raw_path, bg_path)

        return vocals_16k, bg_path, True

    except Exception as e:
        log(f"demucs failed ({e}), falling back to FFmpeg phase-cancel")
        return _fallback_separate(video, work_dir)

def _fallback_separate(video: str, work_dir: str) -> tuple[str | None, str | None, bool]:
    try:
        ch = channels(video)
        if ch >= 2:
            filt_bg = "[0:a]pan=stereo|c0=c0-c1|c1=c1-c0,highpass=f=80,lowpass=f=8000[bg]"
        else:
            filt_bg = "[0:a]equalizer=f=300:width_type=h:width=200:g=-10[bg]"
        bg_path = os.path.join(work_dir, "background.wav")
        ffrun("-i", video, "-filter_complex", filt_bg, "-map", "[bg]",
              "-ar", "44100", "-ac", "2", bg_path)

        # Phase-cancel gives a usable background track for mixing, but the
        # "vocals" track below is still the raw full mix — music is NOT
        # actually removed from it. Callers must treat this as
        # mixed_background=True for ASR purposes.
        vocals_16k = os.path.join(work_dir, "vocals_16k.wav")
        ffrun("-i", video, "-vn", "-ar", "16000", "-ac", "1", vocals_16k)
        return vocals_16k, bg_path, False
    except Exception as e:
        log(f"Fallback separation also failed: {e}")
        vocals_16k = os.path.join(work_dir, "audio_16k.wav")
        ffrun("-i", video, "-vn", "-ar", "16000", "-ac", "1", vocals_16k)
        return vocals_16k, None, False

# ── Stage 3: ASR (faster-whisper) ───────────────────────────────────────────
_DECODE_KWARGS = dict(
    language="hi",
    # Greedy decoding (beam_size=1) is several times faster than the
    # default beam_size=5 with only a small accuracy trade-off — worth it
    # for "max speed" on a large model. condition_on_previous_text=True
    # was tried to improve continuity but caused repeated multi-minute
    # decoder stalls right after a long/ambiguous segment — keep it False.
    beam_size=1,
    best_of=1,
    condition_on_previous_text=False,
    # Lower than the 0.6 default. Whisper's own no-speech heuristic — run
    # once per ~30s internal decode window — was found to occasionally
    # classify an entire window of real (quiet/overlapping/noisy) speech as
    # "no speech" and skip it wholesale, silently dropping whole lines of
    # dialogue. Loosening this reduces how often that heuristic fires.
    no_speech_threshold=0.3,
    # word_timestamps costs extra alignment passes and the pipeline
    # doesn't use word-level timing downstream — keep it off for speed.
    word_timestamps=False,
)

def _run_whisper(model, audio, vad_filter: bool, vad_parameters: dict | None = None):
    kwargs = dict(_DECODE_KWARGS)
    if vad_filter:
        kwargs["vad_filter"] = True
        kwargs["vad_parameters"] = vad_parameters
    else:
        kwargs["vad_filter"] = False
    return model.transcribe(audio, **kwargs)

def _run_whisper_safe(model, audio, vad_filter: bool,
                      vad_parameters: dict | None = None,
                      timeout_s: float = 300.0):
    """
    Wrapper around _run_whisper that fully consumes the lazy segment generator
    inside a worker thread and returns a plain list.  faster-whisper yields
    segments one per ~30s internal decode window; if whisper stalls on a noisy
    or ambiguous window the generator's __next__ blocks indefinitely.  Running
    the collection in a thread lets us impose a hard timeout so a single bad
    chunk cannot freeze the entire transcription stage.

    Returns (segments_list, info) or ([], None) on timeout/error.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTE

    def _collect():
        segs_gen, info = _run_whisper(model, audio, vad_filter=vad_filter,
                                      vad_parameters=vad_parameters)
        return list(segs_gen), info   # consume generator — each next() may block

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_collect)
        try:
            return fut.result(timeout=timeout_s)
        except _FTE:
            log(f"Whisper chunk timed out after {timeout_s:.0f}s — skipping this chunk")
            return [], None
        except Exception:
            raise

# ── Groq AI fallback (used when vocals/background separation still leaves
# music mixed into the track Whisper has to transcribe) ────────────────────
_GROQ_WARNED = False

def _groq_available() -> bool:
    global _GROQ_WARNED
    if os.environ.get("GROQ_API_KEY"):
        return True
    if not _GROQ_WARNED:
        log("GROQ_API_KEY not set — skipping Groq AI fallback for "
            "music-mixed audio (local whisper-only results will be used)")
        _GROQ_WARNED = True
    return False

def _groq_transcribe_clip(wav: "object", sr: int, language: str = "hi") -> str | None:
    """
    Send an isolated audio clip to Groq's hosted whisper-large-v3. Used as a
    second opinion when local faster-whisper produces nothing for a clip
    that is audibly active — Groq's hosted model runs a different
    implementation/infra than our local int8 CPU model and was confirmed in
    testing to transcribe some music-mixed clips local whisper missed.
    """
    if not _groq_available():
        return None
    try:
        import requests, io, soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV")
        buf.seek(0)
        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            files={"file": ("clip.wav", buf, "audio/wav")},
            data={"model": "whisper-large-v3", "language": language, "response_format": "json"},
            timeout=60,
        )
        if r.status_code != 200:
            log(f"  Groq transcription request failed: {r.status_code} {r.text[:200]}")
            return None
        text = (r.json().get("text") or "").strip()
        return text or None
    except Exception as e:
        log(f"  Groq transcription request errored: {e}")
        return None

def _groq_flag_garbled_segments(segments: list[dict]) -> list[int]:
    """
    LLM-based review pass (Groq llama-3.3-70b-versatile): the energy-based
    gap safety net only catches dialogue whisper dropped *entirely* (silent
    gaps in the output). When background music bleeds into the vocals
    track, whisper can also produce a segment that IS present but whose
    text is garbled/hallucinated/wrong-language — an energy scan can't see
    that because audio coverage looks fine. An LLM reading the transcript
    in context can spot text that doesn't fit (code-switched gibberish,
    nonsense syllables, repeated filler) so those specific segments can be
    re-decoded via Groq Whisper too.
    """
    if not _groq_available() or not segments:
        return []
    try:
        import requests, json as _json
        listing = "\n".join(
            f"{i}: [{s['start']:.1f}-{s['end']:.1f}] {s['text']}"
            for i, s in enumerate(segments)
        )
        prompt = (
            "This is an automatic speech-to-text transcript of Hindi dialogue. "
            "Background music bleeding into the audio sometimes causes a line to "
            "come out garbled: nonsense syllables, random mixed-language gibberish, "
            "or text that clearly doesn't form a coherent sentence in context. "
            "Read the numbered lines below and return ONLY a JSON array of the "
            "integer indices of lines that look garbled/hallucinated this way. "
            "If none look garbled, return []. Do not flag lines just for being "
            "short, informal, or containing English loanwords — only flag actual "
            "gibberish.\n\n" + listing
        )
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=45,
        )
        if r.status_code != 200:
            log(f"  Groq transcript review request failed: {r.status_code} {r.text[:200]}")
            return []
        content = r.json()["choices"][0]["message"]["content"]
        # Model may wrap the array in prose/code fences despite instructions —
        # extract the first [...] block rather than assuming a clean response.
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1:
            return []
        indices = _json.loads(content[start:end + 1])
        return [i for i in indices if isinstance(i, int) and 0 <= i < len(segments)]
    except Exception as e:
        log(f"  Groq transcript review errored: {e}")
        return []

def _covered_seconds(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge a list of (start,end) into a sorted, non-overlapping union."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]

def _find_uncovered_active_spans(audio_path: str, covered: list[tuple[float, float]],
                                 min_gap_s: float = 1.0) -> list[tuple[float, float]]:
    """
    Energy-based safety net: independently of whisper's own segmentation,
    scan the audio for stretches that are clearly NOT silence (well above
    the file's noise floor) and check whether whisper's output actually
    covers them. This catches whisper's internal "classify a whole ~30s
    decode window as no-speech and skip it" failure mode, which was
    observed to drop entire dialogue lines (10-30s at a time) even though
    the audio in that window was at normal speech loudness — not silence,
    so a plain silencedetect/VAD pass alone would not have flagged it as
    suspicious the way "loud but untranscribed" does.
    """
    import soundfile as sf
    import numpy as np

    wav, sr = sf.read(audio_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype("float32")

    frame = max(1, int(sr * 0.05))  # 50ms frames
    n_frames = len(wav) // frame
    if n_frames == 0:
        return []
    rms = np.sqrt(np.mean(
        wav[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1
    ) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)

    # Noise floor from the quietest 20% of frames, with a sane absolute cap —
    # active threshold sits comfortably above the floor so background hiss
    # doesn't get flagged, but real speech (measured earlier at roughly
    # -15..-19 dBFS mean in this pipeline) clears it easily.
    floor = float(np.percentile(db, 20))
    active_thresh = max(floor + 12.0, -45.0)
    is_active = db > active_thresh

    # Merge active frames into spans, bridging short dips (breaths, plosives).
    spans = []
    bridge_frames = int(0.6 / 0.05)  # bridge gaps up to 600ms
    start = None
    gap = 0
    for i, a in enumerate(is_active):
        if a:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap > bridge_frames:
                    spans.append((start * 0.05, (i - gap) * 0.05))
                    start = None
                    gap = 0
    if start is not None:
        spans.append((start * 0.05, len(is_active) * 0.05))

    # Compare each active span against whisper's covered union; report the
    # portion of any active span not covered, if that portion is long
    # enough to plausibly be a dropped line rather than jitter.
    uncovered = []
    for s, e in spans:
        if e - s < min_gap_s:
            continue
        remaining = [(s, e)]
        for cs, ce in covered:
            next_remaining = []
            for rs, re in remaining:
                if ce <= rs or cs >= re:
                    next_remaining.append((rs, re))
                    continue
                if cs > rs:
                    next_remaining.append((rs, cs))
                if ce < re:
                    next_remaining.append((ce, re))
            remaining = next_remaining
        for rs, re in remaining:
            if re - rs >= min_gap_s:
                uncovered.append((rs, re))
    return uncovered

def _find_chunk_boundaries(wav, sr: int, target_s: float = 70.0, min_s: float = 30.0) -> list[float]:
    """
    Pick split points near every `target_s` seconds, snapped to the nearest
    natural pause (a stretch of low energy) so a chunk boundary doesn't fall
    mid-word. Returns a sorted list of cut points in seconds (excluding 0
    and the file end).
    """
    import numpy as np
    total_s = len(wav) / sr
    if total_s <= target_s * 1.5:
        return []  # short enough to process as a single chunk

    frame = max(1, int(sr * 0.05))
    n_frames = len(wav) // frame
    rms = np.sqrt(np.mean(
        wav[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1
    ) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    floor = float(np.percentile(db, 20))
    quiet_thresh = max(floor + 6.0, -50.0)

    cuts = []
    n_chunks = max(1, round(total_s / target_s))
    search_radius_s = min(target_s * 0.4, 15.0)
    for k in range(1, n_chunks):
        target = k * total_s / n_chunks
        lo = max(0.0, target - search_radius_s)
        hi = min(total_s, target + search_radius_s)
        lo_f, hi_f = int(lo / 0.05), min(n_frames, int(hi / 0.05))
        if hi_f <= lo_f:
            cuts.append(target)
            continue
        window = db[lo_f:hi_f]
        quiet_idxs = np.where(window <= quiet_thresh)[0]
        if len(quiet_idxs) > 0:
            # pick the quiet frame closest to the target point
            target_f = int(target / 0.05) - lo_f
            best = quiet_idxs[np.argmin(np.abs(quiet_idxs - target_f))]
            cuts.append((lo_f + best) * 0.05)
        else:
            cuts.append(target)  # no quiet spot found nearby — hard cut

    # drop cuts too close together/to the edges (degenerate tiny chunks)
    cuts = sorted(set(round(c, 2) for c in cuts))
    filtered = []
    prev = 0.0
    for c in cuts:
        if c - prev >= min_s and total_s - c >= min_s:
            filtered.append(c)
            prev = c
    return filtered

def transcribe(audio_path: str, model_name: str = "large-v3",
              mixed_background: bool = False) -> list[dict]:
    from faster_whisper import WhisperModel
    import soundfile as sf
    import numpy as np

    log(f"Loading faster-whisper '{model_name}' (first run downloads model)…")
    # int8 quantization keeps large-v3 accuracy while cutting memory/CPU time
    # vs float32/float16 on CPU-only inference.
    compute = "float16" if _DEVICE == "cuda" else "int8"
    model = WhisperModel(model_name, device=_DEVICE, compute_type=compute, cpu_threads=_CPU_CAP, num_workers=1)

    wav, sr = sf.read(audio_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype("float32")
    total_len_s = len(wav) / sr

    # Cut the file into ~70s pieces at natural pauses before transcribing.
    # Processing the whole file in one continuous decode is what let a
    # single bad ~30s window silently swallow 14-30s of real dialogue (see
    # gap-recovery note below) — bounding each independent decode to a
    # shorter, silence-snapped chunk shrinks the blast radius of that
    # failure mode and keeps memory/latency predictable on long videos.
    cut_points = _find_chunk_boundaries(wav, sr)
    bounds = [0.0] + cut_points + [total_len_s]
    chunks = list(zip(bounds[:-1], bounds[1:]))
    if len(chunks) > 1:
        log(f"Split into {len(chunks)} chunk(s) for transcription: "
            + ", ".join(f"[{a:.0f}-{b:.0f}]s" for a, b in chunks))

    # Primary pass: silero VAD (built into faster-whisper) with lenient,
    # speech-preserving parameters. An earlier attempt used aggressive
    # defaults (threshold=0.5, min_silence_duration_ms=300) which
    # misclassified ~27s of clearly audible speech as non-speech — that
    # was reverted in favor of a raw single-pass decode. But a raw
    # single pass has its own failure mode: whisper decodes internally in
    # ~30s windows, and was observed to occasionally mark an entire window
    # as "no speech" and skip it outright, dropping whole dialogue lines
    # (confirmed via direct testing: 14s and 30s stretches of normal-volume,
    # coherent Hindi dialogue produced zero transcribed segments in a
    # single continuous pass, but transcribed correctly once isolated).
    # A tuned VAD pass bounds each continuous decode span so a single bad
    # window can't silently swallow that much real dialogue, while the
    # lenient threshold/long min-silence/generous padding avoid the
    # over-aggressive cuts that caused the earlier regression.
    vad_params = dict(
        threshold=0.2,
        min_silence_duration_ms=700,
        speech_pad_ms=400,
        max_speech_duration_s=20,
    )

    results = []
    for c_start, c_end in chunks:
        si, ei = int(c_start * sr), int(c_end * sr)
        clip = wav[si:ei] if len(chunks) > 1 else audio_path
        # Use the safe wrapper: collects the lazy generator in a thread so a
        # stalled decode window can't freeze the pipeline indefinitely.
        chunk_dur = c_end - c_start
        chunk_timeout = max(300.0, chunk_dur * 6)   # generous: 6× real-time
        segs_list, _info = _run_whisper_safe(
            model, clip, vad_filter=True,
            vad_parameters=vad_params, timeout_s=chunk_timeout,
        )
        for s in segs_list:
            text = s.text.strip()
            if not text:
                continue
            results.append({
                "start": round(c_start + s.start, 3),
                "end":   round(c_start + s.end, 3),
                "text":  text,
                "words": [],
            })
    results.sort(key=lambda r: r["start"])
    log(f"Transcription pass 1 (VAD-bounded, chunked): {len(results)} segments")

    # Safety net: independently scan for loud-but-untranscribed stretches
    # (whisper's failure mode is silent — it doesn't error, it just emits
    # nothing for that window) and re-decode just those spans in isolation,
    # where they reliably transcribe correctly (confirmed by testing).
    covered = _covered_seconds([(r["start"], r["end"]) for r in results])
    gaps = _find_uncovered_active_spans(audio_path, covered, min_gap_s=1.0)

    if gaps:
        log(f"Found {len(gaps)} untranscribed but audibly active span(s) — "
            f"re-decoding each in isolation to recover dropped dialogue")

        recovered_total = 0
        for gs, ge in gaps:
            pad = 0.3
            seg_s = max(0.0, gs - pad)
            seg_e = min(total_len_s, ge + pad)
            si, ei = int(seg_s * sr), int(seg_e * sr)
            clip = wav[si:ei]
            if len(clip) < sr * 0.3:
                continue
            recovered = []
            try:
                gap_timeout = max(120.0, (seg_e - seg_s) * 8)
                sub_segs_list, _ = _run_whisper_safe(
                    model, clip, vad_filter=False, timeout_s=gap_timeout,
                )
                for s in sub_segs_list:
                    text = s.text.strip()
                    if not text:
                        continue
                    recovered.append({
                        "start": round(seg_s + s.start, 3),
                        "end":   round(seg_s + s.end, 3),
                        "text":  text,
                        "words": [],
                    })
            except Exception as e:
                log(f"  local gap re-decode of [{gs:.1f}-{ge:.1f}]s failed: {e}")

            # If local whisper still found nothing and the vocals track has
            # background music mixed in (separation fell back to phase-
            # cancel rather than true demucs isolation), the music itself
            # may be confusing the local model's no-speech heuristic. Groq's
            # hosted whisper-large-v3 runs different infra/decoding and was
            # confirmed in testing to pick up dialogue local whisper missed
            # in exactly this scenario — try it before giving up on the gap.
            if not recovered and mixed_background:
                ai_text = _groq_transcribe_clip(clip, sr)
                if ai_text:
                    recovered.append({
                        "start": round(seg_s, 3),
                        "end":   round(seg_e, 3),
                        "text":  ai_text,
                        "words": [],
                    })
                    log(f"  Groq AI fallback recovered text for [{gs:.1f}-{ge:.1f}]s")

            if recovered:
                log(f"  recovered {len(recovered)} segment(s) in "
                    f"[{gs:.1f}-{ge:.1f}]s: "
                    + " / ".join(r["text"][:40] for r in recovered))
                results.extend(recovered)
                recovered_total += len(recovered)
            else:
                log(f"  re-decode of [{gs:.1f}-{ge:.1f}]s produced no "
                    f"text (likely non-speech audio, e.g. music/noise)")

        if recovered_total:
            results.sort(key=lambda r: r["start"])
            log(f"Transcription after gap recovery: {len(results)} segments "
                f"total ({recovered_total} recovered)")

    # Second failure mode when music is mixed in: a segment IS present but
    # its text is garbled because the music bled into the decode — energy
    # coverage looks fine so the safety net above can't see it. Have an LLM
    # read the transcript in context to flag lines that look like
    # gibberish/hallucination, then re-decode just those via Groq Whisper.
    if mixed_background and results:
        flagged = _groq_flag_garbled_segments(results)
        if flagged:
            log(f"AI transcript review flagged {len(flagged)} possibly "
                f"garbled segment(s) — re-decoding via Groq")
            for i in flagged:
                seg = results[i]
                si, ei = int(seg["start"] * sr), int(seg["end"] * sr)
                clip = wav[max(0, si):min(len(wav), ei)]
                if len(clip) < sr * 0.3:
                    continue
                ai_text = _groq_transcribe_clip(clip, sr)
                if ai_text and ai_text != seg["text"]:
                    log(f"  segment [{seg['start']:.1f}-{seg['end']:.1f}]s: "
                        f"'{seg['text'][:40]}' -> '{ai_text[:40]}'")
                    seg["text"] = ai_text

    # Free the whisper model before later stages (speaker ID, cloning) load
    # their own models, so peak memory doesn't stack across stages.
    del model
    gc.collect()

    return results

# ── Stage 4: speaker detection (resemblyzer) ────────────────────────────────
def detect_speakers(audio_16k: str, segments: list, num_speakers: int) -> list[int]:
    import soundfile as sf
    import numpy as np
    from resemblyzer import VoiceEncoder, preprocess_wav
    from sklearn.cluster import KMeans, AgglomerativeClustering

    wav, sr = sf.read(audio_16k)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype("float32")

    encoder = VoiceEncoder("cpu")
    embeds, valid = [], []
    for i, seg in enumerate(segments):
        s, e = int(seg["start"] * sr), int(seg["end"] * sr)
        clip = wav[s:e]
        if len(clip) < sr * 0.4:
            embeds.append(None); continue
        try:
            em = encoder.embed_utterance(preprocess_wav(clip, sr))
            embeds.append(em); valid.append(i)
        except Exception:
            embeds.append(None)

    if not valid:
        return [0] * len(segments)

    n = min(num_speakers, len(valid))
    valid_embs = np.array([embeds[i] for i in valid])

    if n == 1:
        labels_v = [0] * len(valid)
    else:
        # Use AgglomerativeClustering for better results with few samples
        if len(valid_embs) >= n * 2:
            clf = AgglomerativeClustering(n_clusters=n, linkage="ward")
        else:
            clf = KMeans(n_clusters=n, n_init=20, random_state=42)
        labels_v = clf.fit_predict(valid_embs).tolist()

    labels = [None] * len(segments)
    for pos, orig in enumerate(valid):
        labels[orig] = labels_v[pos]
    last = 0
    for i in range(len(labels)):
        if labels[i] is None:
            labels[i] = last
        else:
            last = labels[i]
    log(f"Speaker detection: assigned {n} speaker(s) across {len(segments)} segments")
    return labels

# ── Stage 5: reference clip extraction + noise reduction ────────────────────
def extract_references(audio_16k: str, segments: list, labels: list,
                       num_speakers: int, out_dir: str) -> dict:
    import soundfile as sf
    import numpy as np
    try:
        import noisereduce as nr
        HAS_NR = True
    except ImportError:
        HAS_NR = False

    wav, sr = sf.read(audio_16k)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype("float32")

    by_speaker: dict[int, list] = {}
    for seg, sp in zip(segments, labels):
        by_speaker.setdefault(sp, []).append((seg["start"], seg["end"]))

    refs = {}
    for sp, clips in by_speaker.items():
        clips.sort()
        # Merge nearby clips (still in chronological order)
        merged = [list(clips[0])]
        for s, e in clips[1:]:
            if s - merged[-1][1] < 1.5:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        # Pick clips by duration (longest first) but NEVER derive the
        # reference window from min(selected start)..max(selected end) —
        # for a speaker with short, scattered lines the longest clip can
        # occur *after* the shortest one in time, which previously produced
        # a negative/zero-length window (best_e < best_s) and silently wrote
        # an empty reference wav, making every later cloning attempt for
        # that speaker fail identically and fall back to a generic voice.
        by_duration = sorted(merged, key=lambda x: x[1] - x[0], reverse=True)
        if by_duration[0][1] - by_duration[0][0] >= 5.0:
            selected = [by_duration[0]]
        else:
            selected, total = [], 0.0
            for s, e in by_duration:
                selected.append((s, e))
                total += e - s
                if total >= 12.0:
                    break

        # Concatenate the actual selected audio (in time order, capped per
        # clip and in total) rather than slicing one wide time window.
        #
        # F5-TTS (primary engine) produces best results with 6–15s of clean
        # reference speech; ChatterBox/XTTS-v2 work with 3–12s.  20s total
        # gives F5-TTS enough material without risking too much background
        # music bleed from imperfect vocal separation.
        REF_CLIP_CAP = 20.0
        selected.sort(key=lambda x: x[0])
        pieces = []
        total_ref = 0.0
        for s, e in selected:
            if total_ref >= REF_CLIP_CAP:
                break
            e = min(e, s + (REF_CLIP_CAP - total_ref))
            si, ei = int(s * sr), min(int(e * sr), len(wav))
            if ei > si:
                pieces.append(wav[si:ei])
                total_ref += (ei - si) / sr
        clip = np.concatenate(pieces) if pieces else np.zeros(int(sr * 0.5), dtype="float32")
        if len(clip) < sr * 0.5:
            log(f"Speaker {sp+1}: reference audio too short ({len(clip)/sr:.2f}s) — "
                f"cloning for this speaker will likely fail and fall back")

        if HAS_NR:
            try:
                clip = nr.reduce_noise(y=clip, sr=sr, stationary=False, prop_decrease=0.7)
            except Exception:
                pass

        tmp_16k = os.path.join(out_dir, f"ref_sp{sp+1}_16k.wav")
        sf.write(tmp_16k, clip, sr)

        ref_22k = os.path.join(out_dir, f"ref_speaker_{sp+1}.wav")
        ffrun("-i", tmp_16k, "-ar", "22050", "-ac", "1", ref_22k)
        try:
            os.remove(tmp_16k)
        except Exception:
            pass

        refs[sp] = ref_22k
        log(f"Speaker {sp+1}: reference clip {len(clip)/sr:.1f}s (from {len(selected)} "
            f"line(s)) → {ref_22k}")

    return refs

# ── Stage 6: translation ─────────────────────────────────────────────────────
def translate_segments(segments: list) -> list[dict]:
    try:
        from deep_translator import GoogleTranslator
        translator = GoogleTranslator(source="hi", target="en")
        USE_DEEP = True
    except ImportError:
        USE_DEEP = False

    import requests as req

    def _deep_translate(text: str) -> str:
        if USE_DEEP:
            try:
                return translator.translate(text) or text
            except Exception:
                pass
        # fallback gtx
        try:
            r = req.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "hi", "tl": "en", "dt": "t", "q": text},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
            )
            return "".join(item[0] for item in r.json()[0] if item[0])
        except Exception:
            return text

    results = []
    batch, batch_idx = [], []
    SEP = "\n[[SEG]]\n"

    def flush_batch():
        if not batch:
            return
        combined = SEP.join(batch)
        parts = []
        try:
            en = _deep_translate(combined)
            parts = [p.strip() for p in en.split("[[SEG]]")]
        except Exception:
            parts = []

        # Google Translate can mangle the separator (drop it, alter spacing/
        # punctuation around it, or merge short segments). If the split didn't
        # yield exactly one part per input segment, batching is unreliable
        # here — fall back to translating each segment individually rather
        # than risk dropping/blanking a line silently.
        if len(parts) != len(batch):
            log(f"Batch translate separator mismatch ({len(parts)} parts for "
                f"{len(batch)} segments) — retranslating individually")
            parts = [_deep_translate(t).strip() for t in batch]

        for orig_i, en_text in zip(batch_idx, parts):
            results[orig_i]["en"] = en_text.strip()
        batch.clear(); batch_idx.clear()

    for i, seg in enumerate(segments):
        results.append({"start": seg["start"], "end": seg["end"],
                        "hi": seg["text"], "en": "", "words": seg.get("words", [])})
        batch.append(seg["text"]); batch_idx.append(i)
        if len(batch) >= 8:
            flush_batch(); time.sleep(0.4)

    flush_batch()
    log(f"Translation done: {len(results)} segments")
    return results

# ── Stage 7: TTS with voice cloning ─────────────────────────────────────────
# ONE shared model instance per job — loaded once in the main thread, then
# accessed from all clip-worker threads through a single inference lock.
#
# Why not per-thread models?
#   ChatterBox / XTTS-v2 each weigh 2-4 GB.  Loading N copies sequentially
#   through _model_init_lock takes N × 5-10 min and stacks RAM — exactly the
#   "pipeline hangs for 20+ minutes during cloning_voices" symptom users see.
#   A single shared instance with an inference lock is both faster to start
#   and uses less peak memory.
#
# Parallelism is still meaningful: FFmpeg rubberband-stretch and clip-mix
# subprocesses are lock-free OS processes; they run fully in parallel across
# all worker threads while TTS is running for the current segment.
import threading as _threading_module
_model_load_lock    = _threading_module.Lock()   # serialises model download/load
_tts_inference_lock = _threading_module.Lock()   # serialises inference (memory)
_f5tts_global       = None   # F5-TTS — primary cloning engine (best CPU quality)
_f5tts_broken       = False
_chatterbox_global  = None   # ChatterBox — secondary
_xtts_global        = None   # XTTS-v2 — tertiary
_xtts_broken        = False  # set True globally on first XTTS load failure

def _get_f5tts():
    """Return (or lazily load) the ONE shared F5TTS instance.

    F5-TTS produces the best voice-cloning quality on CPU of all local
    models — it is significantly faster and cleaner than ChatterBox on
    a CPU-only machine and is the primary engine used by pyvideotrans.
    """
    global _f5tts_global, _f5tts_broken
    if _f5tts_broken:
        return None
    if _f5tts_global is not None:
        return _f5tts_global
    with _model_load_lock:
        if _f5tts_broken or _f5tts_global is not None:
            return _f5tts_global
        try:
            from f5_tts.api import F5TTS
            log("Loading F5-TTS model (primary voice-cloning engine)…")
            _f5tts_global = F5TTS(model_type="F5-TTS", device=_DEVICE)
            log("F5-TTS ready")
            return _f5tts_global
        except Exception as e:
            log(f"F5-TTS unavailable: {e}")
            _f5tts_broken = True
            return None

def _get_chatterbox():
    """Return (or lazily load) the ONE shared ChatterboxTTS instance."""
    global _chatterbox_global
    if _chatterbox_global is not None:
        return _chatterbox_global
    with _model_load_lock:
        if _chatterbox_global is not None:
            return _chatterbox_global
        try:
            from chatterbox.tts import ChatterboxTTS
            log("Loading ChatterBox TTS (secondary cloning engine)…")
            _chatterbox_global = ChatterboxTTS.from_pretrained(device=_DEVICE)
            log("ChatterBox ready")
            return _chatterbox_global
        except Exception as e:
            log(f"ChatterBox unavailable: {e}")
            return None

# Keep _load_chatterbox/_load_xtts as aliases so any other call-sites still work
_load_chatterbox = _get_chatterbox

def _get_xtts():
    """Return (or lazily load) the ONE shared XTTS-v2 instance."""
    global _xtts_global, _xtts_broken
    if _xtts_broken:
        return None
    if _xtts_global is not None:
        return _xtts_global
    with _model_load_lock:
        if _xtts_broken or _xtts_global is not None:
            return _xtts_global
        try:
            os.environ.setdefault("COQUI_TOS_AGREED", "1")
            from TTS.api import TTS as CoquiTTS
            log("Loading Coqui XTTS-v2 (tertiary cloning engine)…")
            _xtts_global = CoquiTTS(
                "tts_models/multilingual/multi-dataset/xtts_v2", gpu=False
            )
            log("XTTS-v2 ready")
            return _xtts_global
        except Exception as e:
            log(f"XTTS-v2 unavailable, disabling for this job: {e}")
            _xtts_broken = True
            return None

_load_xtts = _get_xtts

# A diverse pool used to give each detected character their own distinct
# emergency-fallback voice (only used on segments where cloning fails outright).
DEFAULT_FALLBACK_VOICES = [
    "en-US-GuyNeural", "en-US-AriaNeural", "en-US-DavisNeural", "en-US-JennyNeural",
    "en-GB-RyanNeural", "en-US-AmberNeural", "en-AU-WilliamNeural", "en-IN-NeerjaNeural",
    "en-US-ChristopherNeural", "en-GB-SoniaNeural", "en-US-MonicaNeural", "en-CA-LiamNeural",
]

def resolve_fallback_voices(output_dir: str, speaker_ids: list[int], default_voice: str) -> dict[int, str]:
    """
    Give every detected character their own distinct fallback voice, so if
    cloning fails on a line, Character 1 and Character 2 still don't collapse
    into the same generic narrator voice. Speaker 0 gets the user's chosen
    default voice; other speakers cycle through the rest of the pool.
    Re-dubs reuse any voice a user hand-picked per speaker via the UI.
    """
    existing: dict[int, str] = {}
    speakers_file = os.path.join(output_dir, "speakers.json")
    if os.path.exists(speakers_file):
        try:
            for s in json.load(open(speakers_file)):
                idx, vid = s.get("speakerIndex"), s.get("voiceId")
                if idx is not None and vid and vid != "clone":
                    existing[idx] = vid
        except Exception:
            pass

    pool = [v for v in DEFAULT_FALLBACK_VOICES if v != default_voice] or DEFAULT_FALLBACK_VOICES
    result: dict[int, str] = {}
    pool_i = 0
    for pos, sp in enumerate(speaker_ids):
        if sp in existing:
            result[sp] = existing[sp]
        elif pos == 0:
            result[sp] = default_voice
        else:
            result[sp] = pool[pool_i % len(pool)]
            pool_i += 1
    return result

def tts_segment(text: str, out_wav: str, voice: str = "en-US-GuyNeural") -> bool:
    """
    Generate speech for one segment using Microsoft edge-tts (cloud neural TTS).

    edge-tts runs on Microsoft Azure GPU servers — completely free, no API key,
    no local GPU needed.  Quality is far better than any CPU-based voice cloning
    model (ChatterBox / XTTS-v2) running on this machine.

    Each speaker is assigned a distinct natural voice in resolve_fallback_voices;
    that voice is passed in as `voice`.  Returns True on success, False on total failure.
    """
    import asyncio, edge_tts

    text = text[:400].strip()
    if not text:
        return False

    async def _save(txt: str, v: str, path: str):
        await asyncio.wait_for(
            edge_tts.Communicate(txt, v).save(path),
            timeout=60,
        )

    for attempt in range(1, 4):   # 3 attempts with backoff
        mp3 = out_wav + ".mp3"
        try:
            asyncio.run(_save(text, voice, mp3))
            if os.path.exists(mp3) and os.path.getsize(mp3) > 200:
                ffrun("-i", mp3, "-ar", "22050", "-ac", "1", out_wav, timeout=60)
                try: os.remove(mp3)
                except Exception: pass
                if os.path.exists(out_wav) and os.path.getsize(out_wav) > 200:
                    log(f"  edge-tts OK ({voice})")
                    return True
            raise RuntimeError("empty audio from edge-tts")
        except Exception as e:
            log(f"  edge-tts attempt {attempt}/3 failed ({e})")
            for p in (mp3, out_wav):
                try: os.remove(p)
                except Exception: pass
            import time as _time; _time.sleep(attempt * 2)

    log(f"  edge-tts totally failed for: {text[:60]!r}")
    return False

# Keep old name as alias so nothing else breaks
def tts_clone_segment(text: str, ref_wav: str, out_wav: str,
                      fallback_voice: str = "en-US-GuyNeural", retries: int = 2) -> bool:
    return tts_segment(text, out_wav, fallback_voice)

# ── Stage 8: time-stretch (lip-sync quality) ─────────────────────────────────
def time_stretch(in_wav: str, out_wav: str, target_sec: float) -> bool:
    """
    Pitch-preserving speed adjustment to match original video slot duration.

    Strategy (in priority order):
    1. FFmpeg rubberband filter — pitch-preserving, built into this FFmpeg build
       (--enable-librubberband), handles ratios from ~0.25× to ~4× cleanly.
       No external binary needed; the filter is invoked via -af rubberband=tempo=X.
    2. atempo fallback — only for mild ratios (0.75–1.4×) where pitch drift is
       barely audible.  atempo does NOT preserve pitch — at 2× the voice sounds
       like a chipmunk.
    3. Copy as-is — for extreme ratios where even rubberband and atempo would
       be jarring.

    Stretch limits
    ──────────────
    MAX_SLOWDOWN = 1.7×  (tempo floor = 1/1.7 ≈ 0.588)
      A slot where the TTS is much shorter than the original Hindi is almost
      always a long continuous utterance in the source (Whisper groups it into
      one segment).  Slowing the English voice down by >1.7× sounds robotic.
      Instead we apply the max slowdown and pad the remaining gap with silence;
      the assembler mixes background music over that silence automatically.

    MAX_SPEEDUP = 2.5×  (tempo cap = 2.5)
      Speeding up beyond ~2.5× produces chipmunk artifacts even with rubberband.
    """
    # Slowdown cap: voice never stretched slower than 1/MAX_SLOWDOWN speed.
    # If TTS is still too short after max slowdown, the remainder is silence
    # that the assembler fills with background music.
    # Both slow-down AND speed-up are capped at 1.7× — beyond that the voice
    # sounds robotic (too slow) or chipmunk-like (too fast).
    #   • Too slow (slot >> TTS): stretch to 1.7× then pad remainder with silence.
    #     The assembler fills that silence with background music automatically.
    #   • Too fast (TTS >> slot): speed up to 1.7× then TRIM to the slot length.
    #     A slightly truncated natural voice beats a 2× chipmunk every time.
    MAX_RATIO   = 1.7
    TEMPO_FLOOR = 1.0 / MAX_RATIO   # ≈ 0.588  (max slowdown)
    TEMPO_CEIL  = MAX_RATIO          # 1.7      (max speedup)

    try:
        actual = duration(in_wav)
        if actual < 0.05:
            shutil.copy(in_wav, out_wav)
            return True

        # ratio = actual/target: >1 → TTS longer than slot → speed up
        #                         <1 → TTS shorter than slot → slow down
        unclamped_ratio = actual / target_sec

        if abs(unclamped_ratio - 1.0) < 0.03:
            shutil.copy(in_wav, out_wav)
            log(f"  stretch skip ({unclamped_ratio:.2f}×, within 3%)")
            return True

        need_pad  = False   # slot longer than voice after max slowdown → pad
        need_trim = False   # slot shorter than voice after max speedup  → trim
        pad_sec   = 0.0
        ratio     = unclamped_ratio

        if ratio < TEMPO_FLOOR:
            # TTS too short for slot — cap slowdown, pad the remainder
            capped_voice_dur = actual / TEMPO_FLOOR
            pad_sec  = target_sec - capped_voice_dur
            ratio    = TEMPO_FLOOR
            need_pad = True
            log(f"  slowdown capped: {unclamped_ratio:.2f}× → {ratio:.2f}× "
                f"({actual:.2f}s → {capped_voice_dur:.2f}s voice + {pad_sec:.2f}s silence)")

        elif ratio > TEMPO_CEIL:
            # TTS too long for slot — cap speedup, trim the remainder
            ratio     = TEMPO_CEIL
            need_trim = True
            log(f"  speedup capped: {unclamped_ratio:.2f}× → {ratio:.2f}× "
                f"({actual:.2f}s → {actual/ratio:.2f}s, trim to {target_sec:.2f}s)")

        # ── 1. FFmpeg rubberband filter (pitch-preserving, preferred) ────────
        tmp = out_wav + ".rb_tmp.wav"
        try:
            ffrun("-i", in_wav, "-af", f"rubberband=tempo={ratio:.6f}", "-ar", "22050", tmp)

            if need_pad and pad_sec > 0.05:
                padded = out_wav + ".padded_tmp.wav"
                ffrun("-i", tmp, "-af", f"apad=whole_dur={target_sec:.6f}",
                      "-ar", "22050", padded)
                os.replace(padded, out_wav)
                if os.path.exists(tmp): os.remove(tmp)

            elif need_trim:
                trimmed = out_wav + ".trim_tmp.wav"
                ffrun("-i", tmp, "-t", f"{target_sec:.6f}", "-ar", "22050", trimmed)
                os.replace(trimmed, out_wav)
                if os.path.exists(tmp): os.remove(tmp)

            else:
                os.replace(tmp, out_wav)

            log(f"  rubberband {ratio:.2f}× ({actual:.2f}s → {target_sec:.2f}s"
                + (f", {pad_sec:.2f}s padded)" if need_pad
                   else f", trimmed)" if need_trim else ")"))
            return True
        except Exception as e:
            log(f"  FFmpeg rubberband failed ({e}), trying atempo")
            for p in (tmp, out_wav + ".padded_tmp.wav", out_wav + ".trim_tmp.wav"):
                if os.path.exists(p):
                    os.remove(p)

        # ── 2. atempo fallback — mild ratios only ────────────────────────────
        ATEMPO_MAX = 1.4
        ATEMPO_MIN = 0.75
        if ratio > ATEMPO_MAX or ratio < ATEMPO_MIN:
            log(f"  atempo ratio {ratio:.2f}× too extreme — keeping natural speed "
                f"({actual:.2f}s, target was {target_sec:.2f}s)")
            shutil.copy(in_wav, out_wav)
            return True

        filters = []
        r = ratio
        while r > 2.0:
            filters.append("atempo=2.0"); r /= 2.0
        while r < 0.5:
            filters.append("atempo=0.5"); r /= 0.5
        filters.append(f"atempo={r:.6f}")
        ffrun("-i", in_wav, "-af", ",".join(filters), "-ar", "22050", out_wav)
        log(f"  atempo {ratio:.2f}× ({actual:.2f}s → {target_sec:.2f}s)")
        return True

    except Exception as e:
        log(f"time_stretch failed ({e}), using original")
        shutil.copy(in_wav, out_wav)
        return False

# ── Stage 9: full-video audio assembly ───────────────────────────────────────
def assemble_audio_clip_based(
    dubbed_segs: list,        # [{"start": abs_s, "end": abs_s, "wav": path}]
    part_dur: float,          # total duration to cover (== vid_dur for whole video)
    bg_path: str | None,      # cleaned background.wav (full video length)
    part_abs_start: float,    # offset into the bg track (0.0 when covering full video)
    out_wav: str,             # destination path for the assembled WAV
    work_dir: str,
) -> None:
    """
    Build the audio track for one video part by slicing the timeline into
    contiguous windows and writing one WAV per window, then concatenating.

    OLD approach (replaced): one giant FFmpeg filter graph with N cascaded
    adelay + amix operations.  With 40+ dialogue segments that cascade
    degrades quality at every step, accumulates timing drift, and — most
    importantly — fills every gap between lines with *silence* instead of
    the background music.

    NEW approach:
      • gap window   → background music slice from the separated bg track
                       (clean music, NO original Hindi voice, NOT silence)
      • dialogue     → TTS wav (already time-stretched to fit the slot)
                       mixed with the matching background slice via
                       sidechain-ducking, so music ducks under each line
                       then recovers — independently mastered per segment
      • all windows concatenated with FFmpeg concat demuxer (lossless,
        no filter graph complexity)

    Fault isolation: if any individual window fails its BG mix, that window
    falls back to TTS-only (or silence for gaps) without aborting the part.
    """
    clips_dir = os.path.join(work_dir, os.path.basename(out_wav) + "_clips")
    os.makedirs(clips_dir, exist_ok=True)

    # Sort segments and enforce non-overlap (same logic as old assemble_timeline
    # "push-forward" guard, but now it's windows that are concatenated so a
    # long segment simply extends its window rather than overlapping the next).
    segs_sorted = sorted(dubbed_segs, key=lambda s: s["start"])
    adjusted = []
    prev_end = 0.0
    for seg in segs_sorted:
        ws = max(prev_end, seg["start"])
        we = min(seg["end"], part_dur)
        if we - ws < 0.05:
            continue
        if ws > seg["start"] + 0.02:
            log(f"  segment at {seg['start']:.2f}s pushed to {ws:.2f}s "
                f"(previous line ran long by {ws - seg['start']:.2f}s)")
        adjusted.append({"start": ws, "end": we, "wav": seg["wav"]})
        prev_end = we

    # Build the ordered list of windows covering [0, part_dur]
    # Each entry: (rel_start, rel_end, kind, seg_or_None)
    windows: list[tuple] = []
    cursor = 0.0
    for seg in adjusted:
        if seg["start"] - cursor > 0.02:
            windows.append((cursor, seg["start"], "gap", None))
        windows.append((seg["start"], seg["end"], "dialogue", seg))
        cursor = seg["end"]
    if part_dur - cursor > 0.02:
        windows.append((cursor, part_dur, "gap", None))

    log(f"  Clip assembly: {len(windows)} windows "
        f"({sum(1 for w in windows if w[2]=='dialogue')} dialogue, "
        f"{sum(1 for w in windows if w[2]=='gap')} gap)")

    # Generate one WAV per window
    pieces: list[str] = []
    for idx, (ws, we, kind, seg) in enumerate(windows):
        dur = we - ws
        if dur < 0.005:
            continue
        piece = os.path.join(clips_dir, f"w{idx:04d}.wav")
        abs_start = part_abs_start + ws   # position inside the full bg track

        if kind == "gap" or seg is None:
            # ── Gap: clean background music (no dialogue) ──────────────────
            if bg_path and os.path.exists(bg_path):
                try:
                    ffrun("-i", bg_path,
                          "-ss", f"{abs_start:.6f}",
                          "-t",  f"{dur:.6f}",
                          "-ar", "44100", "-ac", "2", piece)
                except Exception as e:
                    log(f"  gap window {idx} bg slice failed ({e}) — using silence")
                    ffrun("-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                          "-t", f"{dur:.6f}", piece)
            else:
                # No separated background — silence
                # (original mixed audio can't be used cleanly here because it
                # contains the Hindi voice we just replaced in adjacent windows)
                ffrun("-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                      "-t", f"{dur:.6f}", piece)

        else:
            # ── Dialogue: TTS + background slice, independently mastered ───
            tts_wav = seg["wav"]

            if bg_path and os.path.exists(bg_path):
                bg_slice = piece + "_bg.wav"
                try:
                    ffrun("-i", bg_path,
                          "-ss", f"{abs_start:.6f}",
                          "-t",  f"{dur:.6f}",
                          "-ar", "44100", "-ac", "2", bg_slice)
                    mix_background(tts_wav, bg_slice, piece, dur)
                except Exception as e:
                    log(f"  dialogue window {idx} BG mix failed ({e}) — TTS only")
                    ffrun("-i", tts_wav,
                          "-af", f"apad=whole_dur={dur:.6f}",
                          "-t",  f"{dur:.6f}",
                          "-ar", "44100", "-ac", "2", piece)
            else:
                # No background separation — just the TTS, padded to exact slot
                try:
                    ffrun("-i", tts_wav,
                          "-af", f"apad=whole_dur={dur:.6f}",
                          "-t",  f"{dur:.6f}",
                          "-ar", "44100", "-ac", "2", piece)
                except Exception as e:
                    log(f"  dialogue window {idx} TTS trim failed ({e}) — silence")
                    ffrun("-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                          "-t", f"{dur:.6f}", piece)

        if os.path.exists(piece) and os.path.getsize(piece) > 0:
            pieces.append(piece)

    if not pieces:
        log("  No pieces generated — writing silence for this part")
        ffrun("-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
              "-t", f"{part_dur:.6f}", out_wav)
        return

    if len(pieces) == 1:
        shutil.copy(pieces[0], out_wav)
    else:
        concat_list = os.path.join(clips_dir, "concat.txt")
        with open(concat_list, "w") as f:
            for p in pieces:
                f.write(f"file '{os.path.abspath(p)}'\n")
        ffrun("-f", "concat", "-safe", "0", "-i", concat_list,
              "-ar", "44100", "-ac", "2", out_wav)

def mix_background(tts_audio: str, bg_audio: str, out: str, dur: float):
    """
    Mix TTS audio with background music using sidechain ducking.

    Problem being solved: a static volume=0.2 attenuation on the background doesn't
    account for varying music loudness — when the source video has a loud music section
    the background track still overwhelms the dubbed speech even at 20%.

    Fix:
    1. Loudnorm the background to a consistent target level FIRST, so loud music
       sections are already levelled before they reach the mixer.
    2. Use FFmpeg sidechaincompress: the TTS speech acts as the sidechain — whenever
       speech is active the background is compressed aggressively (ratio 8:1, fast
       5ms attack), and it recovers smoothly over 400ms when speech stops.  This is
       the same "auto-duck" technique used in broadcast/podcast production.
    3. Mix the original (loudnormed) TTS with the ducked background, then apply a
       final loudnorm to keep the overall output at broadcast loudness.
    """
    try:
        ffrun(
            "-i", tts_audio, "-i", bg_audio,
            "-filter_complex",
            # TTS: normalise to -14 LUFS so it has enough headroom above the background
            f"[0]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[t];"
            # Background: loop to cover the full part, then normalise to a
            # moderate -22 LUFS so it sits clearly UNDER the voice before ducking.
            # The atrim+aloop combo keeps it from suddenly cutting at clip end.
            f"[1]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{dur},aloop=0:size=2147483647,"
            f"loudnorm=I=-22:TP=-1.5:LRA=11[b];"
            # Sidechain compress: [b] is the signal being ducked, [t] is the sidechain.
            # threshold=0.02  → ducks whenever speech is above ~ -34 dBFS (very light)
            # ratio=8         → 8:1 compression — aggressive duck under dialogue
            # attack=5ms      → reacts almost immediately when speech starts
            # release=400ms   → smooth, natural fade-back after each line ends
            # level_sc=0.5    → modest sidechain gain so whisper-quiet TTS still triggers
            f"[b][t]sidechaincompress=threshold=0.02:ratio=8:attack=5:release=400:"
            f"level_sc=0.5[bgducked];"
            # Final mix: TTS on top of the ducked background.
            # normalize=0 keeps relative levels intact; loudnorm brings the whole
            # mix to a standard -16 LUFS broadcast target.
            f"[t][bgducked]amix=inputs=2:normalize=0,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11[out]",
            "-map", "[out]", "-ar", "44100", "-ac", "2", out,
        )
    except Exception as e:
        # sidechaincompress might not be available in all FFmpeg builds.
        # Fall back to simple loudnorm + fixed low-level background mix.
        log(f"Sidechain ducking failed ({e}), falling back to static background mix")
        ffrun(
            "-i", tts_audio, "-i", bg_audio,
            "-filter_complex",
            f"[0]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[t];"
            f"[1]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{dur},aloop=0:size=2147483647,"
            f"loudnorm=I=-28:TP=-1.5:LRA=11[bq];"
            f"[t][bq]amix=inputs=2:normalize=0,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11[out]",
            "-map", "[out]", "-ar", "44100", "-ac", "2", out,
        )

def build_video(input_video: str, audio: str, out: str):
    ffrun(
        "-i", input_video, "-i", audio,
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "256k", "-ar", "44100",
        "-map", "0:v:0", "-map", "1:a:0",
        "-movflags", "+faststart",
        "-shortest", out,
    )

# ── Main pipeline ────────────────────────────────────────────────────────────
def run_dubbing(job_id, input_path, output_dir, voice_role,
                whisper_model, num_speakers, separate_background):
    global PROGRESS_FILE
    PROGRESS_FILE = os.path.join(output_dir, "progress.json")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    segs_dir = os.path.join(output_dir, "segments")
    Path(segs_dir).mkdir(exist_ok=True)

    try:
        # ── 1. Probe ────────────────────────────────────────────────────────
        update_progress("extracting", 3, "Probing video…")
        info = probe(input_path)
        vid_dur = float(info["format"]["duration"])
        log(f"Video duration: {vid_dur:.1f}s")

        # ── 2. Vocal separation ─────────────────────────────────────────────
        update_progress("separating", 8,
                        "Separating vocals from background music (demucs)…")
        if separate_background:
            vocals_16k, bg_path, used_demucs = separate_vocals_demucs(input_path, output_dir)
        else:
            vocals_16k = os.path.join(output_dir, "audio_16k.wav")
            extract_audio(input_path, vocals_16k)
            bg_path = None
            used_demucs = False

        if not vocals_16k or not os.path.exists(vocals_16k):
            vocals_16k = os.path.join(output_dir, "audio_16k.wav")
            extract_audio(input_path, vocals_16k)
            used_demucs = False

        # True vocal isolation didn't happen, so whatever ASR transcribes on
        # still has background music mixed in — flag this so the ASR stage
        # brings in the Groq AI fallback for the spots that trips up.
        mixed_background = not used_demucs
        if mixed_background:
            log("Vocals/background were NOT cleanly separated — the "
                "transcription stage will use Groq AI as a secondary "
                "opinion on any dialogue local whisper struggles with")

        # ── 3. Transcribe ───────────────────────────────────────────────────
        update_progress("transcribing", 18,
                        f"Transcribing Hindi speech — faster-whisper {whisper_model}…")
        segments = transcribe(vocals_16k, whisper_model, mixed_background=mixed_background)
        if not segments:
            raise RuntimeError("No speech detected in video. Check that the video has a Hindi audio track.")

        with open(os.path.join(output_dir, "transcription.json"), "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

        # ── 4. Speaker detection ────────────────────────────────────────────
        update_progress("detecting_speakers", 30,
                        f"Detecting {num_speakers} speaker(s) with resemblyzer…")
        labels = detect_speakers(vocals_16k, segments, num_speakers)

        # ── 5. Reference clips ──────────────────────────────────────────────
        update_progress("extracting_voices", 38,
                        "Extracting voice reference clips (noise-reduced)…")
        ref_clips = extract_references(vocals_16k, segments, labels,
                                       num_speakers, output_dir)

        # Build speaker manifest — every character gets their own cloned voice
        # (primary) plus their own distinct fallback voice (last resort only).
        all_sp = sorted(set(labels))
        fallback_voices = resolve_fallback_voices(output_dir, all_sp, voice_role)
        speakers = []
        for sp in all_sp:
            ref = ref_clips.get(sp, "")
            speakers.append({
                "id": f"speaker_{sp+1}",
                "label": f"Speaker {sp+1}",
                "speakerIndex": sp,
                "voiceId": fallback_voices.get(sp, voice_role),
                "voiceName": fallback_voices.get(sp, voice_role),
                "refWav": ref,
                "refWavRel": os.path.relpath(ref, output_dir) if ref else None,
                "sampleUrl": f"/api/jobs/{job_id}/speakers/speaker_{sp+1}/sample" if ref else None,
            })
        with open(os.path.join(output_dir, "speakers.json"), "w") as f:
            json.dump(speakers, f, indent=2)
        log(f"Speakers: {len(all_sp)} character(s), fallback voices: {fallback_voices}")

        # ── 6. Translate ────────────────────────────────────────────────────
        update_progress("translating", 44, "Translating Hindi → English…")
        translated = translate_segments(segments)

        for t, sp in zip(translated, labels):
            t["speaker"] = sp
        with open(os.path.join(output_dir, "translation.json"), "w", encoding="utf-8") as f:
            json.dump(translated, f, ensure_ascii=False, indent=2)

        # ── 7+8+9. Dub every segment then assemble the full video audio ─────────
        #
        # Architecture (no clips)
        # ────────────────────────
        # • TTS runs sequentially — _tts_inference_lock inside tts_clone_segment
        #   prevents two threads calling the shared model simultaneously.
        # • FFmpeg rubberband time-stretch is submitted to a thread pool right
        #   after each TTS call so stretch jobs overlap with subsequent TTS calls.
        # • Once all segments are dubbed and stretched, a single assembly pass
        #   covers the entire video timeline — no clip boundaries, no seam
        #   artifacts, no silent gaps where clips used to be stitched together.

        from concurrent.futures import ThreadPoolExecutor

        # edge-tts is a cloud service — no model to load locally
        update_progress("dubbing", 50, "Dubbing segments with Microsoft neural voices…")

        n_total   = len(translated)
        ok_count  = 0
        fail_count = 0

        # Stretch pool — FFmpeg time-stretch runs in parallel with the next TTS call
        _stretch_pool = ThreadPoolExecutor(
            max_workers=min(4, max(1, os.cpu_count() or 2))
        )
        _stretch_map: dict[int, tuple] = {}

        for si, seg in enumerate(translated):
            text    = seg.get("en", "").strip()
            if not text:
                continue
            sp      = seg["speaker"]
            seg_dur = seg["end"] - seg["start"]
            voice   = fallback_voices.get(sp, voice_role)

            raw_wav   = os.path.join(segs_dir, f"raw_{si:04d}.wav")
            final_wav = os.path.join(segs_dir, f"tts_{si:04d}.wav")

            update_progress(
                "dubbing",
                50 + int(40 * si / max(n_total, 1)),
                f"Segment {si+1}/{n_total} · {voice}…",
            )
            ok = tts_segment(text, raw_wav, voice)
            if ok:
                ok_count += 1
            else:
                fail_count += 1

            if not os.path.exists(raw_wav) or os.path.getsize(raw_wav) < 100:
                log(f"Seg {si}: TTS produced no audio — skipping")
                continue

            if seg_dur > 0.3:
                fut = _stretch_pool.submit(time_stretch, raw_wav, final_wav, seg_dur)
            else:
                shutil.copy(raw_wav, final_wav)
                fut = None
            _stretch_map[si] = (fut, final_wav, seg["start"], seg["end"])

        _stretch_pool.shutdown(wait=True)

        dubbed_segs: list[dict] = []
        for si in sorted(_stretch_map):
            fut, final_wav, start, end = _stretch_map[si]
            if fut is not None:
                try:
                    fut.result()
                except Exception as e:
                    log(f"Seg {si}: time-stretch failed ({e}) — using raw TTS")
                    raw_wav = os.path.join(segs_dir, f"raw_{si:04d}.wav")
                    if os.path.exists(raw_wav):
                        shutil.copy(raw_wav, final_wav)
            if os.path.exists(final_wav) and os.path.getsize(final_wav) > 0:
                dubbed_segs.append({"start": start, "end": end, "wav": final_wav})

        log(f"TTS done: {ok_count} OK, {fail_count} failed, {n_total} segment(s)")

        # ── Assemble full audio track (whole video = one pass, no clip seams) ──
        update_progress("assembling", 90,
                        f"Assembling {len(dubbed_segs)} segments into final audio…")
        final_audio = os.path.join(output_dir, "final_audio.wav")
        assemble_audio_clip_based(
            dubbed_segs,   # absolute timeline positions (part_abs_start = 0)
            vid_dur,       # full video duration
            bg_path,       # separated background track (or None)
            0.0,           # this "part" starts at t=0 — it IS the whole video
            final_audio,
            output_dir,
        )

        # ── 10. Build final video ────────────────────────────────────────────
        update_progress("assembling", 97, "Encoding final dubbed video…")
        stem = Path(input_path).stem
        out_video = os.path.join(output_dir, f"dubbed_{stem}.mp4")
        build_video(input_path, final_audio, out_video)

        if not os.path.exists(out_video) or os.path.getsize(out_video) < 1000:
            raise RuntimeError("Output video missing or empty after encoding")

        actual_dur = duration(out_video)

        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump({
                "output_file": os.path.basename(out_video),
                "output_path": out_video,
                "duration": actual_dur,
                "segments_total": n_total,
                "segments_ok": ok_count,
                "segments_failed": fail_count,
                "tts_mode": "edge-tts (Microsoft Azure neural voices)",
                "speakers": len(all_sp),
            }, f, indent=2)

        update_progress(
            "completed", 100,
            f"Done! {ok_count}/{n_total} segments dubbed · "
            f"{len(all_sp)} speaker(s) · {actual_dur:.0f}s video"
        )
        log(f"Output: {out_video}")

    except Exception as e:
        log(f"FATAL: {e}\n{traceback.format_exc()}")
        update_progress("failed", 0, str(e)[:400])
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--job-id",       required=True)
    p.add_argument("--input",        required=True)
    p.add_argument("--output-dir",   required=True)
    p.add_argument("--voice",        default="en-US-GuyNeural")
    p.add_argument("--model",        default="large-v3")
    p.add_argument("--num-speakers", type=int, default=2)
    p.add_argument("--separate-bg",  action="store_true")
    args = p.parse_args()

    log(f"Job {args.job_id} | model={args.model} speakers={args.num_speakers} voice={args.voice}")
    run_dubbing(
        job_id=args.job_id,
        input_path=args.input,
        output_dir=args.output_dir,
        voice_role=args.voice,
        whisper_model=args.model,
        num_speakers=args.num_speakers,
        separate_background=args.separate_bg,
    )
