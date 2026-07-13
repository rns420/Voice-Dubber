#!/usr/bin/env python3
"""
Video Dubbing Worker: Hindi → English with Voice Cloning
=========================================================
Pipeline (all free, no API keys):
  1. FFmpeg          — extract audio from video
  2. faster-whisper  — transcribe Hindi speech with timestamps (same as pyvideotrans)
  3. resemblyzer     — embed each segment to detect speakers
  4. K-means         — cluster embeddings into N speakers
  5. Google Translate (free web API) — translate Hindi → English
  6. Coqui XTTS v2   — generate English TTS in each speaker's cloned voice
                        (reference clip extracted from the original Hindi audio)
  7. FFmpeg          — assemble: replace Hindi audio, optionally mix background music

Libraries mirror what pyvideotrans (github.com/jianchang512/pyvideotrans) uses
for its local voice-cloning pipeline.
"""

import sys
import json
import os
import asyncio
import subprocess
import shutil
import time
import random
import math
import re
from pathlib import Path

PROGRESS_FILE = None


def log(msg: str):
    print(f"[WORKER] {msg}", flush=True)


def update_progress(stage: str, percent: int, message: str):
    if PROGRESS_FILE:
        data = {"stage": stage, "percent": percent, "message": message}
        tmp = PROGRESS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, PROGRESS_FILE)
    log(f"[{percent}%] {stage}: {message}")


# ─── FFmpeg helpers ────────────────────────────────────────────────────────────

def get_video_info(video_path: str) -> dict:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_format", "-show_streams", video_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return json.loads(r.stdout)


def extract_audio_wav(video_path: str, out_wav: str, sr: int = 16000, mono: bool = True):
    """Extract audio as WAV at given sample rate."""
    channels = "1" if mono else "2"
    cmd = ["ffmpeg", "-y", "-i", video_path,
           "-vn", "-ar", str(sr), "-ac", channels, "-f", "wav", out_wav]
    subprocess.run(cmd, capture_output=True, check=True, timeout=300)


def extract_clip(in_wav: str, out_wav: str, start: float, end: float):
    """Cut a segment from a WAV file."""
    duration = end - start
    cmd = ["ffmpeg", "-y", "-i", in_wav, "-ss", str(start), "-t", str(duration),
           "-ar", "22050", "-ac", "1", out_wav]
    subprocess.run(cmd, capture_output=True, check=True, timeout=60)


def extract_background_audio(video_path: str, bg_path: str):
    """Extract background/music by removing center-panned vocals (phase cancellation)."""
    probe_cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_streams", "-select_streams", "a:0", video_path]
    r = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
    streams = json.loads(r.stdout).get("streams", [])
    channels = streams[0].get("channels", 1) if streams else 1

    if channels >= 2:
        filt = ("[0:a]pan=stereo|c0=c0-c1|c1=c1-c0,"
                "highpass=f=80,lowpass=f=8000[bg]")
    else:
        filt = ("[0:a]equalizer=f=300:width_type=h:width=200:g=-10,"
                "equalizer=f=3000:width_type=h:width=2000:g=-8[bg]")

    cmd = ["ffmpeg", "-y", "-i", video_path, "-filter_complex", filt,
           "-map", "[bg]", "-ar", "44100", "-ac", "2", bg_path]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0:
        cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-ar", "44100", "-ac", "2", bg_path]
        subprocess.run(cmd, capture_output=True, check=True, timeout=300)


def assemble_audio_track(tts_segments: list, video_duration: float, output_dir: str) -> str:
    """
    Place each TTS WAV at the correct timestamp using FFmpeg adelay,
    mix them all into a single audio track.
    """
    if not tts_segments:
        silence = os.path.join(output_dir, "silence.wav")
        cmd = ["ffmpeg", "-y", "-f", "lavfi",
               "-i", f"anullsrc=r=44100:cl=stereo", "-t", str(video_duration), silence]
        subprocess.run(cmd, capture_output=True, check=True, timeout=60)
        return silence

    assembled = os.path.join(output_dir, "assembled_tts.wav")
    inputs = ["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo", "-t", str(video_duration)]
    filter_parts = [f"[0]atrim=0:{video_duration}[base]"]
    cur = "base"

    for idx, seg in enumerate(tts_segments, start=1):
        delay_ms = int(seg["start"] * 1000)
        wav = seg["wav"]

        # Normalise to 44100/stereo
        norm = wav.replace(".wav", "_norm.wav")
        subprocess.run(["ffmpeg", "-y", "-i", wav, "-ar", "44100", "-ac", "2", norm],
                       capture_output=True, check=True, timeout=30)

        inputs.extend(["-i", norm])
        nxt = f"mix{idx}"
        filter_parts.append(f"[{idx}]adelay={delay_ms}|{delay_ms}[d{idx}]")
        filter_parts.append(f"[{cur}][d{idx}]amix=inputs=2:normalize=0[{nxt}]")
        cur = nxt

    filter_parts.append(f"[{cur}]aformat=sample_rates=44100:channel_layouts=stereo[out]")
    filt = ";".join(filter_parts)

    cmd = ["ffmpeg", "-y"] + inputs + ["-filter_complex", filt, "-map", "[out]",
                                        "-ar", "44100", "-ac", "2", assembled]
    log("Assembling TTS audio timeline…")
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg assemble error:\n{r.stderr.decode()[:500]}")
    return assembled


def mix_with_background(tts_audio: str, bg_audio: str, final_audio: str, duration: float):
    cmd = ["ffmpeg", "-y", "-i", tts_audio, "-i", bg_audio,
           "-filter_complex",
           f"[0]aformat=sample_rates=44100:channel_layouts=stereo[t];"
           f"[1]aformat=sample_rates=44100:channel_layouts=stereo,atrim=0:{duration}[b];"
           f"[b]volume=0.25[bq];"
           f"[t][bq]amix=inputs=2:normalize=0[out]",
           "-map", "[out]", "-ar", "44100", "-ac", "2", final_audio]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0:
        log("Mix failed, using TTS-only audio")
        shutil.copy(tts_audio, final_audio)


def build_final_video(input_video: str, audio_path: str, output_path: str):
    cmd = ["ffmpeg", "-y", "-i", input_video, "-i", audio_path,
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_path]
    log("Muxing dubbed audio into video…")
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"Final video error:\n{r.stderr.decode()[:500]}")


# ─── ASR (faster-whisper) ──────────────────────────────────────────────────────

def transcribe(audio_path: str, model_name: str = "base") -> list:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("faster-whisper not installed: pip install faster-whisper")

    log(f"Loading Whisper '{model_name}' on CPU…")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio_path, language="hi",
                                vad_filter=True,
                                vad_parameters={"min_silence_duration_ms": 400})
    results = [{"start": s.start, "end": s.end, "text": s.text.strip()}
               for s in segs if s.text.strip()]
    log(f"Transcription: {len(results)} segments")
    return results


# ─── Speaker detection (resemblyzer) ──────────────────────────────────────────

def detect_speakers(audio_16k_path: str, segments: list, num_speakers: int) -> list:
    """
    Returns a per-segment speaker index list (same length as segments).
    Uses resemblyzer VoiceEncoder + K-means clustering.
    """
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        import numpy as np
        from sklearn.cluster import KMeans
    except ImportError:
        raise RuntimeError("Install: pip install resemblyzer scikit-learn")

    import soundfile as sf

    log("Loading audio for speaker detection…")
    wav_full, sr = sf.read(audio_16k_path)
    if wav_full.ndim > 1:
        wav_full = wav_full.mean(axis=1)

    encoder = VoiceEncoder("cpu")
    embeddings = []
    valid_idx = []

    for i, seg in enumerate(segments):
        start_s = int(seg["start"] * sr)
        end_s   = int(seg["end"] * sr)
        clip = wav_full[start_s:end_s]
        if len(clip) < sr * 0.5:           # skip clips shorter than 0.5 s
            embeddings.append(None)
            continue
        try:
            clip_f32 = clip.astype("float32")
            embed = encoder.embed_utterance(preprocess_wav(clip_f32, sr))
            embeddings.append(embed)
            valid_idx.append(i)
        except Exception:
            embeddings.append(None)

    if not valid_idx:
        log("Speaker detection failed (no valid clips); assigning all to speaker_1")
        return [0] * len(segments)

    n = min(num_speakers, len(valid_idx))
    valid_embeds = [embeddings[i] for i in valid_idx]

    if n == 1:
        labels_valid = [0] * len(valid_embeds)
    else:
        km = KMeans(n_clusters=n, n_init=10, random_state=42)
        labels_valid = km.fit_predict(valid_embeds).tolist()

    # Map back: invalid clips get nearest valid neighbour's label
    labels = [None] * len(segments)
    for pos, orig_i in enumerate(valid_idx):
        labels[orig_i] = labels_valid[pos]

    last = 0
    for i in range(len(labels)):
        if labels[i] is None:
            labels[i] = last
        else:
            last = labels[i]

    log(f"Speaker detection: {n} speakers across {len(segments)} segments")
    return labels


# ─── Reference clip extraction ────────────────────────────────────────────────

def extract_reference_clips(audio_16k_path: str, segments: list,
                            speaker_labels: list, num_speakers: int,
                            output_dir: str) -> dict:
    """
    For each speaker, find the longest continuous block of their segments
    and extract a 10–30 s reference WAV from it.
    Returns {speaker_idx: path_to_wav_22050hz}.
    """
    import soundfile as sf
    import numpy as np

    wav, sr = sf.read(audio_16k_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    speaker_clips: dict = {}  # speaker_idx → list of (start_sec, end_sec)
    for seg, sp in zip(segments, speaker_labels):
        speaker_clips.setdefault(sp, []).append((seg["start"], seg["end"]))

    refs = {}
    for sp_idx, clips in speaker_clips.items():
        # Merge consecutive clips, pick the longest block
        clips.sort()
        merged = [list(clips[0])]
        for s, e in clips[1:]:
            if s - merged[-1][1] < 2.0:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        merged.sort(key=lambda x: x[1] - x[0], reverse=True)

        # Target 15 s (min 3 s, max 30 s)
        best_start, best_end = merged[0]
        dur = min(30.0, best_end - best_start)
        if dur < 3.0:
            # stitch multiple blocks
            stitched = []
            total = 0.0
            for s, e in merged:
                stitched.append((s, e))
                total += e - s
                if total >= 10.0:
                    break
            best_start = stitched[0][0]
            best_end   = stitched[-1][1]
            dur = sum(e - s for s, e in stitched)

        start_i = int(best_start * sr)
        end_i   = min(int(best_end * sr), len(wav))
        clip = wav[start_i:end_i]

        # Resample to 22050 for XTTS
        ref_path = os.path.join(output_dir, f"ref_speaker_{sp_idx + 1}.wav")
        tmp_16k  = ref_path + ".tmp16k.wav"
        sf.write(tmp_16k, clip, sr)
        subprocess.run(["ffmpeg", "-y", "-i", tmp_16k,
                        "-ar", "22050", "-ac", "1", ref_path],
                       capture_output=True, check=True, timeout=60)
        os.remove(tmp_16k)

        refs[sp_idx] = ref_path
        log(f"Speaker {sp_idx + 1} reference: {dur:.1f}s clip → {ref_path}")

    return refs


# ─── Translation ──────────────────────────────────────────────────────────────

def translate_batch(texts: list) -> list:
    """Google Translate web endpoint — free, no API key."""
    import requests as req

    url = "https://translate.googleapis.com/translate_a/single"
    headers = {"User-Agent": "Mozilla/5.0"}
    results = []

    batch_size = 5
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        combined = "\n||||\n".join(batch)
        try:
            r = req.get(url, params={"client": "gtx", "sl": "hi", "tl": "en",
                                      "dt": "t", "q": combined},
                        headers=headers, timeout=15)
            r.raise_for_status()
            en = "".join(item[0] for item in r.json()[0] if item[0])
            parts = en.split("||||")
            while len(parts) < len(batch):
                parts.append("")
            results.extend([p.strip() for p in parts])
        except Exception as e:
            log(f"Translation error batch {i}: {e}")
            results.extend(batch)
        time.sleep(0.3)

    return results


# ─── Voice Cloning TTS (Coqui XTTS v2) ────────────────────────────────────────

_xtts_model = None

def get_xtts():
    global _xtts_model
    if _xtts_model is not None:
        return _xtts_model

    try:
        from TTS.api import TTS
    except ImportError:
        raise RuntimeError(
            "Coqui TTS not installed.\n"
            "Run: pip install TTS\n"
            "(requires torch — pip install torch --index-url https://download.pytorch.org/whl/cpu)"
        )

    log("Loading XTTS v2 model (first run downloads ~1.9 GB)…")
    # Agree to model licence programmatically
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    _xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
    log("XTTS v2 ready")
    return _xtts_model


def clone_voice_tts(text: str, ref_wav: str, out_wav: str, language: str = "en"):
    """Generate speech in the speaker's cloned voice using Coqui XTTS v2."""
    tts = get_xtts()
    tts.tts_to_file(
        text=text,
        speaker_wav=ref_wav,
        language=language,
        file_path=out_wav,
    )


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_dubbing(
    job_id: str,
    input_path: str,
    output_dir: str,
    voice_role: str,           # fallback Edge-TTS voice if cloning unavailable
    whisper_model: str,
    num_speakers: int,
    separate_background: bool,
):
    global PROGRESS_FILE
    PROGRESS_FILE = os.path.join(output_dir, "progress.json")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    segs_dir = os.path.join(output_dir, "segments")
    Path(segs_dir).mkdir(exist_ok=True)

    try:
        # ── Step 1: probe & extract audio ──────────────────────────────────
        update_progress("extracting", 3, "Extracting audio from video…")
        info = get_video_info(input_path)
        video_duration = float(info["format"]["duration"])
        log(f"Duration: {video_duration:.1f}s")

        audio_16k = os.path.join(output_dir, "audio_16k.wav")
        extract_audio_wav(input_path, audio_16k, sr=16000, mono=True)

        bg_audio = None
        if separate_background:
            update_progress("extracting", 8, "Separating background music…")
            bg_audio = os.path.join(output_dir, "background.wav")
            try:
                extract_background_audio(input_path, bg_audio)
            except Exception as e:
                log(f"Background separation failed: {e}")
                bg_audio = None

        # ── Step 2: transcribe Hindi ────────────────────────────────────────
        update_progress("transcribing", 12, f"Transcribing Hindi speech (model: {whisper_model})…")
        segments = transcribe(audio_16k, whisper_model)

        if not segments:
            raise RuntimeError("No speech detected. Is this a Hindi audio track?")

        with open(os.path.join(output_dir, "transcription.json"), "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

        # ── Step 3: speaker detection ───────────────────────────────────────
        update_progress("detecting_speakers", 28,
                        f"Detecting speakers (target: {num_speakers})…")
        speaker_labels = detect_speakers(audio_16k, segments, num_speakers)

        # ── Step 4: extract reference clips per speaker ─────────────────────
        update_progress("extracting_refs", 38,
                        "Extracting voice reference clips for cloning…")
        ref_clips = extract_reference_clips(
            audio_16k, segments, speaker_labels,
            num_speakers, output_dir
        )

        # Build speaker manifest
        actual_speakers = sorted(set(speaker_labels))
        speakers_manifest = []
        for sp_idx in actual_speakers:
            ref = ref_clips.get(sp_idx, "")
            rel = os.path.relpath(ref, output_dir) if ref else None
            speakers_manifest.append({
                "id": f"speaker_{sp_idx + 1}",
                "label": f"Speaker {sp_idx + 1}",
                "speakerIndex": sp_idx,
                "voiceId": None,
                "voiceName": "Cloned (original voice)",
                "refWav": ref,
                "refWavRel": rel,
                "sampleUrl": f"/api/jobs/{job_id}/speakers/speaker_{sp_idx + 1}/sample" if ref else None,
            })

        with open(os.path.join(output_dir, "speakers.json"), "w") as f:
            json.dump(speakers_manifest, f, indent=2)

        # ── Step 5: translate ───────────────────────────────────────────────
        update_progress("translating", 45, "Translating Hindi → English…")
        hindi_texts = [s["text"] for s in segments]
        english_texts = translate_batch(hindi_texts)

        translated = [
            {"start": seg["start"], "end": seg["end"],
             "text": en, "original": hi, "speaker": speaker_labels[i]}
            for i, (seg, hi, en) in enumerate(zip(segments, hindi_texts, english_texts))
        ]

        with open(os.path.join(output_dir, "translation.json"), "w", encoding="utf-8") as f:
            json.dump(translated, f, ensure_ascii=False, indent=2)

        # ── Step 6: voice-clone TTS ─────────────────────────────────────────
        update_progress("cloning_voices", 55,
                        "Cloning voices & generating English speech…")
        tts_ok = []

        # Pre-load XTTS once
        xtts = None
        try:
            xtts = get_xtts()
        except Exception as e:
            log(f"XTTS unavailable ({e}); falling back to edge-tts")

        for i, seg in enumerate(translated):
            text = seg["text"].strip()
            if not text:
                continue

            sp_idx = seg["speaker"]
            ref = ref_clips.get(sp_idx)
            out_wav = os.path.join(segs_dir, f"tts_{i:04d}.wav")

            pct = 55 + int(35 * (i / len(translated)))
            update_progress("cloning_voices", pct,
                            f"Generating segment {i + 1}/{len(translated)} "
                            f"(Speaker {sp_idx + 1})…")

            if xtts and ref and os.path.exists(ref):
                try:
                    xtts.tts_to_file(
                        text=text,
                        speaker_wav=ref,
                        language="en",
                        file_path=out_wav,
                    )
                    if os.path.exists(out_wav) and os.path.getsize(out_wav) > 100:
                        tts_ok.append({"start": seg["start"], "end": seg["end"],
                                       "wav": out_wav, "speaker": sp_idx})
                        continue
                except Exception as e:
                    log(f"XTTS segment {i} failed: {e}")

            # Fallback: edge-tts
            try:
                import edge_tts, asyncio as aio

                async def _edge(txt, voice, path):
                    await edge_tts.Communicate(txt, voice).save(path)

                mp3 = out_wav.replace(".wav", ".mp3")
                aio.run(_edge(text, voice_role, mp3))
                subprocess.run(["ffmpeg", "-y", "-i", mp3, out_wav],
                               capture_output=True, check=True, timeout=60)
                if os.path.exists(out_wav):
                    tts_ok.append({"start": seg["start"], "end": seg["end"],
                                   "wav": out_wav, "speaker": sp_idx})
            except Exception as e2:
                log(f"Edge-TTS segment {i} also failed: {e2}")

        log(f"Generated {len(tts_ok)} / {len(translated)} segments")

        # ── Step 7: assemble audio track ────────────────────────────────────
        update_progress("assembling", 91, "Assembling final audio timeline…")
        tts_audio = assemble_audio_track(tts_ok, video_duration, output_dir)

        final_audio = os.path.join(output_dir, "final_audio.wav")
        if separate_background and bg_audio and os.path.exists(bg_audio):
            update_progress("assembling", 94, "Mixing with background music…")
            mix_with_background(tts_audio, bg_audio, final_audio, video_duration)
        else:
            shutil.copy(tts_audio, final_audio)

        # ── Step 8: mux video ───────────────────────────────────────────────
        update_progress("assembling", 97, "Encoding final dubbed video…")
        stem = Path(input_path).stem
        out_video = os.path.join(output_dir, f"dubbed_{stem}.mp4")
        build_final_video(input_path, final_audio, out_video)

        if not os.path.exists(out_video) or os.path.getsize(out_video) < 1000:
            raise RuntimeError("Output video missing or empty after mux")

        # ── Done ─────────────────────────────────────────────────────────
        duration = 0.0
        try:
            r = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                                 "-show_format", out_video],
                               capture_output=True, text=True, timeout=30)
            duration = float(json.loads(r.stdout)["format"]["duration"])
        except Exception:
            pass

        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump({
                "output_file": os.path.basename(out_video),
                "output_path": out_video,
                "duration": duration,
                "segments": len(translated),
                "speakers": len(actual_speakers),
            }, f, indent=2)

        update_progress("completed", 100,
                        f"Done! {len(tts_ok)} segments dubbed across "
                        f"{len(actual_speakers)} cloned voice(s).")
        log(f"Output: {out_video}")

    except Exception as e:
        import traceback
        log(f"FATAL: {e}\n{traceback.format_exc()}")
        update_progress("failed", 0, str(e))
        sys.exit(1)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Hindi→English video dubber with voice cloning")
    p.add_argument("--job-id",       required=True)
    p.add_argument("--input",        required=True)
    p.add_argument("--output-dir",   required=True)
    p.add_argument("--voice",        default="en-US-GuyNeural",
                   help="Fallback Edge-TTS voice when cloning fails")
    p.add_argument("--model",        default="base",
                   help="Whisper model: tiny|base|small|medium|large-v3")
    p.add_argument("--num-speakers", type=int, default=2)
    p.add_argument("--separate-bg",  action="store_true")

    args = p.parse_args()
    log(f"Job {args.job_id} | voice={args.voice} model={args.model} speakers={args.num_speakers}")

    run_dubbing(
        job_id        = args.job_id,
        input_path    = args.input,
        output_dir    = args.output_dir,
        voice_role    = args.voice,
        whisper_model = args.model,
        num_speakers  = args.num_speakers,
        separate_background = args.separate_bg,
    )
