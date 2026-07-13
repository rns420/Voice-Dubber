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
If XTTS unavailable (model not yet downloaded, OOM, etc.), each segment falls back to edge-tts with the user-selected default voice.

## Speaker reference clips
Served at `/api/jobs/:id/speakers/:speakerId/sample` as audio/wav.
Path stored in `jobs/<id>/speakers.json[].refWav`.
