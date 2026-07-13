#!/usr/bin/env python3
"""
Video Dubbing Worker: Hindi → English
Calls pyvideotrans CLI (github.com/jianchang512/pyvideotrans) directly via uv run.

pyvideotrans CLI providers used (all free, no API keys):
  --recogn_type 0  → faster-whisper  (local speech recognition)
  --translate_type 0 → Google Translate  (free web API, no key needed)
  --tts_type 0     → Edge-TTS  (Microsoft Edge free TTS, no key needed)
  --is_separate    → separate vocals from background music
"""

import sys
import json
import os
import subprocess
import threading
import time
import re
import shutil
from pathlib import Path

PYVIDEOTRANS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "pyvideotrans")
PYVIDEOTRANS_DIR = os.path.abspath(PYVIDEOTRANS_DIR)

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


def parse_pyvideotrans_progress(line: str):
    """
    Parse pyvideotrans verbose output lines to extract progress stages.
    Returns (stage, percent, message) or None.
    """
    line = line.strip()
    if not line:
        return None

    # Map known pyvideotrans log patterns to stages
    patterns = [
        (r"(?i)(extract|audio|分离|提取)", "extracting", 10, "Extracting audio from video..."),
        (r"(?i)(recogni|transcri|语音识别|whisper|STT|stt)", "transcribing", 25, "Transcribing Hindi speech..."),
        (r"(?i)(translat|翻译|STS|sts)", "translating", 50, "Translating Hindi to English..."),
        (r"(?i)(dub|TTS|tts|配音|speech|synth)", "generating_speech", 65, "Generating English speech..."),
        (r"(?i)(assembl|合成|merg|mix|final|output|视频合成)", "assembling", 85, "Assembling final video..."),
        (r"(?i)(done|complete|success|完成|Task completed)", "completed", 100, "Dubbing complete!"),
        (r"(?i)(error|fail|错误|失败)", "failed", 0, line[:200]),
    ]

    for pattern, stage, percent, message in patterns:
        if re.search(pattern, line):
            return stage, percent, message

    return None


def monitor_output(proc, job_id: str):
    """Read process output line by line and update progress."""
    current_percent = 5
    last_stage = "starting"

    def read_stream(stream, prefix):
        nonlocal current_percent, last_stage
        for raw_line in stream:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            log(f"{prefix}: {line}")

            result = parse_pyvideotrans_progress(line)
            if result:
                stage, percent, message = result
                # Only move progress forward
                if percent > current_percent or stage != last_stage:
                    current_percent = max(current_percent, percent)
                    last_stage = stage
                    update_progress(stage, current_percent, message)

    t_stdout = threading.Thread(target=read_stream, args=(proc.stdout, "OUT"))
    t_stderr = threading.Thread(target=read_stream, args=(proc.stderr, "ERR"))
    t_stdout.start()
    t_stderr.start()
    t_stdout.join()
    t_stderr.join()


def find_output_video(output_dir: str, stem: str) -> str | None:
    """Find the dubbed output video in the pyvideotrans output directory."""
    # pyvideotrans writes output to <output_dir>/<stem_without_ext>/
    candidates = []

    for root, dirs, files in os.walk(output_dir):
        for f in files:
            if f.endswith((".mp4", ".mkv", ".avi")):
                candidates.append(os.path.join(root, f))

    if not candidates:
        return None

    # Prefer the largest MP4 (most likely to be the final video)
    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return candidates[0]


def run_dubbing(
    job_id: str,
    input_path: str,
    output_dir: str,
    voice_role: str,
    whisper_model: str,
    num_speakers: int,
    separate_background: bool,
):
    """
    Run the full Hindi→English dubbing pipeline via pyvideotrans CLI.

    pyvideotrans CLI docs: https://pyvideotrans.com/cli
    Repo: https://github.com/jianchang512/pyvideotrans
    """
    global PROGRESS_FILE
    PROGRESS_FILE = os.path.join(output_dir, "progress.json")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    update_progress("starting", 2, "Initialising pyvideotrans pipeline...")

    # Verify pyvideotrans repo is available
    cli_py = os.path.join(PYVIDEOTRANS_DIR, "cli.py")
    if not os.path.exists(cli_py):
        update_progress("failed", 0, f"pyvideotrans repo not found at {PYVIDEOTRANS_DIR}")
        sys.exit(1)

    # Build pyvideotrans CLI command
    # Using free providers only (no API keys required):
    #   --recogn_type 0  = faster-whisper (local)
    #   --translate_type 0 = Google Translate (free web)
    #   --tts_type 0     = Edge-TTS (free Microsoft)
    cmd = [
        "uv", "run", "python", "cli.py",
        "--task", "vtv",
        "--name", os.path.abspath(input_path),
        "--output-dir", os.path.abspath(output_dir),
        "--source_language_code", "hi",
        "--target_language_code", "en",
        "--recogn_type", "0",          # faster-whisper (local, free)
        "--model_name", whisper_model,  # tiny/base/small/medium/large-v3
        "--translate_type", "0",        # Google Translate (free, no API key)
        "--tts_type", "0",             # Edge-TTS (free, no API key)
        "--voice_role", voice_role,
        "--subtitle_type", "0",        # no subtitle burned into video
        "-v",                          # verbose logging
    ]

    if separate_background:
        cmd.append("--is_separate")    # separate vocals / preserve background music

    log(f"Running pyvideotrans CLI from: {PYVIDEOTRANS_DIR}")
    log(f"Command: {' '.join(cmd)}")
    update_progress("extracting", 5, "Starting pyvideotrans... (this may take a few minutes on first run)")

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=PYVIDEOTRANS_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        monitor_output(proc, job_id)
        proc.wait()

        if proc.returncode != 0:
            update_progress("failed", 0, f"pyvideotrans exited with code {proc.returncode}")
            sys.exit(1)

    except FileNotFoundError:
        update_progress("failed", 0, "uv not found. Make sure uv is installed.")
        sys.exit(1)
    except Exception as e:
        update_progress("failed", 0, str(e))
        sys.exit(1)

    # Find output video (pyvideotrans writes to output_dir subdirectory)
    stem = Path(input_path).stem
    output_video = find_output_video(output_dir, stem)

    if not output_video:
        update_progress("failed", 0, "Output video not found after processing. Check logs.")
        sys.exit(1)

    # Move to canonical location
    final_path = os.path.join(output_dir, f"dubbed_{stem}.mp4")
    if output_video != final_path:
        shutil.move(output_video, final_path)

    # Try to get duration
    duration = 0.0
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", final_path],
            capture_output=True, text=True, timeout=30
        )
        data = json.loads(result.stdout)
        duration = float(data["format"]["duration"])
    except Exception:
        pass

    # Write result manifest
    with open(os.path.join(output_dir, "result.json"), "w") as f:
        json.dump({
            "output_file": os.path.basename(final_path),
            "output_path": final_path,
            "duration": duration,
        }, f, indent=2)

    update_progress("completed", 100, "Dubbing complete! Download your video below.")
    log(f"Done. Output: {final_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dubbing worker — wraps pyvideotrans CLI")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--voice", default="en-US-GuyNeural")
    parser.add_argument("--model", default="base")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--separate-bg", action="store_true")

    args = parser.parse_args()
    log(f"Job {args.job_id} | voice={args.voice} model={args.model} speakers={args.num_speakers}")

    run_dubbing(
        job_id=args.job_id,
        input_path=args.input,
        output_dir=args.output_dir,
        voice_role=args.voice,
        whisper_model=args.model,
        num_speakers=args.num_speakers,
        separate_background=args.separate_bg,
    )
