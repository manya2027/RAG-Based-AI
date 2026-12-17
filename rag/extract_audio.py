"""Step 1: extract the audio track of every lecture video with ffmpeg.

Output files are named ``<number>_<title>.mp3`` so later steps can recover
the lecture number and title from the file name.
"""

import re
import shutil
import subprocess
from pathlib import Path

from . import config

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def parse_video_name(stem: str, fallback_number: int) -> tuple[str, str]:
    """Pull a lecture number and a clean title out of a video file name.

    Handles names like ``"Your First HTML Website ｜ Course #2 [abc123]"`` as well
    as simple ones like ``"02 - Your First HTML Website"``.
    """
    number_match = re.search(r"#\s*(\d+)", stem) or re.match(r"\s*(\d+)", stem)
    number = number_match.group(1) if number_match else str(fallback_number)

    title = re.split(r"\s*[｜|]\s*", stem)[0]
    title = re.sub(r"\[.*?\]", "", title)
    title = re.sub(r"^\s*\d+\s*[-_.]\s*", "", title).strip()
    title = title.replace("_", " ")
    return number, title or stem


def run(videos_dir: Path = config.VIDEOS_DIR, audios_dir: Path = config.AUDIOS_DIR) -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not installed or not on PATH.")
    if not videos_dir.exists():
        raise SystemExit(f"No videos folder at {videos_dir}. Put your lecture videos there first.")

    audios_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No video files found in {videos_dir}.")

    for i, video in enumerate(videos, start=1):
        number, title = parse_video_name(video.stem, i)
        out = audios_dir / f"{int(number):02d}_{title}.mp3"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        print(f"[audio] #{number} {title}")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", str(out)],
            check=True,
        )
