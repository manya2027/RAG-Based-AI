"""Step 2: transcribe each audio file with OpenAI Whisper into timestamped chunks.

Each lecture becomes ``<audio name>.json`` containing a list of chunks
(number, title, start, end, text) plus the full transcript.
"""

import json
from pathlib import Path

from . import config

AUDIO_EXTS = {".mp3", ".wav", ".m4a"}


def run(
    audios_dir: Path = config.AUDIOS_DIR,
    transcripts_dir: Path = config.TRANSCRIPTS_DIR,
    model_name: str = config.WHISPER_MODEL,
    language: str = config.SOURCE_LANGUAGE,
) -> None:
    import whisper  # imported lazily: it is heavy and only needed for this step

    if not audios_dir.exists():
        raise SystemExit(f"No audio folder at {audios_dir}. Run the `extract` step first.")

    audio_files = sorted(p for p in audios_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not audio_files:
        raise SystemExit(f"No audio files found in {audios_dir}.")

    transcripts_dir.mkdir(parents=True, exist_ok=True)
    model = whisper.load_model(model_name)

    for audio in audio_files:
        out = transcripts_dir / f"{audio.name}.json"
        if out.exists():
            print(f"[skip] {out.name}")
            continue

        number, _, title = audio.stem.partition("_")
        number = str(int(number)) if number.isdigit() else number
        print(f"[transcribe] #{number} {title}")

        # task="translate" makes Whisper output English regardless of the spoken language
        result = model.transcribe(str(audio), language=language, task="translate")

        chunks = [
            {
                "number": number,
                "title": title,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
            for seg in result["segments"]
        ]
        out.write_text(
            json.dumps({"chunks": chunks, "text": result["text"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
