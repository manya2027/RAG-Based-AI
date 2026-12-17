"""Step 3: embed every transcript chunk and save the vector index to disk."""

import json
from pathlib import Path

import joblib
import pandas as pd

from . import config, llm


def run(
    transcripts_dir: Path = config.TRANSCRIPTS_DIR,
    index_path: Path = config.INDEX_PATH,
    batch_size: int = config.EMBED_BATCH_SIZE,
) -> pd.DataFrame:
    files = sorted(transcripts_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No transcripts found in {transcripts_dir}. Run the `transcribe` step first.")

    records = []
    for file in files:
        chunks = json.loads(file.read_text(encoding="utf-8"))["chunks"]
        print(f"[embed] {file.name} ({len(chunks)} chunks)")
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = llm.embed([c["text"] for c in batch])
            for chunk, vector in zip(batch, vectors):
                records.append({**chunk, "chunk_id": len(records), "embedding": vector})

    df = pd.DataFrame.from_records(records)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, index_path)
    print(f"Saved {len(df)} chunks to {index_path}")
    return df
