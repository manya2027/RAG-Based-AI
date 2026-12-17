"""Central configuration. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

VIDEOS_DIR = Path(os.getenv("RAG_VIDEOS_DIR", ROOT_DIR / "data" / "videos"))
AUDIOS_DIR = Path(os.getenv("RAG_AUDIOS_DIR", ROOT_DIR / "data" / "audios"))
TRANSCRIPTS_DIR = Path(os.getenv("RAG_TRANSCRIPTS_DIR", ROOT_DIR / "data" / "transcripts"))
INDEX_PATH = Path(os.getenv("RAG_INDEX_PATH", ROOT_DIR / "data" / "embeddings.joblib"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "bge-m3")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3.2")

WHISPER_MODEL = os.getenv("RAG_WHISPER_MODEL", "large-v2")
SOURCE_LANGUAGE = os.getenv("RAG_SOURCE_LANGUAGE", "hi")

COURSE_NAME = os.getenv("RAG_COURSE_NAME", "Web Development")
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
EMBED_BATCH_SIZE = int(os.getenv("RAG_EMBED_BATCH_SIZE", "64"))
