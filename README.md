# RAG-Based AI Teaching Assistant

A Retrieval-Augmented Generation (RAG) assistant that turns a folder of lecture videos into a searchable knowledge base. Ask a question in plain English and it tells you **which video covers it and at what timestamp**, so you can jump straight to the right part of the course.

Everything runs locally. Whisper handles speech-to-text, and [Ollama](https://ollama.com) serves the embedding model and the LLM. No API keys are needed.

## How it works

```
 videos ──ffmpeg──▶ audio ──Whisper──▶ timestamped transcript chunks
                                              │
                                     bge-m3 embeddings
                                              ▼
 question ──embed──▶ cosine similarity ──▶ top-k chunks ──▶ prompt ──▶ Llama 3.2 ──▶ answer
```

1. **Extract**: `ffmpeg` pulls the audio track out of every video.
2. **Transcribe**: Whisper (`large-v2`) transcribes the audio and translates it to English, keeping start and end times for each segment. Translating means lectures in Hindi or other languages can still be searched in English.
3. **Index**: each chunk is embedded with `bge-m3` and saved, with its metadata, to a pandas/joblib index.
4. **Ask**: the question is embedded, the most similar chunks are found by cosine similarity, and they are passed to the LLM with a prompt that asks for video numbers and `mm:ss` timestamps.

## Project structure

```
├── main.py               # CLI: extract | transcribe | index | ask
├── rag/
│   ├── config.py         # paths, models, settings (env-overridable)
│   ├── llm.py            # Ollama client (embeddings + generation)
│   ├── extract_audio.py  # step 1: video -> mp3
│   ├── transcribe.py     # step 2: mp3 -> timestamped JSON
│   ├── build_index.py    # step 3: JSON -> embedding index
│   └── ask.py            # step 4: retrieval + answer generation
├── data/transcripts/     # sample transcripts (18 web-dev lectures)
├── examples/             # sample prompt and model response
└── tests/
```

## Setup

**Requirements:** Python 3.10+, [ffmpeg](https://ffmpeg.org) (only for step 1), and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
```

```bash
ollama pull bge-m3
```

```bash
ollama pull llama3.2
```

## Usage

The repo already includes transcripts for 18 lectures, so you can try it straight away:

```bash
python main.py index
```

```bash
python main.py ask "Where is the CSS box model explained?"
```

Run `python main.py ask` with no question to start an interactive session, or add `-v` to see which chunks were retrieved.

### Using your own course

1. Put your videos in `data/videos/`.
2. Run the full pipeline:

```bash
python main.py extract
```

```bash
python main.py transcribe
```

```bash
python main.py index
```

3. Set `RAG_COURSE_NAME` and start asking questions.

## Configuration

All settings live in `rag/config.py` and can be overridden with environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `RAG_EMBED_MODEL` | `bge-m3` | Embedding model |
| `RAG_LLM_MODEL` | `llama3.2` | Answering model |
| `RAG_WHISPER_MODEL` | `large-v2` | Whisper model size |
| `RAG_SOURCE_LANGUAGE` | `hi` | Spoken language of the lectures |
| `RAG_COURSE_NAME` | `Web Development` | Course name used in the prompt |
| `RAG_TOP_K` | `5` | Number of chunks retrieved per question |

## Example

> **Q:** where is html concluded in this course
>
> **A:** HTML wraps up in **Video 13, "Entities, Code tag and more on HTML"**. At 00:55 the instructor says this is the last HTML video, and at 08:40 HTML is officially concluded. **Video 14, "Introduction to CSS"**, opens by confirming that HTML is finished…

See `examples/` for the full prompt and the raw model response.

## Tests

```bash
pip install pytest
```

```bash
python -m pytest
```

## Tech stack

Python · OpenAI Whisper · Ollama (bge-m3, Llama 3.2) · pandas · scikit-learn · ffmpeg

## Acknowledgements

The sample transcripts come from the first 18 lectures of CodeWithHarry's *Sigma Web Development* course on YouTube. They are included only as demo data.
