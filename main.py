"""Command-line entry point.

    python main.py extract      # videos  -> mp3
    python main.py transcribe   # mp3     -> timestamped JSON transcripts
    python main.py index        # JSON    -> embedding index
    python main.py ask "..."    # question -> answer with video + timestamp
"""

import argparse

from rag import config
from rag.llm import OllamaError


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG teaching assistant for video courses")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("extract", help="extract audio from videos in data/videos")
    sub.add_parser("transcribe", help="transcribe audio with Whisper into data/transcripts")
    sub.add_parser("index", help="embed transcripts and build the vector index")

    ask = sub.add_parser("ask", help="ask a question (interactive if no question is given)")
    ask.add_argument("question", nargs="?", help="question to ask")
    ask.add_argument("-k", "--top-k", type=int, default=config.TOP_K, help="chunks to retrieve")
    ask.add_argument("-v", "--verbose", action="store_true", help="show retrieved chunks")

    args = parser.parse_args()

    if args.command == "extract":
        from rag import extract_audio
        extract_audio.run()
    elif args.command == "transcribe":
        from rag import transcribe
        transcribe.run()
    elif args.command == "index":
        from rag import build_index
        build_index.run()
    elif args.command == "ask":
        from rag import ask as ask_mod
        ask_mod.run(args.question, args.top_k, args.verbose)


if __name__ == "__main__":
    try:
        main()
    except OllamaError as exc:
        raise SystemExit(f"Error: {exc}")
