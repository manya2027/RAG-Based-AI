"""Step 4: answer a question by retrieving the most relevant lecture moments
and asking the LLM to point the student to the right video and timestamp."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from . import config, llm

PROMPT_TEMPLATE = """You are a teaching assistant for the "{course}" video course.
Below are transcript chunks retrieved from the course videos. Each has the video title,
video number, start and end time in seconds, and the text spoken at that moment:

{context}
---------------------------------
Student question: "{question}"

Answer naturally (do not mention the raw format above). Explain which video(s) cover this,
at which timestamps (convert seconds to mm:ss), and how much is covered there, then guide
the student to watch that part. If the question is unrelated to the course, politely say
you can only help with questions about this course."""


def load_index(index_path: Path = config.INDEX_PATH) -> pd.DataFrame:
    if not index_path.exists():
        raise SystemExit(f"No index at {index_path}. Run the `index` step first.")
    return joblib.load(index_path)


def retrieve(df: pd.DataFrame, question: str, top_k: int = config.TOP_K) -> pd.DataFrame:
    query_vec = llm.embed([question])[0]
    scores = cosine_similarity(np.vstack(df["embedding"].to_numpy()), [query_vec]).ravel()
    best = scores.argsort()[::-1][:top_k]
    return df.iloc[best].assign(score=scores[best])


def build_prompt(question: str, hits: pd.DataFrame, course: str = config.COURSE_NAME) -> str:
    context = hits[["title", "number", "start", "end", "text"]].to_json(orient="records")
    return PROMPT_TEMPLATE.format(course=course, context=context, question=question)


def answer(question: str, df: pd.DataFrame, top_k: int = config.TOP_K, verbose: bool = False) -> str:
    hits = retrieve(df, question, top_k)
    if verbose:
        for _, h in hits.iterrows():
            print(f"  [{h.score:.3f}] #{h.number} {h.title} @ {h.start:.0f}s: {h.text.strip()}")
    return llm.generate(build_prompt(question, hits))


def run(question: str | None = None, top_k: int = config.TOP_K, verbose: bool = False) -> None:
    df = load_index()
    if question:
        print(answer(question, df, top_k, verbose))
        return

    print(f"Ask anything about the {config.COURSE_NAME} course (empty line or Ctrl+C to quit).")
    try:
        while q := input("\n> ").strip():
            print("\n" + answer(q, df, top_k, verbose))
    except (KeyboardInterrupt, EOFError):
        print()
