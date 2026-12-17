import numpy as np
import pandas as pd

from rag import ask, llm
from rag.extract_audio import parse_video_name


def test_parse_youtube_style_name():
    assert parse_video_name("Your First HTML Website ｜ Web Course #2 [abc123]", 9) == (
        "2",
        "Your First HTML Website",
    )


def test_parse_numbered_name_and_fallback():
    assert parse_video_name("03 - Basic Structure", 1) == ("03", "Basic Structure")
    assert parse_video_name("Intro to CSS", 7) == ("7", "Intro to CSS")


def test_retrieve_returns_most_similar(monkeypatch):
    df = pd.DataFrame(
        {
            "title": ["A", "B", "C"],
            "number": ["1", "2", "3"],
            "start": [0.0, 1.0, 2.0],
            "end": [1.0, 2.0, 3.0],
            "text": ["x", "y", "z"],
            "embedding": [[1, 0], [0, 1], [0.7, 0.7]],
        }
    )
    monkeypatch.setattr(llm, "embed", lambda texts: [np.array([0.0, 1.0])])
    hits = ask.retrieve(df, "q", top_k=2)
    assert list(hits["title"]) == ["B", "C"]

    prompt = ask.build_prompt("where is B?", hits, course="Demo")
    assert '"Demo"' in prompt and "where is B?" in prompt
