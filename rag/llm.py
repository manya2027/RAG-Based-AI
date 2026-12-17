"""Thin client for the local Ollama server (embeddings + text generation)."""

import requests

from . import config


class OllamaError(RuntimeError):
    pass


def _post(endpoint: str, payload: dict, timeout: int = 300) -> dict:
    url = f"{config.OLLAMA_URL}/api/{endpoint}"
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
    except requests.ConnectionError as exc:
        raise OllamaError(
            f"Could not reach Ollama at {config.OLLAMA_URL}. Is `ollama serve` running?"
        ) from exc
    except requests.HTTPError as exc:
        raise OllamaError(f"Ollama returned an error: {r.text}") from exc
    return r.json()


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Return one embedding vector per input text."""
    return _post("embed", {"model": model or config.EMBED_MODEL, "input": texts})["embeddings"]


def generate(prompt: str, model: str | None = None) -> str:
    """Run a single, non-streaming completion and return the text."""
    data = _post("generate", {"model": model or config.LLM_MODEL, "prompt": prompt, "stream": False})
    return data["response"]
