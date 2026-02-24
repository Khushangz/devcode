"""
DevCode — embedder.py

One job: take text or chunk content, return a vector.
Uses OpenAI text-embedding-3-small (1536 dims). Supports batch embedding.

For local runs without API key, use qwen_embedder.py (Ollama) instead.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

from backend.chunker.tree_sitter_parser import Chunk

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Batch size for embed_chunks (OpenAI allows many inputs per request)
BATCH_SIZE = 100

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. Set it in .env to use the OpenAI embedder, "
            "or use qwen_embedder.py for local Ollama embeddings."
        )
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def embed_text(text: str) -> list[float]:
    """
    Convert text to a vector using OpenAI text-embedding-3-small.
    Returns a list of floats (1536 dims).
    """
    client = _get_client()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
    return resp.data[0].embedding


def _chunk_to_text(chunk: Chunk) -> str:
    """Same as qwen_embedder: name + content so the vector captures both."""
    return f"{chunk.name}\n{chunk.content}"


def embed_chunk(chunk: Chunk) -> list[float]:
    """
    Embed a chunk. We embed name + content together
    so the vector captures both what it's called and what it does.
    """
    return embed_text(_chunk_to_text(chunk))


def embed_chunks(chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
    """
    Embed a list of chunks in batches. Returns (chunk, vector) pairs.
    Sends up to BATCH_SIZE texts per API call.
    """
    if not chunks:
        return []

    results: list[tuple[Chunk, list[float]]] = []
    total = len(chunks)

    for start in range(0, total, BATCH_SIZE):
        batch_chunks = chunks[start : start + BATCH_SIZE]
        texts = [_chunk_to_text(c) for c in batch_chunks]
        client = _get_client()
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        # Responses are in same order as input
        for chunk, data in zip(batch_chunks, resp.data):
            results.append((chunk, data.embedding))
        print(f"  Embedded {min(start + BATCH_SIZE, total)}/{total} chunks...")

    return results


# ─────────────────────────────────────────
# TEST
# python backend/embeddings/embedder.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    from pathlib import Path
    from backend.chunker.tree_sitter_parser import parse_python_file

    # Use a sample file if it exists, else current file
    sample = Path(__file__).resolve().parent.parent.parent / "sample_repo"
    py_files = list(sample.rglob("*.py")) if sample.exists() else []
    test_file = py_files[0] if py_files else Path(__file__)
    content = test_file.read_text(encoding="utf-8", errors="ignore")
    chunks = parse_python_file(str(test_file), content)

    print(f"Embedding {len(chunks)} chunks from {test_file}")
    print(f"Model: {EMBEDDING_MODEL}\n")

    if chunks:
        v = embed_chunk(chunks[0])
        print(f"  Single chunk vector dim: {len(v)}, first 3 values: {v[:3]}")
        pairs = embed_chunks(chunks[:5])
        print(f"  Batch of {len(pairs)} chunks: dims = {[len(vec) for _, vec in pairs]}")

    print("\nEmbedder working correctly.")
