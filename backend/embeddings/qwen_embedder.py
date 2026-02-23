"""
DevCode — qwen_embedder.py

One job: take a chunk's content, return a vector.
Uses nomic-embed-text via Ollama (free, local, no API key needed).

Swap to Qwen or OpenAI later by changing EMBEDDING_MODEL in .env
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
print(sys.path)
import os
import httpx
from dotenv import load_dotenv
from backend.chunker.tree_sitter_parser import Chunk


load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")


def embed_text(text: str) -> list[float]:
    """
    Convert text to a vector using Ollama.
    Returns a list of floats (768 dims for nomic-embed-text).
    """
    response = httpx.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": text},
        timeout=30.0
    )
    response.raise_for_status()
    return response.json()["embedding"]


def embed_chunk(chunk: Chunk) -> list[float]:
    """
    Embed a chunk. We embed name + content together
    so the vector captures both what it's called and what it does.

    "forward def forward(self, x): return self.model(x)"
    is better than just the code alone.
    """
    text = f"{chunk.name}\n{chunk.content}"
    return embed_text(text)


def embed_chunks(chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
    """
    Embed a list of chunks. Returns (chunk, vector) pairs.
    Shows progress as it goes.
    """
    results = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        vector = embed_chunk(chunk)
        results.append((chunk, vector))

        if (i + 1) % 10 == 0:
            print(f"  Embedded {i + 1}/{total} chunks...")

    return results


# ─────────────────────────────────────────
# TEST
# python backend/embeddings/qwen_embedder.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    from backend.chunker.tree_sitter_parser import parse_python_file

    # Parse one file
    test_file = "/Users/khushangzaveri/Desktop/devagent/devcode/sample_repo/generative_models/tests/test_diffusion_inferer.py"
    content = open(test_file).read()
    chunks = parse_python_file(test_file, content)

    print(f"Embedding {len(chunks)} chunks from {test_file}")
    print(f"Model: {EMBEDDING_MODEL}\n")

    # Embed just the first 3 to test
    for chunk in chunks:
        vector = embed_chunk(chunk)
        print(f"  {chunk.name:30} → vector dim: {len(vector)}, first 3 values: {vector[:3]}")

    print("\nEmbedder working correctly.")