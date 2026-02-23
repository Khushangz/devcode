"""
DevCode — qdrant_store.py

One job: store chunk vectors in Qdrant and search them.

Collection naming: each repo gets its own collection
  "expressjs__express" → vectors for expressjs/express
  "pallets__flask"     → vectors for pallets/flask
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from backend.chunker.tree_sitter_parser import Chunk

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
# Changed from 768/1024: OpenAI text-embedding-3-small produces 1536-dim vectors
VECTOR_DIM = 1536

client = QdrantClient(url=QDRANT_URL)


def repo_to_collection(repo: str) -> str:
    """
    Convert repo name to valid Qdrant collection name.
    "expressjs/express" → "expressjs__express"
    """
    return repo.replace("/", "__").replace("-", "_")


def create_collection(repo: str, force: bool = False):
    """
    Create a Qdrant collection for a repo if it doesn't exist.
    Each collection stores vectors of dimension 1536 (OpenAI text-embedding-3-small) using cosine similarity.
    """
    collection_name = repo_to_collection(repo)

    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        if force:
            client.delete_collection(collection_name)
            print(f"  Deleted existing collection '{collection_name}' and creating a new one")
        else:
            print(f"  Collection '{collection_name}' already exists, skipping. Use force=True to delete and create a new one.")
            return False

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=VECTOR_DIM,
            distance=Distance.COSINE,  # cosine similarity for semantic search
        ),
    )
    print(f"  Created collection '{collection_name}'")


def store_chunks(repo: str, chunk_vector_pairs: list[tuple[Chunk, list[float]]]):
    """
    Store a list of (chunk, vector) pairs in Qdrant.

    Each point in Qdrant has:
      - id: integer index
      - vector: 1536-dim float list (OpenAI text-embedding-3-small)
      - payload: all chunk metadata (file, name, type, content, etc.)
    """
    collection_name = repo_to_collection(repo)

    points = []
    for i, (chunk, vector) in enumerate(chunk_vector_pairs):
        points.append(PointStruct(
            id=i,
            vector=vector,
            payload={
                "file_path": chunk.file_path,
                "name": chunk.name,
                "type": chunk.type,
                "content": chunk.content,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "language": chunk.language,
                "calls": chunk.calls,
                "complexity": chunk.complexity,
                "parent_class": chunk.parent_class,
            }
        ))

    # Upload in batches of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)
        print(f"  Stored {min(i + batch_size, len(points))}/{len(points)} chunks...")

    print(f"  Done. {len(points)} chunks stored in '{collection_name}'")


def search(repo: str, query_vector: list[float], top_k: int = 5) -> list[dict]:
    """
    Search for chunks similar to the query vector.
    Returns top_k most similar chunks with their metadata.
    """
    collection_name = repo_to_collection(repo)

    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
    ).points

    return [
        {
            "score": round(hit.score, 4),
            **hit.payload,
        }
        for hit in results
    ]

# ─────────────────────────────────────────
# TEST
# python backend/storage/qdrant_store.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    from backend.chunker.tree_sitter_parser import parse_python_file
    # Switched from qwen_embedder to OpenAI embedder (embedder.py)
    from backend.embeddings.embedder import embed_chunks, embed_text

    repo = "monai/networks"
    test_file = "sample_repo/monai/networks/nets/unet.py"

    print("=== Step 1: Parse ===")
    content = open(test_file).read()
    chunks = parse_python_file(test_file, content)
    print(f"  Parsed {len(chunks)} chunks")

    print("\n=== Step 2: Embed ===")
    pairs = embed_chunks(chunks)
    print(f"  Embedded {len(pairs)} chunks")

    print("\n=== Step 3: Store in Qdrant ===")
    create_collection(repo)
    store_chunks(repo, pairs)

    print("\n=== Step 4: Search ===")
    query = "3D convolution downsampling layer"
    query_vector = embed_text(query)
    results = search(repo, query_vector, top_k=3)

    print(f"\nQuery: '{query}'")
    print(f"Top {len(results)} results:\n")
    for r in results:
        print(f"  score={r['score']} | {r['type']:8} | {r['name']} ({r['file_path']}:{r['start_line']})")