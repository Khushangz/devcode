"""
DevCode — pipeline.py

One job: index a repo end to end.

  index_repo("monai/networks", "sample_repo/monai/networks")
    → parse all .py files
    → embed all chunks
    → store vectors in Qdrant
    → record metadata in Postgres
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import os
from pathlib import Path

from backend.chunker.tree_sitter_parser import parse_python_file, Chunk
# Switched from qwen_embedder to OpenAI embedder (embedder.py)
from backend.embeddings.embedder import embed_chunks
from backend.storage.qdrant_store import create_collection, store_chunks
from backend.storage.postgres_store import init_db, upsert_repo, is_indexed


SUPPORTED_EXTENSIONS = {".py"}  # expand later for JS, TS, Go etc.


def get_python_files(repo_path: str) -> list[str]:
    """Walk a directory and return all .py file paths."""
    files = []
    for root, dirs, filenames in os.walk(repo_path):
        # Skip junk directories
        dirs[:] = [d for d in dirs if d not in {
            "__pycache__", ".git", "node_modules", ".venv", "venv", "dist", "build"
        }]
        for f in filenames:
            if f.endswith(".py"):
                files.append(os.path.join(root, f))
    return files


def index_repo(repo: str, repo_path: str, force: bool = False):
    """
    Index a repo: parse → embed → store.

    Args:
        repo:      logical name e.g. "monai/networks"
        repo_path: local path e.g. "sample_repo/monai/networks"
        force:     re-index even if already indexed
    """
    # Check if already indexed
    if not force and is_indexed(repo):
        print(f"'{repo}' already indexed. Use force=True to re-index.")
        return

    print(f"\n=== Indexing '{repo}' ===")
    print(f"Path: {repo_path}\n")

    # Step 1: Find all files
    files = get_python_files(repo_path)
    print(f"Step 1: Found {len(files)} Python files")

    # Step 2: Parse all files into chunks
    all_chunks: list[Chunk] = []
    for path in files:
        try:
            content = open(path, encoding="utf-8", errors="ignore").read()
            chunks = parse_python_file(path, content)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"  Warning: failed to parse {path}: {e}")

    print(f"Step 2: Parsed {len(all_chunks)} chunks from {len(files)} files")

    if not all_chunks:
        print("No chunks found. Exiting.")
        return

    # Step 3: Embed all chunks
    print(f"Step 3: Embedding {len(all_chunks)} chunks (this may take a minute)...")
    pairs = embed_chunks(all_chunks)
    print(f"  Done embedding.")

    # Step 4: Store in Qdrant
    print(f"Step 4: Storing in Qdrant...")
    create_collection(repo = repo, force = force)
    store_chunks(repo, pairs)

    # Step 5: Record in Postgres
    print(f"Step 5: Recording in Postgres...")
    upsert_repo(repo, chunk_count=len(all_chunks), file_count=len(files))

    print(f"\n✓ Indexing complete.")
    print(f"  Repo:   {repo}")
    print(f"  Files:  {len(files)}")
    print(f"  Chunks: {len(all_chunks)}")


# ─────────────────────────────────────────
# TEST
# python backend/indexer/pipeline.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    init_db()

    index_repo(
        repo="monai/generative",
        repo_path="sample_repo/GenerativeModels-main",
        force=True  # re-index even if exists
    )