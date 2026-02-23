"""
DevCode — semantic_agent.py

One job: take a natural language query, return matching chunks.

Query: "find JWT authentication functions"
  → embed query → search Qdrant → return top results
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

# Switched from qwen_embedder to OpenAI embedder (embedder.py)
from backend.embeddings.embedder import embed_text
from backend.storage.qdrant_store import search


def semantic_search(repo: str, query: str, top_k: int = 5) -> list[dict]:
    """
    Search a repo for chunks semantically similar to the query.

    Args:
        repo:   repo name e.g. "monai/networks"
        query:  natural language query
        top_k:  number of results to return

    Returns:
        list of dicts with score + chunk metadata
    """
    query_vector = embed_text(query)
    results = search(repo, query_vector, top_k=top_k)
    return results


def format_results(results: list[dict]) -> str:
    """Pretty print results for terminal output."""
    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i}. [{r['score']}] {r['type']} `{r['name']}` "
            f"in {r['file_path']}:{r['start_line']}"
        )
        if r.get("parent_class"):
            lines[-1] += f"  (class: {r['parent_class']})"
        # Show first 3 lines of the function
        preview = "\n".join(r["content"].split("\n")[:3])
        lines.append(f"   {preview}\n")

    return "\n".join(lines)


# ─────────────────────────────────────────
# TEST
# python backend/agents/semantic_agent.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    repo = "monai/networks"

    queries = [
        "3D convolution downsampling",
        "skip connection between encoder and decoder",
        "residual unit with normalization",
        "forward pass inference",
    ]

    for query in queries:
        print(f"Query: '{query}'")
        results = semantic_search(repo, query, top_k=3)
        print(format_results(results))
        print("─" * 60)