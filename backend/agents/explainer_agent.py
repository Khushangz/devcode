"""
DevCode — explainer_agent.py

One job: take a chunk, return a plain English explanation.

Uses Mistral via Ollama (local, free, no API key needed).
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import httpx
import os

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EXPLAIN_MODEL = os.getenv("EXPLAIN_MODEL", "mistral")


def explain_chunk(chunk: dict) -> str:
    """
    Generate a 2-3 sentence explanation of a chunk.

    Args:
        chunk: dict with keys: name, type, content, file_path, calls

    Returns:
        plain English explanation string
    """
    prompt = f"""You are a code explainer. Given this Python {chunk['type']} from a medical AI codebase, write 2-3 sentences explaining:
1. What it does
2. When you would use it

Be concise and technical. No fluff.

Code:
{chunk['content'][:800]}

Explanation:"""

    response = httpx.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": EXPLAIN_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=60.0
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def explain_results(results: list[dict]) -> list[dict]:
    """
    Add explanation to each search result.
    Returns results with an 'explanation' field added.
    """
    explained = []
    for i, result in enumerate(results):
        print(f"  Explaining {i + 1}/{len(results)}: {result['name']}...")
        explanation = explain_chunk(result)
        explained.append({**result, "explanation": explanation})
    return explained


# ─────────────────────────────────────────
# TEST
# python backend/agents/explainer_agent.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    from backend.agents.semantic_agent import semantic_search

    repo = "monai/networks"
    query = "3D convolution downsampling"

    print(f"Query: '{query}'\n")
    results = semantic_search(repo, query, top_k=2)
    explained = explain_results(results)

    for r in explained:
        print(f"{'─' * 60}")
        print(f"[{r['score']}] {r['type']} `{r['name']}` — {r['file_path']}:{r['start_line']}")
        print(f"\nExplanation:\n{r['explanation']}\n")