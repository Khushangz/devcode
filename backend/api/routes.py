"""
DevCode — routes.py

Two endpoints:
  POST /index   → index a repo
  POST /search  → search a repo
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.indexer.pipeline import index_repo
from backend.agents.semantic_agent import semantic_search
from backend.agents.explainer_agent import explain_results
from backend.storage.postgres_store import init_db, is_indexed, get_repo_info

app = FastAPI(title="DevCode API", version="0.1.0")


from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────

class IndexRequest(BaseModel):
    repo: str        # "monai/networks"
    repo_path: str   # "sample_repo/monai/networks"
    force: bool = False


class SearchRequest(BaseModel):
    repo: str        # "monai/networks"
    query: str       # "3D convolution downsampling"
    top_k: int = 5
    explain: bool = False  # set True to add Mistral explanations (slower)


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.on_event("startup")
async def startup():
    init_db()


@app.get("/")
def root():
    return {"status": "ok", "service": "DevCode API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index")
def index(req: IndexRequest):
    """Index a repo: parse → embed → store in Qdrant + Postgres."""
    if not req.force and is_indexed(req.repo):
        info = get_repo_info(req.repo)
        return {
            "status": "already_indexed",
            "repo": req.repo,
            "chunk_count": info["chunk_count"],
            "file_count": info["file_count"],
        }

    try:
        index_repo(req.repo, req.repo_path, force=req.force)
        info = get_repo_info(req.repo)
        return {
            "status": "indexed",
            "repo": req.repo,
            "chunk_count": info["chunk_count"],
            "file_count": info["file_count"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
def search(req: SearchRequest):
    """Search a repo for chunks matching a query."""
    if not is_indexed(req.repo):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{req.repo}' not indexed. Call /index first."
        )

    try:
        results = semantic_search(req.repo, req.query, top_k=req.top_k)

        if req.explain:
            results = explain_results(results)

        return {
            "repo": req.repo,
            "query": req.query,
            "count": len(results),
            "results": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────
# RUN
# python backend/api/routes.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api.routes:app", host="0.0.0.0", port=8000, reload=True)