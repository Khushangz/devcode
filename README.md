# DevCode

**Semantic code search for any GitHub repository.**

Ask what you need to build — DevCode finds the exact functions, classes, and methods that match your intent. No setup, no keyword matching, no local cloning required.

---

## The Problem

You're building rate limiting for your API. You find a GitHub repo that probably has what you need. Now what?

- `Ctrl+F` for "rate" — 847 matches across 200 files
- GitHub search returns filenames, not function-level results
- Clone the repo, set up the environment, navigate the codebase

**DevCode skips all of that.** Paste the repo URL, describe what you need, get the exact functions — with explanations.

---

## Demo

```
Query: "3D convolution downsampling layer"

[68%] class DiffusionUnetDownsample — diffusion_model_unet.py:272
      Downsampling layer using Convolution or average pooling.
      Supports 1D, 2D, 3D spatial dimensions.

[69%] class AEKLDownsample — autoencoderkl.py:45
      Convolution-based downsampling with asymmetric padding.
      Stride-2 convolution for spatial resolution reduction.

[67%] method _get_down_layer [UNet] — unet.py:198
      Constructs the downsampling path of the UNet encoder.
      Uses ResidualUnit with configurable strides.
```

---

## Architecture

```
GitHub URL
    ↓
repo_fetcher.py        — fetch file tree via GitHub API (one call, no cloning)
    ↓
tree_sitter_parser.py  — extract functions, classes, methods via AST
    ↓
embedder.py            — embed chunks via OpenAI text-embedding-3-small (batch)
    ↓
qdrant_store.py        — store 1536-dim vectors in Qdrant
postgres_store.py      — store repo metadata in PostgreSQL
    ↓
semantic_agent.py      — cosine similarity search on query embedding
explainer_agent.py     — plain English explanation via Mistral (local, Ollama)
    ↓
FastAPI routes         — REST API consumed by Next.js frontend
```

### Multi-Agent Design (LangGraph)

```
User Query → Intent Classifier
               ├── semantic_search   "find JWT auth functions"
               ├── task_based        "I need to build rate limiting"
               └── pattern_based     "find all error handling patterns"
                          ↓
                    Explainer Agent
                          ↓
                    Ranked Results
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| AST Parsing | Tree-sitter 0.23 |
| Embeddings | OpenAI text-embedding-3-small (batch); optional local: qwen_embedder + Ollama |
| Vector DB | Qdrant (Docker) |
| Relational DB | PostgreSQL |
| Agent Orchestration | LangGraph |
| LLM (explanations) | Mistral via Ollama (local) |
| API | FastAPI + uvicorn |
| Frontend | Next.js 15 + TypeScript + Tailwind |

**Default:** OpenAI embeddings (requires `OPENAI_API_KEY`). For fully local embeddings, use `qwen_embedder.py` with Ollama (see .env).

---

## Quickstart

### Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- PostgreSQL
- [Ollama](https://ollama.ai)

### Setup

```bash
# Clone
git clone https://github.com/Khushangz/devcode.git
cd devcode

# Python environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Pull LLM for explanations (optional; for local embedder use qwen_embedder + ollama pull nomic-embed-text)
ollama pull mistral

# Start Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

# Start PostgreSQL and create database
createdb devcode
```

### Configure

```bash
cp .env.example .env
# Edit .env with your settings
```

```env
OPENAI_API_KEY=your_openai_key_here   # required for embedder.py (text-embedding-3-small)
EMBEDDING_MODEL=text-embedding-3-small
OLLAMA_BASE_URL=http://localhost:11434
EXPLAIN_MODEL=mistral
DATABASE_URL=postgresql://your_username@localhost:5432/devcode
QDRANT_URL=http://localhost:6333
GITHUB_TOKEN=your_token_here  # optional, increases rate limit to 5000/hr
```

### Index a repo

```bash
# Download a repo
curl -L https://github.com/Project-MONAI/GenerativeModels/archive/refs/heads/main.zip -o repo.zip
unzip repo.zip -d sample_repo && rm repo.zip

# Index it
python -c "
from backend.storage.postgres_store import init_db
from backend.indexer.pipeline import index_repo
init_db()
index_repo('monai/generative', 'sample_repo/GenerativeModels-main')
"
```

### Start the API

```bash
python backend/api/routes.py
# API running at http://localhost:8000
```

### Start the frontend

```bash
cd devcode-ui
npm install
npm run dev
# UI running at http://localhost:3000
```

---

## API

### `POST /index`
Index a repository.
```json
{
  "repo": "monai/generative",
  "repo_path": "sample_repo/GenerativeModels-main",
  "force": false
}
```

### `POST /search`
Search for functions matching a query.
```json
{
  "repo": "monai/generative",
  "query": "DDIM inversion reversed step",
  "top_k": 5,
  "explain": false
}
```

Response:
```json
{
  "repo": "monai/generative",
  "query": "DDIM inversion reversed step",
  "count": 5,
  "results": [
    {
      "score": 0.71,
      "name": "reversed_step",
      "type": "method",
      "file_path": "generative/networks/schedulers/ddim.py",
      "start_line": 234,
      "content": "def reversed_step(self, ..."
    }
  ]
}
```

---

## Roadmap

- [ ] Intent classifier — route semantic vs task vs pattern queries
- [ ] JavaScript / TypeScript support (Tree-sitter grammars ready)
- [ ] GitHub URL input — index any public repo directly from UI
- [ ] Explainer toggle — on-demand Mistral explanations per result
- [ ] Multi-repo search — search across indexed repos simultaneously
- [ ] Call graph visualization — see how functions connect

---

## Why Not Just Use Copilot / Cursor?

Those tools help you write code in your local environment. DevCode answers a different question: **"does this repo have what I need, before I set it up?"**

| | Copilot / Cursor | DevCode |
|--|--|--|
| Works on any public repo by URL | ✗ | ✓ |
| No local setup required | ✗ | ✓ |
| Intent-based function search | ✗ | ✓ |
| Runs fully local (no data leaves machine) | ✗ | ✓ |
| Complements your existing editor | — | ✓ |

---

## Project Context

Built as a portfolio project while completing an MS in Data Science at Johns Hopkins University (May 2026). The same RAG + multi-agent architecture underlying DevCode was applied to medical imaging search systems at St. Jude Children's Research Hospital.

---

## License

MIT
