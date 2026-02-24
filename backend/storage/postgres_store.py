"""
DevCode — postgres_store.py

One job: track which repos have been indexed and when.

Why Postgres alongside Qdrant?
  Qdrant stores vectors — fast for similarity search
  Postgres stores metadata — fast for structured queries like:
    "has this repo been indexed?"
    "when was it last updated?"
    "how many chunks does it have?"
"""

import sys
from pathlib import Path

# Project root (devcode/) so "from backend.xxx" works from any clone path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import os
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://khushangzaveri@localhost:5432/devcode"
)


def get_connection():
    return psycopg2.connect(DB_URL)


def init_db():
    """
    Create tables if they don't exist.
    Run once on startup.
    """
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS repos (
            id          SERIAL PRIMARY KEY,
            repo        VARCHAR(255) UNIQUE NOT NULL,
            owner       VARCHAR(255),
            name        VARCHAR(255),
            stars       INTEGER DEFAULT 0,
            language    VARCHAR(50),
            file_count  INTEGER DEFAULT 0,
            chunk_count INTEGER DEFAULT 0,
            indexed_at  TIMESTAMP DEFAULT NOW(),
            updated_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS indexed_files (
            id         SERIAL PRIMARY KEY,
            repo       VARCHAR(255) NOT NULL,
            file_path  VARCHAR(500) NOT NULL,
            language   VARCHAR(50),
            chunk_count INTEGER DEFAULT 0,
            indexed_at  TIMESTAMP DEFAULT NOW(),
            UNIQUE(repo, file_path)
        );
    """)

    conn.commit()
    cur.close()
    conn.close()
    print("  Database tables ready.")


def upsert_repo(repo: str, chunk_count: int, file_count: int, language: str = "python"):
    """
    Insert or update a repo record.
    Called after indexing completes.
    """
    conn = get_connection()
    cur = conn.cursor()

    parts = repo.split("/")
    owner = parts[0] if len(parts) == 2 else "unknown"
    name = parts[1] if len(parts) == 2 else repo

    cur.execute("""
        INSERT INTO repos (repo, owner, name, language, file_count, chunk_count, indexed_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
        ON CONFLICT (repo) DO UPDATE SET
            chunk_count = EXCLUDED.chunk_count,
            file_count  = EXCLUDED.file_count,
            updated_at  = NOW();
    """, (repo, owner, name, language, file_count, chunk_count))

    conn.commit()
    cur.close()
    conn.close()


def is_indexed(repo: str) -> bool:
    """Check if a repo has already been indexed."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT id FROM repos WHERE repo = %s", (repo,))
    result = cur.fetchone()

    cur.close()
    conn.close()
    return result is not None


def get_repo_info(repo: str) -> dict | None:
    """Get metadata for an indexed repo."""
    conn = get_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    cur.execute("SELECT * FROM repos WHERE repo = %s", (repo,))
    result = cur.fetchone()

    cur.close()
    conn.close()
    return dict(result) if result else None


# ─────────────────────────────────────────
# TEST
# python backend/storage/postgres_store.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("=== Testing Postgres Store ===\n")

    try:
        print("Step 1: Init DB")
        init_db()

        print("\nStep 2: Insert repo")
        upsert_repo("monai/networks", chunk_count=1158, file_count=107)
        print("  Inserted monai/networks")

        print("\nStep 3: Check if indexed")
        print(f"  monai/networks indexed: {is_indexed('monai/networks')}")
        print(f"  pallets/flask indexed:  {is_indexed('pallets/flask')}")

        print("\nStep 4: Get repo info")
        info = get_repo_info("monai/networks")
        print(f"  {info}")

        print("\nPostgres store working correctly.")

    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure PostgreSQL is running:")
        print("  brew install postgresql")
        print("  brew services start postgresql")
        print("  createdb devcode")