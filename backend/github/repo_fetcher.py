"""
DevCode — repo_fetcher.py

Responsibility: Given a GitHub URL, fetch all code files.
That's it. One job. Does not parse, does not embed, does not store.
Just fetches raw file contents and hands them off.

Why GitHub API instead of git clone?
  - Cloning requires disk space and git installed
  - API gives us exactly what we need: file tree + contents
  - API is faster for selective fetching (we skip non-code files)
  - No cleanup needed after fetching
  - Works in serverless environments

Rate limits to know:
  - Unauthenticated: 60 requests/hour (useless)
  - Authenticated (token): 5000 requests/hour (fine for dev)
  - GitHub App: 15000 requests/hour (production)
"""

import os
import re
import base64
import asyncio
import logging
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from github import Github, GithubException
from github.Repository import Repository

load_dotenv()
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────

@dataclass
class FetchedFile:
    """
    One code file fetched from GitHub.
    This is what repo_fetcher hands to the chunker.
    """
    path: str           # "src/middleware/auth.js"
    content: str        # raw file content as string
    language: str       # "javascript", "python", "typescript" etc
    size: int           # bytes — we skip files over size limit
    sha: str            # git blob SHA — used for incremental reindex


@dataclass
class RepoMetadata:
    """
    Basic info about the repo itself.
    Stored in PostgreSQL so we don't re-fetch unnecessarily.
    """
    owner: str          # "expressjs"
    name: str           # "express"
    full_name: str      # "expressjs/express"
    default_branch: str # "master" or "main"
    description: str
    stars: int
    language: str       # primary language
    file_count: int     # how many code files we found
    is_private: bool    # should always be False for public repos


@dataclass
class FetchResult:
    """
    Everything repo_fetcher returns.
    Pipeline receives this and starts chunking.
    """
    metadata: RepoMetadata
    files: list[FetchedFile]
    skipped_files: int  # files we skipped (too large, binary, etc)
    errors: list[str]   # any files that failed to fetch


# ─────────────────────────────────────────
# LANGUAGE DETECTION
# Maps file extensions → language names
# Tree-sitter needs the language name to pick the right parser
# ─────────────────────────────────────────

EXTENSION_TO_LANGUAGE = {
    # JavaScript / TypeScript
    ".js":   "javascript",
    ".jsx":  "javascript",
    ".ts":   "typescript",
    ".tsx":  "typescript",
    ".mjs":  "javascript",
    ".cjs":  "javascript",

    # Python
    ".py":   "python",

    # Go
    ".go":   "go",

    # Rust
    ".rs":   "rust",

    # Java
    ".java": "java",

    # C / C++
    ".c":    "c",
    ".cpp":  "cpp",
    ".cc":   "cpp",
    ".h":    "c",
    ".hpp":  "cpp",

    # Ruby
    ".rb":   "ruby",

    # PHP
    ".php":  "php",

    # Swift
    ".swift": "swift",

    # Kotlin
    ".kt":   "kotlin",

    # C#
    ".cs":   "csharp",
}

# Files we skip entirely — not code, not useful for function search
SKIP_EXTENSIONS = {
    ".md", ".txt", ".rst",          # docs
    ".json", ".yaml", ".yml",       # config
    ".toml", ".ini", ".cfg",        # config
    ".lock", ".sum",                # lockfiles
    ".png", ".jpg", ".gif", ".svg", # images
    ".woff", ".ttf", ".eot",        # fonts
    ".mp4", ".mp3", ".wav",         # media
    ".pdf", ".doc", ".docx",        # documents
    ".zip", ".tar", ".gz",          # archives
    ".env", ".env.example",         # env files
    ".gitignore", ".dockerignore",  # ignore files
    ".min.js", ".min.css",          # minified — useless for parsing
}

# Skip these directories entirely
SKIP_DIRECTORIES = {
    "node_modules",
    ".git",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    "vendor",
    "coverage",
    ".next",
    ".nuxt",
    "venv",
    "env",
    ".venv",
}

# Skip files over this size — too large to parse meaningfully
# 500KB is generous. Most source files are under 50KB.
MAX_FILE_SIZE_BYTES = 500_000


# ─────────────────────────────────────────
# URL PARSER
# ─────────────────────────────────────────

def parse_github_url(url: str) -> tuple[str, str]:
    """
    Extract owner and repo name from any GitHub URL format.

    Handles:
      https://github.com/expressjs/express
      https://github.com/expressjs/express.git
      https://github.com/expressjs/express/tree/master
      github.com/expressjs/express
      expressjs/express

    Returns:
      ("expressjs", "express")

    Raises:
      ValueError if URL doesn't look like a GitHub repo
    """
    # Strip whitespace
    url = url.strip()

    # Pattern: anything/owner/repo optionally followed by /more/stuff
    # This handles all the URL formats above
    pattern = r"(?:https?://)?(?:www\.)?github\.com/([^/]+)/([^/\s\.]+)"
    match = re.search(pattern, url)

    if match:
        owner = match.group(1)
        repo = match.group(2).replace(".git", "")
        return owner, repo

    # Maybe they just typed "owner/repo" directly
    simple_pattern = r"^([a-zA-Z0-9_.-]+)/([a-zA-Z0-9_.-]+)$"
    match = re.match(simple_pattern, url)
    if match:
        return match.group(1), match.group(2)

    raise ValueError(
        f"Cannot parse GitHub URL: '{url}'\n"
        f"Expected format: https://github.com/owner/repo"
    )


def get_file_language(file_path: str) -> Optional[str]:
    """
    Detect programming language from file extension.
    Returns None if we don't support this file type.
    """
    # Get extension, lowercased
    _, ext = os.path.splitext(file_path.lower())

    # Check if it's a file we should skip
    if ext in SKIP_EXTENSIONS:
        return None

    # Check if it's a known language
    return EXTENSION_TO_LANGUAGE.get(ext)  # None if unknown


def should_skip_path(file_path: str) -> bool:
    """
    Check if a file path contains a directory we should skip.
    e.g. "node_modules/lodash/array.js" → True
    """
    parts = file_path.split("/")
    return any(part in SKIP_DIRECTORIES for part in parts)


# ─────────────────────────────────────────
# MAIN FETCHER CLASS
# ─────────────────────────────────────────

class RepoFetcher:
    """
    Fetches all code files from any public GitHub repo.

    Usage:
        fetcher = RepoFetcher()
        result = await fetcher.fetch("https://github.com/expressjs/express")
        print(f"Fetched {len(result.files)} files")
        for file in result.files:
            print(f"{file.path} ({file.language})")
    """

    def __init__(self, github_token: Optional[str] = None):
        """
        Initialize with GitHub token.
        Token is optional but strongly recommended — without it
        you get 60 requests/hour which is basically nothing.
        """
        token = github_token or os.getenv("GITHUB_TOKEN")
        if not token:
            logger.warning(
                "No GitHub token provided. "
                "Rate limit: 60 requests/hour. "
                "Set GITHUB_TOKEN in .env"
            )
        # PyGithub client
        # None token = unauthenticated (60 req/hr)
        # With token = 5000 req/hr
        self.client = Github(token)

    async def fetch(self, url: str) -> FetchResult:
        """
        Main entry point. Given a GitHub URL, return all code files.

        This is async because in the pipeline we'll be doing
        multiple fetches concurrently. The actual GitHub API calls
        are synchronous (PyGithub limitation) but we run them in
        a thread pool to not block the event loop.
        """
        # Parse URL to get owner/repo
        owner, repo_name = parse_github_url(url)
        logger.info(f"Fetching repo: {owner}/{repo_name}")

        # Run sync GitHub API calls in thread pool
        # asyncio.to_thread() runs a sync function in a background thread
        # This prevents blocking the event loop while waiting for API
        result = await asyncio.to_thread(
            self._fetch_sync, owner, repo_name
        )
        return result

    def _fetch_sync(self, owner: str, repo_name: str) -> FetchResult:
        """
        Synchronous fetch implementation.
        Called via asyncio.to_thread() to not block event loop.
        """
        errors = []
        skipped = 0

        try:
            # Get repo object from GitHub API
            repo = self.client.get_repo(f"{owner}/{repo_name}")
        except GithubException as e:
            if e.status == 404:
                raise ValueError(f"Repo not found: {owner}/{repo_name}")
            elif e.status == 403:
                raise ValueError(
                    "GitHub API rate limit exceeded. "
                    "Add GITHUB_TOKEN to .env"
                )
            raise

        # Build repo metadata
        metadata = RepoMetadata(
            owner=owner,
            name=repo_name,
            full_name=repo.full_name,
            default_branch=repo.default_branch,
            description=repo.description or "",
            stars=repo.stargazers_count,
            language=repo.language or "unknown",
            file_count=0,  # updated below
            is_private=repo.private,
        )

        if metadata.is_private:
            raise ValueError(
                f"Repo {owner}/{repo_name} is private. "
                "DevCode only supports public repos."
            )

        # Get full file tree
        # recursive=True gives us all files in one API call
        # This is much more efficient than traversing directory by directory
        logger.info(f"Fetching file tree for {owner}/{repo_name}...")
        try:
            tree = repo.get_git_tree(
                sha=repo.default_branch,
                recursive=True
            )
        except GithubException as e:
            raise ValueError(f"Failed to get file tree: {e}")

        # Filter to code files only
        code_files_to_fetch = []
        for item in tree.tree:
            # Only process files (not directories)
            if item.type != "blob":
                continue

            # Skip directories we don't want
            if should_skip_path(item.path):
                skipped += 1
                continue

            # Check if it's a language we support
            language = get_file_language(item.path)
            if language is None:
                skipped += 1
                continue

            # Skip files that are too large
            if item.size and item.size > MAX_FILE_SIZE_BYTES:
                logger.debug(f"Skipping large file: {item.path} ({item.size} bytes)")
                skipped += 1
                continue

            code_files_to_fetch.append({
                "path": item.path,
                "sha": item.sha,
                "size": item.size or 0,
                "language": language,
            })

        logger.info(
            f"Found {len(code_files_to_fetch)} code files "
            f"(skipped {skipped} non-code files)"
        )

        # Fetch file contents
        # We fetch in batches to be respectful of rate limits
        fetched_files = []
        for i, file_info in enumerate(code_files_to_fetch):
            try:
                content = self._fetch_file_content(repo, file_info["path"])
                if content is None:
                    skipped += 1
                    continue

                fetched_files.append(FetchedFile(
                    path=file_info["path"],
                    content=content,
                    language=file_info["language"],
                    size=file_info["size"],
                    sha=file_info["sha"],
                ))

                # Log progress every 50 files
                if (i + 1) % 50 == 0:
                    logger.info(
                        f"Fetched {i + 1}/{len(code_files_to_fetch)} files..."
                    )

            except Exception as e:
                logger.warning(f"Failed to fetch {file_info['path']}: {e}")
                errors.append(f"{file_info['path']}: {str(e)}")
                continue

        metadata.file_count = len(fetched_files)

        logger.info(
            f"Done. Fetched {len(fetched_files)} files, "
            f"skipped {skipped}, errors {len(errors)}"
        )

        return FetchResult(
            metadata=metadata,
            files=fetched_files,
            skipped_files=skipped,
            errors=errors,
        )

    def _fetch_file_content(
        self,
        repo: Repository,
        file_path: str
    ) -> Optional[str]:
        """
        Fetch content of a single file.
        Returns None if file can't be decoded as text.

        GitHub API returns content as base64-encoded string.
        We decode it and return the raw text.
        """
        try:
            file_obj = repo.get_contents(file_path)

            # GitHub returns content as base64
            # decode=True handles this automatically
            if hasattr(file_obj, 'decoded_content'):
                raw_bytes = file_obj.decoded_content
            else:
                # Fallback: manual base64 decode
                raw_bytes = base64.b64decode(file_obj.content)

            # Try to decode as UTF-8
            # Some files (binaries disguised as code) will fail here
            try:
                return raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                # Try latin-1 as fallback
                try:
                    return raw_bytes.decode("latin-1")
                except UnicodeDecodeError:
                    logger.debug(f"Cannot decode {file_path} as text, skipping")
                    return None

        except GithubException as e:
            if e.status == 404:
                logger.debug(f"File not found: {file_path}")
                return None
            raise


# ─────────────────────────────────────────
# QUICK TEST
# Run this file directly to test it works:
# python repo_fetcher.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    import asyncio

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    async def test():
        fetcher = RepoFetcher()

        # Test URL parsing first
        print("Testing URL parsing...")
        test_urls = [
            "https://github.com/expressjs/express",
            "https://github.com/expressjs/express.git",
            "https://github.com/expressjs/express/tree/master",
            "pallets/flask",
        ]
        for url in test_urls:
            owner, repo = parse_github_url(url)
            print(f"  {url} → {owner}/{repo}")

        print()

        # Test actual fetch on a small repo
        print("Fetching pallets/flask (small Python repo)...")
        result = await fetcher.fetch("https://github.com/pallets/flask")

        print(f"\nResults:")
        print(f"  Repo:         {result.metadata.full_name}")
        print(f"  Stars:        {result.metadata.stars}")
        print(f"  Language:     {result.metadata.language}")
        print(f"  Files fetched:{len(result.files)}")
        print(f"  Files skipped:{result.skipped_files}")
        print(f"  Errors:       {len(result.errors)}")

        print(f"\nFirst 5 files:")
        for f in result.files[:5]:
            print(f"  [{f.language:12}] {f.path} ({f.size} bytes)")

        print(f"\nLanguage breakdown:")
        from collections import Counter
        langs = Counter(f.language for f in result.files)
        for lang, count in langs.most_common():
            print(f"  {lang:15} {count} files")

    asyncio.run(test())