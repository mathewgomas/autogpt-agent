from pathlib import Path
from typing import List


def repository_summary(root: str = ".") -> List[str]:
    """Lists repository files while excluding virtualenvs, caches, and .git metadata."""
    skip_parts = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
    files: List[str] = []

    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        if any(part in skip_parts for part in p.parts):
            continue
        files.append(str(p))

    return files[:200]
