from pathlib import Path
from typing import List


def search_text(pattern: str, root: str = ".", directory: str = "") -> List[str]:
    """Find files under root containing a case-insensitive match for pattern."""
    target_root = directory or root or "."
    skip_parts = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
    matches: List[str] = []

    for file in sorted(Path(target_root).rglob("*")):
        if not file.is_file():
            continue
        if any(part in skip_parts for part in file.parts):
            continue
        try:
            text = file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if pattern.lower() in text.lower():
            matches.append(str(file))
            if len(matches) >= 100:
                break

    return matches
