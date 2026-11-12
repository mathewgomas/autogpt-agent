from pathlib import Path
from typing import List

IGNORED_DIRS = {".venv", ".git", "__pycache__", "node_modules", "logs", ".pytest_cache"}

def tree_view(root: str = ".") -> List[str]:
    """Recursively lists all project files, skipping virtualenvs, caches, and logs."""
    root_path = Path(root if root else ".")
    if not root_path.exists():
        return [f"Error: Path '{root}' does not exist"]

    results = []
    for path in sorted(root_path.rglob("*")):
        if any(ignored in path.parts for ignored in IGNORED_DIRS):
            continue
        rel_path = path.relative_to(root_path)
        results.append(f"{rel_path}/" if path.is_dir() else str(rel_path))
        if len(results) >= 300:
            results.append("... [truncated at 300 entries]")
            break

    return results
