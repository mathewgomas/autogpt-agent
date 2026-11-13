from pathlib import Path
from typing import Optional


def detect_test_command(root: str = ".") -> Optional[str]:
    """Detects the primary test runner command for a repository."""
    skip_parts = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
    names = {
        p.name
        for p in Path(root).rglob("*")
        if not any(part in skip_parts for part in p.parts)
    }

    if "vitest.config.ts" in names or "vitest.config.js" in names:
        return "pnpm vitest run"
    if "pytest.ini" in names or any(n.startswith("test_") and n.endswith(".py") for n in names):
        return "pytest"
    if "pyproject.toml" in names:
        pyproject = Path(root) / "pyproject.toml"
        if pyproject.exists() and "pytest" in pyproject.read_text(encoding="utf-8", errors="ignore"):
            return "pytest"
    if "package.json" in names:
        return "npm test"
    return None
