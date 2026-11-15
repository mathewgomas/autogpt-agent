from pathlib import Path
from typing import Dict


def detect_test_command(root: str = ".") -> Dict[str, str]:
    """Deterministically returns `python -m pytest` so the repository root is always on sys.path."""
    repo = Path(root).resolve()
    venv_python = repo / ".venv" / "bin" / "python"
    py_bin = str(venv_python) if venv_python.exists() else "python"
    pytest_cmd = f"{py_bin} -m pytest"

    if (repo / "pytest.ini").exists() or (repo / "pyproject.toml").exists() or (repo / "tests").is_dir():
        return {"framework": "pytest", "command": pytest_cmd}
    if any(repo.glob("test_*.py")) or any(repo.glob("*_test.py")):
        return {"framework": "pytest", "command": pytest_cmd}
    if (repo / "package.json").exists():
        return {"framework": "node", "command": "npm test"}
    return {"framework": "pytest", "command": pytest_cmd}
