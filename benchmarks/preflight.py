"""Environment preflight checks for benchmark execution."""
from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def check_venv_pytest(
    repo_root: Optional[Path] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify active Python and `pytest` resolve inside the project's `.venv`."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    venv_dir = root / ".venv"
    raw_py = python_exe or sys.executable
    py = Path(raw_py) if Path(raw_py).is_absolute() else (Path.cwd() / raw_py)
    pytest_bin = which_fn("pytest")

    if venv_dir not in py.parents and Path(sys.prefix).resolve() != venv_dir:
        return {
            "ok": False,
            "cause": "missing_venv",
            "fix": f"Activate the repo virtualenv first: source {venv_dir}/bin/activate",
        }
    if not pytest_bin:
        return {
            "ok": False,
            "cause": "missing_venv",
            "fix": f"Install pytest inside .venv: {venv_dir}/bin/pip install pytest",
        }
    pytest_path = Path(pytest_bin).resolve()
    if venv_dir not in pytest_path.parents:
        return {
            "ok": False,
            "cause": "missing_venv",
            "fix": f"`which pytest` resolved to {pytest_path}; activate {venv_dir}/bin/activate",
        }
    return {"ok": True, "message": f"Python and pytest verified inside {venv_dir}"}


def check_ollama(
    base_url: str = "http://127.0.0.1:11434",
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: float = 3.0,
) -> Dict[str, Any]:
    """Verify the local Ollama daemon responds on `/api/tags`."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with opener(tags_url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "cause": "ollama_unreachable",
            "fix": f"Start local Ollama daemon (`ollama serve`) and ensure {tags_url} is reachable ({exc})",
        }
    models = [m.get("name", "") for m in payload.get("models", []) if isinstance(m, dict)]
    return {"ok": True, "message": f"Ollama online ({len(models)} model(s) registered)", "models": models}


def check_model(
    model: Optional[str] = None,
    base_url: str = "http://127.0.0.1:11434",
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Dict[str, Any]:
    """Verify the requested Ollama model is pulled locally (or ZAI_API_KEY is set for Z.AI models)."""
    target_model = (model or os.environ.get("MODEL") or "qwen2.5-coder:3b").strip()
    if target_model.lower().startswith("glm-") or os.environ.get("LLM_PROVIDER", "").strip().lower() in ("z.ai", "zai"):
        if not os.environ.get("ZAI_API_KEY", "").strip():
            return {
                "ok": False,
                "cause": "missing_zai_api_key",
                "fix": "Export ZAI_API_KEY before running Z.AI models (e.g. export ZAI_API_KEY=...)",
            }
        return {"ok": True, "message": f"Z.AI model '{target_model}' configured via ZAI_API_KEY"}
    ollama_res = check_ollama(base_url=base_url, opener=opener)
    if not ollama_res["ok"]:
        return ollama_res
    available = ollama_res.get("models", [])
    if target_model not in available:
        return {
            "ok": False,
            "cause": "missing_model",
            "fix": f"Model '{target_model}' is not registered locally. Run: ollama pull {target_model}",
        }
    return {"ok": True, "message": f"Model '{target_model}' is ready"}


def run_preflight(
    model: Optional[str] = None,
    repo_root: Optional[Path] = None,
    base_url: str = "http://127.0.0.1:11434",
) -> Dict[str, Any]:
    """Run all benchmark preflight checks and return a unified status dictionary."""
    venv_res = check_venv_pytest(repo_root=repo_root)
    if not venv_res["ok"]:
        return venv_res
    model_res = check_model(model=model, base_url=base_url)
    if not model_res["ok"]:
        return model_res
    return {
        "ok": True,
        "message": f"{venv_res['message']}; {model_res['message']}",
    }
