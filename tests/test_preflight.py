"""Unit tests for benchmarks.preflight checks."""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

from benchmarks.preflight import check_model, check_ollama, check_venv_pytest


def test_check_venv_pytest_succeeds_inside_venv(tmp_path):
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    py = venv_bin / "python"
    pt = venv_bin / "pytest"
    py.write_text("", encoding="utf-8")
    pt.write_text("", encoding="utf-8")

    res = check_venv_pytest(
        repo_root=tmp_path,
        which_fn=lambda _: str(pt),
        python_exe=str(py),
    )
    assert res["ok"] is True
    assert ".venv" in res["message"]


def test_check_venv_pytest_fails_outside_venv(tmp_path):
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    res = check_venv_pytest(
        repo_root=tmp_path,
        which_fn=lambda _: "/usr/bin/pytest",
        python_exe="/usr/bin/python3",
    )
    assert res["ok"] is False
    assert "activate" in res["fix"]


def test_check_ollama_and_model_success():
    payload = json.dumps({"models": [{"name": "qwen2.5-coder:3b"}]}).encode("utf-8")
    opener = lambda url, timeout=3.0: io.BytesIO(payload)
    assert check_ollama(opener=opener)["ok"] is True
    assert check_model(model="qwen2.5-coder:3b", opener=opener)["ok"] is True


def test_check_model_missing_suggests_pull():
    payload = json.dumps({"models": [{"name": "qwen2.5-coder:1.5b"}]}).encode("utf-8")
    opener = lambda url, timeout=3.0: io.BytesIO(payload)
    res = check_model(model="qwen2.5-coder:3b", opener=opener)
    assert res["ok"] is False
    assert "ollama pull qwen2.5-coder:3b" in res["fix"]


def test_check_ollama_unreachable_suggests_serve():
    def broken_opener(url, timeout=3.0):
        raise urllib.error.URLError("connection refused")

    res = check_ollama(opener=broken_opener)
    assert res["ok"] is False
    assert "ollama serve" in res["fix"]
