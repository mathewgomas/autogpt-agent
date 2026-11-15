from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.git_workflow import git_branch, git_commit, git_diff, git_status
from tools.registry import TOOL_DEFINITIONS, dispatch_tool


@pytest.fixture()
def temp_git_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Dev User"], cwd=tmp_path, check=True)
    sample = tmp_path / "app.py"
    sample.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def test_git_tools_registered_in_tool_definitions() -> None:
    names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
    assert {"git_status", "git_diff", "git_branch", "git_commit"}.issubset(names)


def test_git_status_and_diff_lifecycle(temp_git_repo: Path) -> None:
    initial = git_status(cwd=str(temp_git_repo))
    assert initial["ok"] is True
    assert initial["branch"] == "main"
    assert initial["clean"] is True

    target = temp_git_repo / "app.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    dirty = git_status(cwd=str(temp_git_repo))
    assert dirty["clean"] is False
    assert any("app.py" in entry for entry in dirty["changed_files"])

    diff_res = git_diff(cwd=str(temp_git_repo), path="app.py")
    assert diff_res["ok"] is True
    assert "-    return a - b" in diff_res["diff"]
    assert "+    return a + b" in diff_res["diff"]


def test_git_branch_and_commit_via_dispatch(temp_git_repo: Path) -> None:
    br = dispatch_tool("git_branch", {"cwd": str(temp_git_repo), "name": "fix/add-bug", "checkout": True})
    assert br["ok"] is True
    assert br["branch"] == "fix/add-bug"
    assert br["created"] is True

    listed = git_branch(cwd=str(temp_git_repo))
    assert listed["current"] == "fix/add-bug"
    assert "main" in listed["branches"]

    (temp_git_repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    cm = dispatch_tool(
        "git_commit",
        {"cwd": str(temp_git_repo), "message": "fix: use addition in add()", "files": ["app.py"]},
    )
    assert cm["ok"] is True
    assert len(cm["commit"]) >= 7

    clean_after = git_status(cwd=str(temp_git_repo))
    assert clean_after["clean"] is True


def test_git_commit_rejects_empty_message(temp_git_repo: Path) -> None:
    res = git_commit(message="   ", cwd=str(temp_git_repo))
    assert res["ok"] is False
    assert "empty" in res["error"].lower()
