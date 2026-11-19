import subprocess
from pathlib import Path

from tools.git_workflow import git_commit


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)


def _repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "T")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_stage_all_skips_caches_but_keeps_new_sources(tmp_path):
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "b.py").write_text("y = 1\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "a.cpython-314.pyc").write_bytes(b"\x00")
    (repo / ".pytest_cache").mkdir()
    (repo / ".pytest_cache" / "v").write_text("1", encoding="utf-8")
    res = git_commit(message="fix", cwd=str(repo), stage_all=True)
    assert res["ok"], res
    assert res["staged_files"] == ["a.py", "b.py"]
    tracked = _git(repo, "ls-files").stdout.split()
    assert "__pycache__/a.cpython-314.pyc" not in tracked
    assert ".pytest_cache/v" not in tracked


def test_explicit_files_are_unaffected(tmp_path):
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")
    (repo / "c.py").write_text("z = 1\n", encoding="utf-8")
    res = git_commit(message="only a", cwd=str(repo), files=["a.py"])
    assert res["ok"], res
    assert res["staged_files"] == ["a.py"]


def test_agent_quotes_shell_arguments_and_labels_the_preview():
    src = Path("agent.py").read_text(encoding="utf-8")
    assert "shlex.quote(commit_msg)" in src
    assert "shlex.quote(branch_name)" in src
    assert "Staged Repair Diff Preview" not in src
