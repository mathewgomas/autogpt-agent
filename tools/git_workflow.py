from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


def _resolve_repo_dir(cwd: Optional[str] = None) -> Path:
    base = Path(cwd).expanduser().resolve() if cwd else Path(os.getcwd()).resolve()
    return base


def _run_git(args: List[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )


def git_status(cwd: Optional[str] = None, short: bool = True) -> Dict[str, Any]:
    """Return branch and working tree status for the target Git repository."""
    repo_dir = _resolve_repo_dir(cwd)
    if not repo_dir.is_dir():
        return {"ok": False, "error": f"Directory does not exist: {repo_dir}"}

    branch_proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir)
    if branch_proc.returncode != 0:
        return {
            "ok": False,
            "cwd": str(repo_dir),
            "error": (branch_proc.stderr or branch_proc.stdout or "Not a git repository").strip(),
        }

    status_args = ["status", "--porcelain"] if short else ["status"]
    status_proc = _run_git(status_args, repo_dir)
    raw_lines = [line for line in status_proc.stdout.splitlines() if line.strip()]

    return {
        "ok": status_proc.returncode == 0,
        "cwd": str(repo_dir),
        "branch": branch_proc.stdout.strip(),
        "clean": len(raw_lines) == 0,
        "changed_files": raw_lines,
        "output": status_proc.stdout.strip(),
    }


def git_diff(
    cwd: Optional[str] = None,
    path: Optional[str] = None,
    staged: bool = False,
) -> Dict[str, Any]:
    """Return unified git diff for unstaged or staged changes in the target repository."""
    repo_dir = _resolve_repo_dir(cwd)
    if not repo_dir.is_dir():
        return {"ok": False, "error": f"Directory does not exist: {repo_dir}"}

    cmd = ["diff"]
    if staged:
        cmd.append("--staged")
    if path:
        cmd.extend(["--", path])

    proc = _run_git(cmd, repo_dir)
    if proc.returncode != 0:
        return {
            "ok": False,
            "cwd": str(repo_dir),
            "error": (proc.stderr or proc.stdout or "git diff failed").strip(),
        }

    return {
        "ok": True,
        "cwd": str(repo_dir),
        "staged": staged,
        "path": path or "",
        "diff": proc.stdout,
    }


def git_branch(
    cwd: Optional[str] = None,
    name: Optional[str] = None,
    checkout: bool = True,
) -> Dict[str, Any]:
    """List local branches or create/switch to a branch in the target repository."""
    repo_dir = _resolve_repo_dir(cwd)
    if not repo_dir.is_dir():
        return {"ok": False, "error": f"Directory does not exist: {repo_dir}"}

    if not name or not name.strip():
        proc = _run_git(["branch", "--list"], repo_dir)
        if proc.returncode != 0:
            return {
                "ok": False,
                "cwd": str(repo_dir),
                "error": (proc.stderr or proc.stdout or "git branch failed").strip(),
            }
        branches = [b.lstrip("* ").strip() for b in proc.stdout.splitlines() if b.strip()]
        current = next(
            (b[2:].strip() for b in proc.stdout.splitlines() if b.startswith("* ")),
            "",
        )
        return {
            "ok": True,
            "cwd": str(repo_dir),
            "current": current,
            "branches": branches,
        }

    branch_name = name.strip()
    exists_proc = _run_git(["rev-parse", "--verify", f"refs/heads/{branch_name}"], repo_dir)
    if exists_proc.returncode == 0:
        if checkout:
            sw = _run_git(["checkout", branch_name], repo_dir)
            if sw.returncode != 0:
                return {"ok": False, "cwd": str(repo_dir), "error": sw.stderr.strip()}
        return {
            "ok": True,
            "cwd": str(repo_dir),
            "branch": branch_name,
            "created": False,
            "checked_out": checkout,
        }

    create_args = ["checkout", "-b", branch_name] if checkout else ["branch", branch_name]
    cr = _run_git(create_args, repo_dir)
    if cr.returncode != 0:
        return {
            "ok": False,
            "cwd": str(repo_dir),
            "error": (cr.stderr or cr.stdout or "Failed to create branch").strip(),
        }

    return {
        "ok": True,
        "cwd": str(repo_dir),
        "branch": branch_name,
        "created": True,
        "checked_out": checkout,
    }


STAGE_EXCLUDES = [
    ":(exclude,glob)**/__pycache__/**",
    ":(exclude,glob)**/*.pyc",
    ":(exclude,glob)**/.pytest_cache/**",
]


def git_commit(
    message: str,
    cwd: Optional[str] = None,
    files: Optional[List[str]] = None,
    stage_all: bool = True,
) -> Dict[str, Any]:
    """Stage specified or modified files and create a Git commit in the target repository."""
    repo_dir = _resolve_repo_dir(cwd)
    if not repo_dir.is_dir():
        return {"ok": False, "error": f"Directory does not exist: {repo_dir}"}

    commit_msg = (message or "").strip()
    if not commit_msg:
        return {"ok": False, "cwd": str(repo_dir), "error": "Commit message must not be empty."}

    if files:
        add_proc = _run_git(["add", "--", *files], repo_dir)
        if add_proc.returncode != 0:
            return {"ok": False, "cwd": str(repo_dir), "error": add_proc.stderr.strip()}
    elif stage_all:
        add_proc = _run_git(["add", "-A", "--", ".", *STAGE_EXCLUDES], repo_dir)
        if add_proc.returncode != 0:
            return {"ok": False, "cwd": str(repo_dir), "error": add_proc.stderr.strip()}

    staged_proc = _run_git(["diff", "--cached", "--name-only"], repo_dir)
    staged_files = sorted(staged_proc.stdout.splitlines())
    commit_proc = _run_git(["commit", "-m", commit_msg], repo_dir)
    if commit_proc.returncode != 0:
        err = (commit_proc.stderr or commit_proc.stdout or "git commit failed").strip()
        return {"ok": False, "cwd": str(repo_dir), "error": err}

    sha_proc = _run_git(["rev-parse", "--short", "HEAD"], repo_dir)
    return {
        "ok": True,
        "cwd": str(repo_dir),
        "commit": sha_proc.stdout.strip(),
        "message": commit_msg,
        "staged_files": staged_files,
        "output": commit_proc.stdout.strip(),
    }
