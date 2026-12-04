from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path


def _run_cmd(cmd: list[str], cwd: Path, timeout_s: int = 60) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout or "", time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, f"{partial}\n[TIMEOUT after {timeout_s}s]", time.perf_counter() - t0


def get_workspace_diff(workspace: Path) -> str:
    """Return unified diff of tracked source edits in workspace, ignoring bytecode caches."""
    _, diff_out, _ = _run_cmd(
        ["git", "diff", "HEAD", "--no-color", "--", ".", ":(exclude)__pycache__", ":(exclude)*.pyc"],
        cwd=workspace,
        timeout_s=30,
    )
    return diff_out


def verify_workspace_patch(
    workspace: Path, test_cmd: list[str], *, timeout_s: int = 180
) -> tuple[bool, int, str, float]:
    """Run independent post-patch test suite gate; returns (passed, exit_code, output, elapsed_s)."""
    for cache_dir in workspace.rglob("__pycache__"):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
    rc, out, elapsed = _run_cmd(test_cmd, cwd=workspace, timeout_s=timeout_s)
    return rc == 0, rc, out, elapsed
