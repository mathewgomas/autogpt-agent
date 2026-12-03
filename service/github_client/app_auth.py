from __future__ import annotations

import os
import subprocess
import tempfile
import urllib.request
import json
from pathlib import Path

from tools.run_github_repair import RepairRunRecord


def build_pr_body(record: RepairRunRecord) -> str:
    fr = record.failure_report or {}
    telem = record.telemetry or {}
    nodes = ", ".join(fr.get("failing_nodes", [])[:10]) or "N/A"
    return f"""### Autonomous Repair (`{record.job_id}`)

Verified fix generated and validated in an isolated workspace before PR creation.

#### Provenance & Verification Gate
| Metric | Value |
|---|---|
| **Base Commit (`head_sha`)** | `{record.head_sha}` |
| **Failure Signature** | `{fr.get("failure_signature_hash", "N/A")}` (`{fr.get("runner", "unknown")}`) |
| **Reproduced Targets** | `{nodes}` |
| **Config SHA-256** | `{record.config_sha256}` |
| **Diff SHA-256** | `{record.diff_sha256}` |
| **Trajectory Hash** | `{record.trajectory_hash}` |
| **Post-Patch Test Exit** | `{telem.get("post_test_exit_code")}` (`{telem.get("post_test_elapsed_s")}s`) |
| **LLM Calls / Tokens** | `{telem.get("llm_calls", 0)}` calls / `{telem.get("total_tokens", 0)}` tokens |
"""


def apply_patch_and_open_pr(
    *,
    repo_full_name: str,
    base_branch: str,
    head_sha: str,
    record: RepairRunRecord,
) -> str:
    """Apply record.patch_file onto head_sha, push autofix branch, and open a GitHub PR."""
    if record.outcome != "PASS" or not record.patch_file or not record.diff_sha256:
        raise ValueError("Refusing PR creation: repair record did not pass verification gate")

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to push repair branch and open PR")

    patch_path = Path(record.patch_file).resolve()
    branch_name = f"autofix/{record.job_id}"
    remote_url = f"https://x-access-token:{token}@github.com/{repo_full_name}.git"

    with tempfile.TemporaryDirectory(prefix="gh_pr_push_") as tmpdir:
        ws = Path(tmpdir) / "repo"
        subprocess.run(["git", "clone", "--no-checkout", remote_url, str(ws)], check=True, capture_output=True)
        subprocess.run(["git", "checkout", "-b", branch_name, head_sha], cwd=ws, check=True, capture_output=True)
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch_path)], cwd=ws, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "autogpt-repair[bot]@users.noreply.github.com"], cwd=ws, check=True)
        subprocess.run(["git", "config", "user.name", "AutoGPT Repair Agent"], cwd=ws, check=True)
        subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
        subprocess.run(
            ["git", "commit", "-m", f"fix: automated repair for {head_sha[:10]} ({record.job_id})"],
            cwd=ws,
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "push", "-u", "origin", branch_name], cwd=ws, check=True, capture_output=True)

    api_url = f"https://api.github.com/repos/{repo_full_name}/pulls"
    payload = json.dumps(
        {
            "title": f"fix: automated repair for {head_sha[:10]} ({record.job_id})",
            "head": branch_name,
            "base": base_branch,
            "body": build_pr_body(record),
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        api_url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data["html_url"])
