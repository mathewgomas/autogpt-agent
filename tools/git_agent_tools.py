import os
import subprocess
from pathlib import Path
from typing import Any, Dict
from github import Github
from config import GITHUB_TOKEN

def run_command(command: str, cwd: str = ".") -> Dict[str, Any]:
    """
    Executes a shell command (e.g., pytest, vitest, git commands) 
    and captures stdout, stderr, and the returncode.
    """
    try:
        env = os.environ.copy()
        resolved_cwd = str(Path(cwd).resolve())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{resolved_cwd}{os.pathsep}{existing_pp}"
            if existing_pp
            else resolved_cwd
        )
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=180
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-3000:] if proc.stdout else "",
            "stderr": proc.stderr[-3000:] if proc.stderr else ""
        }
    except subprocess.TimeoutExpired:
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": "Command timed out after 180 seconds"
        }
    except Exception as e:
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Subprocess execution error: {str(e)}"
        }

def clone_repo(repo_url: str, dest_dir: str) -> Dict[str, Any]:
    """
    Clones a remote git repository into dest_dir for local analysis and testing.
    """
    dest = Path(dest_dir).resolve()
    if dest.exists() and any(dest.iterdir()):
        return {"status": "exists", "path": str(dest)}
    
    res = run_command(f"git clone {repo_url} {dest}")
    if res["exit_code"] == 0:
        return {"status": "cloned", "path": str(dest)}
    return {"status": "error", "error": res["stderr"]}

def create_pull_request(repo_name: str, branch_name: str, title: str, body: str, base_branch: str = "main") -> Dict[str, Any]:
    """
    Creates a GitHub Pull Request using PyGithub credentials.
    repo_name should be formatted as 'owner/repo'.
    """
    if not GITHUB_TOKEN:
        return {"error": "GITHUB_TOKEN is not configured in environment or .env"}
    try:
        gh = Github(GITHUB_TOKEN)
        repo = gh.get_repo(repo_name)
        pr = repo.create_pull(
            title=title,
            body=body,
            head=branch_name,
            base=base_branch
        )
        return {
            "pr_url": pr.html_url,
            "pr_number": pr.number,
            "status": "created"
        }
    except Exception as e:
        return {"error": f"GitHub API error: {str(e)}"}
