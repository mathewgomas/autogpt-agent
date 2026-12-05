from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import jwt

GITHUB_API_DEFAULT = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"

# Transport signature: (method, url, headers, json_body_or_none) -> (status_code, response_dict)
HttpTransport = Callable[[str, str, dict[str, str], dict[str, Any] | None], tuple[int, dict[str, Any]]]


class GitHubAPIError(RuntimeError):
    """Raised when the GitHub REST API returns an unexpected HTTP status."""

    def __init__(self, method: str, url: str, status_code: int, message: str, payload: dict[str, Any] | None = None):
        self.method = method
        self.url = url
        self.status_code = status_code
        self.payload = payload or {}
        super().__init__(f"GitHub API {method} {url} failed ({status_code}): {message}")


@dataclass
class CachedInstallationToken:
    token: str
    expires_at_epoch: float
    installation_id: int


_TOKEN_CACHE: dict[str, CachedInstallationToken] = {}


def clear_token_cache() -> None:
    """Clear in-memory installation access tokens (used in tests and key rotation)."""
    _TOKEN_CACHE.clear()


def default_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            parsed = json.loads(raw) if raw else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else {"items": parsed}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"message": raw or str(exc)}
        msg = parsed.get("message", str(exc)) if isinstance(parsed, dict) else str(exc)
        raise GitHubAPIError(method, url, exc.code, msg, parsed if isinstance(parsed, dict) else {}) from exc


def load_private_key_pem() -> str:
    """Load GitHub App RSA private key from env (supports literal \\n escapes or file path)."""
    inline = os.environ.get("GITHUB_APP_PRIVATE_KEY", "").strip()
    if inline:
        return inline.replace("\\n", "\n")
    key_path = os.environ.get("GITHUB_APP_PRIVATE_KEY_PATH", "").strip()
    if key_path:
        return Path(key_path).read_text(encoding="utf-8").strip()
    return ""


def build_app_jwt(
    app_id: str | int,
    private_key_pem: str,
    *,
    now: float | None = None,
    ttl_seconds: int = 540,
) -> str:
    """Generate an RS256 GitHub App JWT with 60s clock-drift leeway."""
    if not str(app_id).strip():
        raise ValueError("GITHUB_APP_ID is required to sign a GitHub App JWT")
    if not private_key_pem.strip():
        raise ValueError("GitHub App private key PEM is empty")
    if ttl_seconds <= 0 or ttl_seconds > 600:
        raise ValueError("GitHub App JWT ttl_seconds must be between 1 and 600")

    ts = int(now if now is not None else time.time())
    claims = {
        "iat": ts - 60,
        "exp": ts + ttl_seconds,
        "iss": str(app_id).strip(),
    }
    token = jwt.encode(claims, private_key_pem, algorithm="RS256")
    return token.decode("utf-8") if isinstance(token, bytes) else token


def _parse_iso8601_epoch(ts_str: str, fallback_now: float) -> float:
    if not ts_str:
        return fallback_now + 3600.0
    normalized = ts_str.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return fallback_now + 3600.0


def _github_headers(bearer_token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {bearer_token}",
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
        "Content-Type": "application/json",
        "User-Agent": "autogpt-repair-agent",
    }


def get_installation_id(
    repo_full_name: str,
    *,
    app_jwt: str,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> int:
    """Resolve installation ID for `owner/repo` via GET /repos/{owner}/{repo}/installation."""
    explicit = os.environ.get("GITHUB_APP_INSTALLATION_ID", "").strip()
    if explicit:
        return int(explicit)
    url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/installation"
    status, data = transport("GET", url, _github_headers(app_jwt), None)
    if status >= 400 or "id" not in data:
        raise GitHubAPIError("GET", url, status, data.get("message", "Missing installation id"), data)
    return int(data["id"])


def get_installation_token(
    repo_full_name: str,
    *,
    installation_id: int | None = None,
    force_refresh: bool = False,
    now: float | None = None,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> str:
    """Return a valid GitHub App installation token (cached) or fall back to GITHUB_TOKEN."""
    app_id = os.environ.get("GITHUB_APP_ID", "").strip()
    pem = load_private_key_pem()
    if not app_id or not pem:
        pat = os.environ.get("GITHUB_TOKEN", "").strip()
        if pat:
            return pat
        raise RuntimeError(
            "GitHub credentials not configured: set GITHUB_APP_ID + GITHUB_APP_PRIVATE_KEY[_PATH] or GITHUB_TOKEN"
        )

    current_ts = float(now if now is not None else time.time())
    cache_key = f"{repo_full_name}:{installation_id or 'auto'}"
    if not force_refresh and cache_key in _TOKEN_CACHE:
        cached = _TOKEN_CACHE[cache_key]
        if cached.expires_at_epoch - 60.0 > current_ts:
            return cached.token

    app_jwt = build_app_jwt(app_id, pem, now=current_ts)
    resolved_install_id = (
        int(installation_id)
        if installation_id is not None
        else get_installation_id(repo_full_name, app_jwt=app_jwt, api_base=api_base, transport=transport)
    )

    url = f"{api_base.rstrip('/')}/app/installations/{resolved_install_id}/access_tokens"
    status, data = transport("POST", url, _github_headers(app_jwt), {})
    if status >= 400 or "token" not in data:
        raise GitHubAPIError("POST", url, status, data.get("message", "Missing installation token"), data)

    token = str(data["token"])
    expires_epoch = _parse_iso8601_epoch(str(data.get("expires_at", "")), current_ts)
    _TOKEN_CACHE[cache_key] = CachedInstallationToken(
        token=token,
        expires_at_epoch=expires_epoch,
        installation_id=resolved_install_id,
    )
    return token


def get_pull_request_head_sha(
    repo_full_name: str,
    pr_number: int,
    *,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> dict[str, str]:
    """Fetch live head_sha and base_ref for an open PR via GET /repos/{owner}/{repo}/pulls/{pr_number}."""
    token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
    url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/pulls/{int(pr_number)}"
    status, data = transport("GET", url, _github_headers(token), None)
    if status >= 400:
        raise GitHubAPIError("GET", url, status, data.get("message", "PR lookup failed"), data)
    head_sha = str((data.get("head") or {}).get("sha") or "")
    base_ref = str((data.get("base") or {}).get("ref") or "main")
    if not head_sha:
        raise GitHubAPIError("GET", url, status, "PR payload missing head.sha", data)
    return {"head_sha": head_sha, "base_branch": base_ref}


def post_commit_status(
    repo_full_name: str,
    sha: str,
    *,
    state: str,
    context: str = "autogpt-repair-agent",
    description: str = "",
    target_url: str | None = None,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> dict[str, Any]:
    """Create a commit status (error | failure | pending | success) on `sha`."""
    valid_states = {"error", "failure", "pending", "success"}
    if state not in valid_states:
        raise ValueError(f"Invalid commit status state {state!r}; expected one of {sorted(valid_states)}")

    token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
    url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/statuses/{sha}"
    payload: dict[str, Any] = {
        "state": state,
        "context": context,
        "description": description[:140],
    }
    if target_url:
        payload["target_url"] = target_url
    status, data = transport("POST", url, _github_headers(token), payload)
    if status >= 400:
        raise GitHubAPIError("POST", url, status, data.get("message", "Commit status failed"), data)
    return data


def post_issue_comment(
    repo_full_name: str,
    issue_number: int,
    body: str,
    *,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> dict[str, Any]:
    """Post a markdown comment on a GitHub issue or pull request."""
    token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
    url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/issues/{int(issue_number)}/comments"
    status, data = transport("POST", url, _github_headers(token), {"body": body})
    if status >= 400:
        raise GitHubAPIError("POST", url, status, data.get("message", "Issue comment failed"), data)
    return data


def create_pull_request(
    repo_full_name: str,
    *,
    title: str,
    head: str,
    base: str,
    body: str,
    draft: bool = False,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> dict[str, Any]:
    """Open a pull request via POST /repos/{owner}/{repo}/pulls."""
    token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
    url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/pulls"
    payload = {
        "title": title,
        "head": head,
        "base": base,
        "body": body,
        "draft": draft,
    }
    status, data = transport("POST", url, _github_headers(token), payload)
    if status >= 400:
        raise GitHubAPIError("POST", url, status, data.get("message", "Create PR failed"), data)
    return data


def _summarize_patch_diff(patch_path: Path) -> str:
    if not patch_path.exists():
        return "Patch file unavailable"
    lines = patch_path.read_text(encoding="utf-8", errors="replace").splitlines()
    files: list[str] = []
    added = 0
    removed = 0
    for line in lines:
        if line.startswith("+++ b/"):
            files.append(line[6:])
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    file_list = ", ".join(f"`{f}`" for f in files) if files else "`unknown`"
    return f"Modified {file_list} (`+{added}` / `-{removed}` lines)"


def build_pr_body(record: Any) -> str:
    fr = record.failure_report or {}
    telem = record.telemetry or {}
    nodes = ", ".join(fr.get("failing_nodes", [])[:10]) or "N/A"
    err_types = ", ".join(fr.get("error_types", [])[:10]) or "N/A"
    patch_summary = (
        _summarize_patch_diff(Path(record.patch_file))
        if getattr(record, "patch_file", None)
        else f"Diff SHA-256 `{record.diff_sha256}`"
    )
    return f"""### Autonomous Repair (`{record.job_id}`)

Verified fix generated and validated in an isolated workspace before PR creation.

#### Failure Signature & Root Cause
- **Failure Signature:** `{fr.get("failure_signature_hash", "N/A")}` (`{fr.get("runner", "unknown")}`)
- **Error Types:** `{err_types}`
- **Reproduced Targets:** `{nodes}`

#### Patch Summary
- {patch_summary}
- **Diff SHA-256:** `{record.diff_sha256}`

#### Verification Results & Provenance
| Metric | Value |
|---|---|
| **Base Commit (`head_sha`)** | `{record.head_sha}` |
| **Config SHA-256** | `{record.config_sha256}` |
| **Diff SHA-256** | `{record.diff_sha256}` |
| **Trajectory Hash** | `{record.trajectory_hash}` |
| **Post-Patch Test Exit** | `{telem.get("post_test_exit_code")}` (`{telem.get("post_test_elapsed_s")}s`) |
| **LLM Calls / Tokens** | `{telem.get("llm_calls", 0)}` calls / `{telem.get("total_tokens", 0)}` tokens |
"""


def _resolve_git_remote(repo_full_name: str, *, api_base: str, transport: HttpTransport) -> str:
    repo_path = Path(repo_full_name)
    if repo_path.exists():
        return str(repo_path.resolve())
    token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
    return f"https://x-access-token:{token}@github.com/{repo_full_name}.git"


def _resolve_open_pr_branch(
    repo_full_name: str,
    existing_pr_url: str | None,
    *,
    api_base: str,
    transport: HttpTransport,
) -> tuple[str, str] | None:
    if not existing_pr_url or "/pull/" not in existing_pr_url:
        return None
    tail = existing_pr_url.rstrip("/").rsplit("/pull/", 1)[-1]
    if not tail.isdigit():
        return None
    try:
        token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
        url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/pulls/{int(tail)}"
        status, data = transport("GET", url, _github_headers(token), None)
        if status == 200 and data.get("state") == "open":
            head_ref = (data.get("head") or {}).get("ref")
            html_url = data.get("html_url") or existing_pr_url
            if head_ref:
                return str(head_ref), str(html_url)
    except Exception:
        return None
    return None


def apply_patch_and_open_pr(
    *,
    repo_full_name: str,
    base_branch: str,
    head_sha: str,
    record: Any,
    existing_pr_url: str | None = None,
    api_base: str = GITHUB_API_DEFAULT,
    transport: HttpTransport = default_http_transport,
) -> str:
    """Apply record.patch_file onto head_sha, push fix/repair-<job_id> branch, and open a GitHub PR."""
    if record.outcome != "PASS" or not record.patch_file or not record.diff_sha256:
        raise ValueError("Refusing PR creation: repair record did not pass verification gate")

    patch_path = Path(record.patch_file).resolve()
    if not patch_path.exists() or patch_path.stat().st_size == 0:
        raise ValueError(f"Refusing PR creation: patch file missing or empty ({patch_path})")

    remote_url = _resolve_git_remote(repo_full_name, api_base=api_base, transport=transport)
    reused = _resolve_open_pr_branch(repo_full_name, existing_pr_url, api_base=api_base, transport=transport)
    branch_name = reused[0] if reused else f"fix/repair-{record.job_id}"

    with tempfile.TemporaryDirectory(prefix="gh_pr_push_") as tmpdir:
        tmp_root = Path(tmpdir)
        sys_cfg = tmp_root / "gitconfig_safe"
        sys_cfg.write_text("[safe]\n\tdirectory = *\n", encoding="utf-8")
        git_env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_SYSTEM": str(sys_cfg),
        }

        ws = tmp_root / "repo"
        subprocess.run(["git", "clone", "--no-checkout", remote_url, str(ws)], env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "checkout", "-b", branch_name, head_sha], cwd=ws, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch_path)], cwd=ws, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "autogpt-repair[bot]@users.noreply.github.com"], cwd=ws, env=git_env, check=True)
        subprocess.run(["git", "config", "user.name", "AutoGPT Repair Agent"], cwd=ws, env=git_env, check=True)
        subprocess.run(["git", "add", "-A"], cwd=ws, env=git_env, check=True)
        subprocess.run(
            ["git", "commit", "-m", f"fix: automated repair for {head_sha[:10]} ({record.job_id})"],
            cwd=ws,
            env=git_env,
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "push", "--force-with-lease", "-u", "origin", branch_name], cwd=ws, env=git_env, check=True, capture_output=True)

    if reused:
        return reused[1]

    try:
        pr = create_pull_request(
            repo_full_name,
            title=f"fix: automated repair for {head_sha[:10]} ({record.job_id})",
            head=branch_name,
            base=base_branch,
            body=build_pr_body(record),
            api_base=api_base,
            transport=transport,
        )
        return str(pr["html_url"])
    except GitHubAPIError as exc:
        if exc.status_code == 422 and "/" in repo_full_name:
            owner = repo_full_name.split("/", 1)[0]
            token = get_installation_token(repo_full_name, api_base=api_base, transport=transport)
            list_url = f"{api_base.rstrip('/')}/repos/{repo_full_name}/pulls?state=open&head={owner}:{branch_name}"
            status, items = transport("GET", list_url, _github_headers(token), None)
            if status == 200 and isinstance(items, list) and items and items[0].get("html_url"):
                return str(items[0]["html_url"])
        raise
