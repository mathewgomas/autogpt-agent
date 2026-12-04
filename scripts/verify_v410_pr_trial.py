#!/usr/bin/env python3
"""Dispatch a signed GitHub workflow_run.failure webhook and verify live PR creation."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def sign_payload(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify V4.10 live GitHub repair + PR creation")
    parser.add_argument("--repo", required=True, help="owner/repo (e.g. mathewgomas/autogpt-repair-sandbox)")
    parser.add_argument("--head-sha", required=True, help="40-char failing commit SHA on GitHub")
    parser.add_argument("--branch", default="main", help="Base branch name")
    parser.add_argument("--base-url", default="http://localhost:8080", help="FastAPI service URL")
    parser.add_argument("--timeout-s", type=int, default=300, help="Max poll duration in seconds")
    args = parser.parse_args()

    load_env_file(Path(".env.service"))
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()
    if not secret:
        print("ERROR: GITHUB_WEBHOOK_SECRET is not set in environment or .env.service", file=sys.stderr)
        return 1

    run_id = int(time.time())
    payload = {
        "action": "completed",
        "repository": {
            "full_name": args.repo,
            "clone_url": f"https://github.com/{args.repo}.git",
            "default_branch": args.branch,
        },
        "workflow_run": {
            "id": run_id,
            "name": "CI",
            "conclusion": "failure",
            "head_sha": args.head_sha,
            "head_branch": args.branch,
            "html_url": f"https://github.com/{args.repo}/actions/runs/{run_id}",
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-GitHub-Event": "workflow_run",
        "X-GitHub-Delivery": f"v410-trial-{run_id}",
        "X-Hub-Signature-256": sign_payload(secret, raw_body),
    }

    req = urllib.request.Request(f"{args.base_url}/webhooks/github", data=raw_body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        dispatch = json.loads(resp.read().decode("utf-8"))
    print("Dispatched webhook:", json.dumps(dispatch))

    job_id = dispatch.get("job_id")
    if not job_id:
        print("ERROR: Webhook response missing job_id", file=sys.stderr)
        return 1

    deadline = time.monotonic() + args.timeout_s
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{args.base_url}/jobs/{job_id}", timeout=15) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        status = job.get("status")
        if status not in ("QUEUED", "RUNNING"):
            print("Final job record:", json.dumps(job, indent=2))
            if status == "PASS" and job.get("pr_url"):
                print(f"\nSUCCESS: Verified patch pushed and PR opened at {job['pr_url']}")
                return 0
            print(f"\nINCOMPLETE: status={status}, pr_url={job.get('pr_url')}", file=sys.stderr)
            return 2
        time.sleep(3)

    print(f"TIMEOUT: Job {job_id} did not finish within {args.timeout_s}s", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
