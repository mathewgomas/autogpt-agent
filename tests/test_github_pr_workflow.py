from __future__ import annotations

from types import SimpleNamespace
import service.worker.tasks as worker_tasks


def test_execute_repair_job_opens_pr_and_persists_pr_url(monkeypatch) -> None:
    monkeypatch.setenv("AUTO_OPEN_PR", "1")
    monkeypatch.setenv("GITHUB_REPORT_STATUS", "1")
    monkeypatch.setenv("REPAIR_EXECUTE", "1")
    monkeypatch.setenv("ENABLE_REPAIR_MEMORY", "1")

    recorded: dict[str, object] = {}

    monkeypatch.setattr(
        worker_tasks,
        "mark_job_running",
        lambda job_id: {
            "job_id": job_id,
            "repo_full_name": "mathewgomas/autogpt-repair-sandbox",
            "head_sha": "abc1234",
            "base_branch": "main",
            "pr_number": 42,
        },
    )

    fake_record = SimpleNamespace(
        job_id="job-pr-1",
        outcome="PASS",
        invalid=False,
        diff_sha256="deadbeef12345678",
        telemetry={"repair_memory_hits": 1},
    )
    monkeypatch.setattr(worker_tasks, "run_repair", lambda req: fake_record)
    monkeypatch.setattr(
        worker_tasks,
        "apply_patch_and_open_pr",
        lambda **kwargs: "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/43",
    )

    comments: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        worker_tasks,
        "post_issue_comment",
        lambda repo, pr_num, body: comments.append((repo, pr_num, body)),
    )

    statuses: list[str] = []
    monkeypatch.setattr(
        worker_tasks,
        "post_commit_status",
        lambda repo, sha, *, state, description: statuses.append(state),
    )

    def _capture_completion(job_id, record, *, model, pr_url=None):
        recorded["job_id"] = job_id
        recorded["model"] = model
        recorded["pr_url"] = pr_url

    monkeypatch.setattr(worker_tasks, "record_job_completion", _capture_completion)

    result = worker_tasks.execute_repair_job("job-pr-1")
    assert result["outcome"] == "PASS"
    assert result["pr_url"] == "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/43"
    assert recorded["pr_url"] == "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/43"
    assert statuses == ["pending", "success"]
    assert len(comments) == 1 and "pull/43" in comments[0][2]


def test_execute_repair_job_records_pr_error_without_failing_job(monkeypatch) -> None:
    monkeypatch.setenv("AUTO_OPEN_PR", "1")
    monkeypatch.setenv("GITHUB_REPORT_STATUS", "0")

    monkeypatch.setattr(
        worker_tasks,
        "mark_job_running",
        lambda job_id: {
            "job_id": job_id,
            "repo_full_name": "mathewgomas/autogpt-repair-sandbox",
            "head_sha": "abc1234",
            "base_branch": "main",
            "pr_number": None,
        },
    )

    fake_record = SimpleNamespace(
        job_id="job-pr-2",
        outcome="PASS",
        invalid=False,
        diff_sha256="deadbeef12345678",
        telemetry={},
    )
    monkeypatch.setattr(worker_tasks, "run_repair", lambda req: fake_record)

    def _boom(**kwargs):
        raise RuntimeError("git push rejected")

    monkeypatch.setattr(worker_tasks, "apply_patch_and_open_pr", _boom)
    monkeypatch.setattr(worker_tasks, "record_job_completion", lambda *a, **kw: None)

    result = worker_tasks.execute_repair_job("job-pr-2")
    assert result["outcome"] == "PASS"
    assert result["pr_url"] is None
    assert "RuntimeError: git push rejected" in fake_record.telemetry["pr_creation_error"]


def test_apply_patch_and_open_pr_reuses_existing_pr_on_422(tmp_path, monkeypatch) -> None:
    import subprocess
    import service.github_client.app_auth as app_auth_mod

    monkeypatch.setenv("GITHUB_TOKEN", "ghs_test_token")
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)

    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", str(remote), str(seed)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=seed, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=seed, check=True)
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "branch", "-M", "main"], cwd=seed, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=seed, check=True, capture_output=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed, text=True).strip()

    patch = tmp_path / "fix.patch"
    patch.write_text("--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n", encoding="utf-8")

    record = SimpleNamespace(
        job_id="retry-1",
        outcome="PASS",
        patch_file=str(patch),
        diff_sha256="abc123def456",
        head_sha=head_sha,
        config_sha256="cfg123",
        trajectory_hash="traj123",
        failure_report={"failure_signature_hash": "sig123", "runner": "pytest"},
        telemetry={"post_test_exit_code": 0, "post_test_elapsed_s": 0.2},
    )

    def _mock_transport(method, url, headers, payload):
        if method == "POST" and url.endswith("/pulls"):
            return 422, {"message": "Validation Failed"}
        if method == "GET" and "/pulls?" in url:
            return 200, [{"html_url": "https://github.com/org/repo/pull/99"}]
        raise AssertionError(f"Unexpected call: {method} {url}")

    monkeypatch.setattr(app_auth_mod, "_resolve_git_remote", lambda *a, **kw: str(remote))
    url = app_auth_mod.apply_patch_and_open_pr(
        repo_full_name="org/repo",
        base_branch="main",
        head_sha=head_sha,
        record=record,
        transport=_mock_transport,
    )
    assert url == "https://github.com/org/repo/pull/99"


def _init_bare_repo_with_patch(tmp_path):
    import subprocess

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)

    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", str(remote), str(seed)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=seed, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=seed, check=True)
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "branch", "-M", "main"], cwd=seed, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=seed, check=True, capture_output=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed, text=True).strip()

    patch = tmp_path / "fix.patch"
    patch.write_text("--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n", encoding="utf-8")
    return remote, head_sha, patch


def test_apply_patch_reuses_open_pr_for_signature(tmp_path, monkeypatch) -> None:
    import subprocess
    import service.github_client.app_auth as app_auth_mod

    monkeypatch.setenv("GITHUB_TOKEN", "ghs_test_token")
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    remote, head_sha, patch = _init_bare_repo_with_patch(tmp_path)

    record = SimpleNamespace(
        job_id="retry-open-1",
        outcome="PASS",
        patch_file=str(patch),
        diff_sha256="abc123def456",
        head_sha=head_sha,
        config_sha256="cfg123",
        trajectory_hash="traj123",
        failure_report={"failure_signature_hash": "sig123", "runner": "pytest"},
        telemetry={"post_test_exit_code": 0, "post_test_elapsed_s": 0.2},
    )

    calls: list[tuple[str, str]] = []

    def _mock_transport(method, url, headers, payload):
        calls.append((method, url))
        if method == "GET" and url.endswith("/repos/org/repo/pulls/17"):
            return 200, {
                "state": "open",
                "html_url": "https://github.com/org/repo/pull/17",
                "head": {"ref": "fix/repair-original-1"},
            }
        raise AssertionError(f"Unexpected call: {method} {url}")

    monkeypatch.setattr(app_auth_mod, "_resolve_git_remote", lambda *a, **kw: str(remote))
    url = app_auth_mod.apply_patch_and_open_pr(
        repo_full_name="org/repo",
        base_branch="main",
        head_sha=head_sha,
        record=record,
        existing_pr_url="https://github.com/org/repo/pull/17",
        transport=_mock_transport,
    )
    assert url == "https://github.com/org/repo/pull/17"
    assert calls == [("GET", "https://api.github.com/repos/org/repo/pulls/17")]
    heads = subprocess.check_output(["git", "show-ref", "--heads"], cwd=remote, text=True)
    assert "refs/heads/fix/repair-original-1" in heads
    assert "refs/heads/fix/repair-retry-open-1" not in heads


def test_apply_patch_opens_new_pr_when_existing_pr_closed(tmp_path, monkeypatch) -> None:
    import service.github_client.app_auth as app_auth_mod

    monkeypatch.setenv("GITHUB_TOKEN", "ghs_test_token")
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    remote, head_sha, patch = _init_bare_repo_with_patch(tmp_path)

    record = SimpleNamespace(
        job_id="retry-closed-1",
        outcome="PASS",
        patch_file=str(patch),
        diff_sha256="abc123def456",
        head_sha=head_sha,
        config_sha256="cfg123",
        trajectory_hash="traj123",
        failure_report={"failure_signature_hash": "sig123", "runner": "pytest"},
        telemetry={"post_test_exit_code": 0, "post_test_elapsed_s": 0.2},
    )

    def _mock_transport(method, url, headers, payload):
        if method == "GET" and url.endswith("/repos/org/repo/pulls/17"):
            return 200, {
                "state": "closed",
                "html_url": "https://github.com/org/repo/pull/17",
                "head": {"ref": "fix/repair-original-1"},
            }
        if method == "POST" and url.endswith("/repos/org/repo/pulls"):
            assert payload["head"] == "fix/repair-retry-closed-1"
            return 201, {"html_url": "https://github.com/org/repo/pull/18"}
        raise AssertionError(f"Unexpected call: {method} {url}")

    monkeypatch.setattr(app_auth_mod, "_resolve_git_remote", lambda *a, **kw: str(remote))
    url = app_auth_mod.apply_patch_and_open_pr(
        repo_full_name="org/repo",
        base_branch="main",
        head_sha=head_sha,
        record=record,
        existing_pr_url="https://github.com/org/repo/pull/17",
        transport=_mock_transport,
    )
    assert url == "https://github.com/org/repo/pull/18"


def test_execute_repair_job_forwards_existing_pr_url_for_signature(monkeypatch) -> None:
    monkeypatch.setenv("AUTO_OPEN_PR", "1")
    monkeypatch.setenv("GITHUB_REPORT_STATUS", "0")

    monkeypatch.setattr(
        worker_tasks,
        "mark_job_running",
        lambda job_id: {
            "job_id": job_id,
            "repo_full_name": "mathewgomas/autogpt-repair-sandbox",
            "head_sha": "abc1234",
            "base_branch": "main",
            "pr_number": None,
        },
    )

    fake_record = SimpleNamespace(
        job_id="job-dedup-2",
        outcome="PASS",
        invalid=False,
        diff_sha256="deadbeef12345678",
        failure_report={"failure_signature_hash": "sig_match_99"},
        telemetry={},
    )
    monkeypatch.setattr(worker_tasks, "run_repair", lambda req: fake_record)

    seen_lookup: list[tuple[str, str]] = []
    monkeypatch.setattr(
        worker_tasks,
        "find_latest_pr_for_signature",
        lambda repo, sig: (
            seen_lookup.append((repo, sig))
            or "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/5"
        ),
    )

    forwarded: dict[str, object] = {}

    def _capture_apply(**kwargs):
        forwarded.update(kwargs)
        return "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/5"

    monkeypatch.setattr(worker_tasks, "apply_patch_and_open_pr", _capture_apply)
    monkeypatch.setattr(worker_tasks, "record_job_completion", lambda *a, **kw: None)

    result = worker_tasks.execute_repair_job("job-dedup-2")
    assert seen_lookup == [("mathewgomas/autogpt-repair-sandbox", "sig_match_99")]
    assert forwarded["existing_pr_url"] == "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/5"
    assert result["pr_url"] == "https://github.com/mathewgomas/autogpt-repair-sandbox/pull/5"
