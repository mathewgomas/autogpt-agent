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
