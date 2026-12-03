from __future__ import annotations

import json

import hashlib
import hmac
import importlib.util
import sys
import types
from pathlib import Path

from tools.run_github_repair import RepairRunRecord


def _load_module_with_stubs(module_name: str, file_path: Path):
    """Load service modules cleanly even when optional runtime deps (fastapi/celery/psycopg) are absent."""
    stubs_added: list[str] = []

    if importlib.util.find_spec("psycopg") is None and "psycopg" not in sys.modules:
        psycopg_stub = types.ModuleType("psycopg")
        rows_stub = types.ModuleType("psycopg.rows")
        rows_stub.dict_row = object()
        psycopg_stub.rows = rows_stub
        sys.modules["psycopg"] = psycopg_stub
        sys.modules["psycopg.rows"] = rows_stub
        stubs_added.extend(["psycopg", "psycopg.rows"])

    if importlib.util.find_spec("celery") is None and "celery" not in sys.modules:
        celery_stub = types.ModuleType("celery")

        class _DummyCelery:
            def __init__(self, *args, **kwargs):
                self.conf = {}

            def task(self, *args, **kwargs):
                def _decorator(fn):
                    fn.delay = lambda *a, **kw: None
                    return fn

                return _decorator

        celery_stub.Celery = _DummyCelery
        sys.modules["celery"] = celery_stub
        stubs_added.append("celery")

    if importlib.util.find_spec("fastapi") is None and "fastapi" not in sys.modules:
        fastapi_stub = types.ModuleType("fastapi")

        class _DummyRouter:
            def __init__(self, *args, **kwargs):
                pass

            def post(self, *args, **kwargs):
                return lambda fn: fn

        class _DummyHTTPException(Exception):
            def __init__(self, status_code: int, detail: str):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        fastapi_stub.APIRouter = _DummyRouter
        fastapi_stub.Header = lambda default=None: default
        fastapi_stub.HTTPException = _DummyHTTPException
        fastapi_stub.Request = object
        sys.modules["fastapi"] = fastapi_stub
        stubs_added.append("fastapi")

    try:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in stubs_added:
            sys.modules.pop(name, None)


def test_verify_github_signature_valid_and_invalid() -> None:
    webhooks_mod = _load_module_with_stubs(
        "service.api.webhooks", Path("service/api/webhooks.py")
    )
    secret = "super-secret-webhook-key"
    body = b'{"action":"completed","workflow_run":{"conclusion":"failure"}}'
    digest = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()

    assert webhooks_mod.verify_github_signature(secret, body, digest) is True
    assert webhooks_mod.verify_github_signature(secret, body, "sha256=deadbeef") is False
    assert webhooks_mod.verify_github_signature(secret, body, "md5=" + digest[7:]) is False
    assert webhooks_mod.verify_github_signature(secret, body, None) is False
    assert webhooks_mod.verify_github_signature(secret, body + b" ", digest) is False


def test_build_pr_body_embeds_m8_provenance_table() -> None:
    app_auth_mod = _load_module_with_stubs(
        "service.github_client.app_auth", Path("service/github_client/app_auth.py")
    )
    record = RepairRunRecord(
        job_id="gh-25f21a65db-309c6bd1",
        repo="mathewgomas/demo-repo",
        pr_number=14,
        head_sha="25f21a65db4163eeb6f2d06aa261c9cae66f2a42",
        outcome="PASS",
        invalid=False,
        utc_started_at="2026-12-03T09:10:33+00:00",
        utc_finished_at="2026-12-03T09:11:21+00:00",
        elapsed_s=48.431,
        config_sha256="309c6bd1b7ff5055ec929edd7ad8e940849f8656a9f590be2cf9c8a9a6570eff",
        diff_sha256="96fb3d6026f825c3550f5531b919a5c2c5d5f637b4b1006ade848c30d5428c0c",
        trajectory_hash="1d50a52ea7c0c6f5",
        failure_report={
            "runner": "pytest",
            "failing_nodes": ["test_calculator.py::test_add"],
            "failure_signature_hash": "079ed7b94c207862",
        },
        telemetry={
            "post_test_exit_code": 0,
            "post_test_elapsed_s": 0.335,
            "llm_calls": 2,
            "total_tokens": 2558,
        },
    )

    body = app_auth_mod.build_pr_body(record)
    assert "### Autonomous Repair (`gh-25f21a65db-309c6bd1`)" in body
    assert "`25f21a65db4163eeb6f2d06aa261c9cae66f2a42`" in body
    assert "`079ed7b94c207862` (`pytest`)" in body
    assert "`test_calculator.py::test_add`" in body
    assert "`309c6bd1b7ff5055ec929edd7ad8e940849f8656a9f590be2cf9c8a9a6570eff`" in body
    assert "`96fb3d6026f825c3550f5531b919a5c2c5d5f637b4b1006ade848c30d5428c0c`" in body
    assert "`1d50a52ea7c0c6f5`" in body
    assert "`2` calls / `2558` tokens" in body


def test_fastapi_webhook_and_jobs_endpoints(monkeypatch) -> None:
    import pytest

    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from service.api import main as main_mod
    from service.api import webhooks as webhooks_mod

    secret = "test-webhook-secret"
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", secret)

    store: dict[str, dict] = {}
    dispatched: list[str] = []

    def fake_enqueue_job(**kwargs):
        key = (kwargs["repo_full_name"], kwargs["head_sha"], kwargs.get("workflow_run_id"))
        for row in store.values():
            if (row["repo_full_name"], row["head_sha"], row.get("workflow_run_id")) == key:
                return row, False
        row = {
            "job_id": kwargs["job_id"],
            "repo_full_name": kwargs["repo_full_name"],
            "pr_number": kwargs.get("pr_number"),
            "head_sha": kwargs["head_sha"],
            "base_branch": kwargs.get("base_branch", "main"),
            "workflow_run_id": kwargs.get("workflow_run_id"),
            "trigger_event": kwargs["trigger_event"],
            "status": "QUEUED",
            "invalid": False,
        }
        store[row["job_id"]] = row
        return row, True

    monkeypatch.setattr(webhooks_mod, "enqueue_job", fake_enqueue_job)
    monkeypatch.setattr(webhooks_mod.execute_repair_job, "delay", lambda jid: dispatched.append(jid))
    monkeypatch.setattr(main_mod, "get_job_with_telemetry", lambda jid: store.get(jid))

    client = TestClient(main_mod.app)

    # 1. Healthcheck
    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    payload_obj = {
        "action": "completed",
        "repository": {"full_name": "mathewgomas/autogpt-agent"},
        "workflow_run": {
            "id": 987654321,
            "head_sha": "25f21a65db4163eeb6f2d06aa261c9cae66f2a42",
            "head_branch": "milestone-v4",
            "conclusion": "failure",
            "pull_requests": [{"number": 4}],
        },
    }
    raw_body = json.dumps(payload_obj).encode("utf-8")
    valid_sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    # 2. Invalid signature rejected with 401
    r_bad = client.post(
        "/webhooks/github",
        content=raw_body,
        headers={"X-GitHub-Event": "workflow_run", "X-Hub-Signature-256": "sha256=bad"},
    )
    assert r_bad.status_code == 401
    assert dispatched == []

    # 3. Valid workflow_run.failure accepted and queued once
    r_ok = client.post(
        "/webhooks/github",
        content=raw_body,
        headers={"X-GitHub-Event": "workflow_run", "X-Hub-Signature-256": valid_sig},
    )
    assert r_ok.status_code == 200
    body_1 = r_ok.json()
    assert body_1["accepted"] is True
    assert body_1["created"] is True
    job_id = body_1["job_id"]
    assert dispatched == [job_id]

    # 4. Duplicate delivery is idempotent (created=False, not re-dispatched)
    r_dup = client.post(
        "/webhooks/github",
        content=raw_body,
        headers={"X-GitHub-Event": "workflow_run", "X-Hub-Signature-256": valid_sig},
    )
    assert r_dup.status_code == 200
    assert r_dup.json() == {"accepted": True, "created": False, "job_id": job_id}
    assert dispatched == [job_id]

    # 5. GET /jobs/{job_id} returns persisted job state
    r_job = client.get(f"/jobs/{job_id}")
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "QUEUED"
    assert r_job.json()["pr_number"] == 4
    assert client.get("/jobs/nonexistent").status_code == 404
