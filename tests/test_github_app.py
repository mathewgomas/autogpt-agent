from __future__ import annotations

import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from service.github_client.app_auth import (
    GitHubAPIError,
    build_app_jwt,
    clear_token_cache,
    create_pull_request,
    get_installation_id,
    get_installation_token,
    get_pull_request_head_sha,
    load_private_key_pem,
    post_commit_status,
    post_issue_comment,
)


@pytest.fixture(scope="module")
def rsa_keypair() -> tuple[str, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return priv_pem, pub_pem


@pytest.fixture(autouse=True)
def _reset_cache_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_token_cache()
    for var in (
        "GITHUB_APP_ID",
        "GITHUB_APP_PRIVATE_KEY",
        "GITHUB_APP_PRIVATE_KEY_PATH",
        "GITHUB_APP_INSTALLATION_ID",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)


def test_build_app_jwt_claims_and_signature(rsa_keypair: tuple[str, str]) -> None:
    priv_pem, pub_pem = rsa_keypair
    token = build_app_jwt("12345", priv_pem, now=1_700_000_000, ttl_seconds=540)
    decoded = jwt.decode(token, pub_pem, algorithms=["RS256"], options={"verify_exp": False})
    assert decoded["iss"] == "12345"
    assert decoded["iat"] == 1_700_000_000 - 60
    assert decoded["exp"] == 1_700_000_000 + 540


def test_build_app_jwt_rejects_missing_app_id(rsa_keypair: tuple[str, str]) -> None:
    priv_pem, _ = rsa_keypair
    with pytest.raises(ValueError, match="GITHUB_APP_ID"):
        build_app_jwt("", priv_pem)


def test_build_app_jwt_rejects_empty_key() -> None:
    with pytest.raises(ValueError, match="private key"):
        build_app_jwt("12345", "")


def test_build_app_jwt_rejects_invalid_ttl(rsa_keypair: tuple[str, str]) -> None:
    priv_pem, _ = rsa_keypair
    with pytest.raises(ValueError, match="ttl_seconds"):
        build_app_jwt("12345", priv_pem, ttl_seconds=601)


def test_load_private_key_pem_unescapes_newlines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", "LINE1\\nLINE2\\nLINE3")
    assert load_private_key_pem() == "LINE1\nLINE2\nLINE3"


def test_load_private_key_pem_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    key_file = tmp_path / "app.pem"
    key_file.write_text("FILE_PEM_CONTENT\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(key_file))
    assert load_private_key_pem() == "FILE_PEM_CONTENT"


def test_get_installation_token_pat_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_fallback_pat_123")
    assert get_installation_token("mathewgomas/autogpt-agent") == "ghp_fallback_pat_123"


def test_get_installation_token_raises_without_credentials() -> None:
    with pytest.raises(RuntimeError, match="GitHub credentials not configured"):
        get_installation_token("mathewgomas/autogpt-agent")


def test_get_installation_token_exchanges_and_caches(
    monkeypatch: pytest.MonkeyPatch, rsa_keypair: tuple[str, str]
) -> None:
    priv_pem, _ = rsa_keypair
    monkeypatch.setenv("GITHUB_APP_ID", "998877")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", priv_pem)

    calls: list[tuple[str, str]] = []

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        calls.append((method, url))
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("/repos/mathewgomas/autogpt-agent/installation"):
            return 200, {"id": 4242}
        if url.endswith("/app/installations/4242/access_tokens"):
            return 201, {"token": "ghs_install_tok_abc", "expires_at": "2099-01-01T00:00:00Z"}
        raise AssertionError(f"Unexpected URL: {url}")

    tok1 = get_installation_token("mathewgomas/autogpt-agent", now=1_700_000_000, transport=fake_transport)
    tok2 = get_installation_token("mathewgomas/autogpt-agent", now=1_700_000_120, transport=fake_transport)
    assert tok1 == "ghs_install_tok_abc"
    assert tok2 == "ghs_install_tok_abc"
    assert len(calls) == 2  # Cached on second call


def test_get_installation_token_refreshes_when_near_expiry(
    monkeypatch: pytest.MonkeyPatch, rsa_keypair: tuple[str, str]
) -> None:
    priv_pem, _ = rsa_keypair
    monkeypatch.setenv("GITHUB_APP_ID", "998877")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", priv_pem)
    monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "777")

    counter = {"n": 0}

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        counter["n"] += 1
        return 201, {
            "token": f"ghs_tok_{counter['n']}",
            "expires_at": "2023-11-14T22:14:20Z",  # 1700000060 epoch
        }

    t1 = get_installation_token("mathewgomas/autogpt-agent", now=1_700_000_000, transport=fake_transport)
    # Within 60s expiry window -> triggers refresh
    t2 = get_installation_token("mathewgomas/autogpt-agent", now=1_700_000_010, transport=fake_transport)
    assert t1 == "ghs_tok_1"
    assert t2 == "ghs_tok_2"
    assert counter["n"] == 2


def test_get_installation_id_raises_on_404() -> None:
    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        return 404, {"message": "Not Found"}

    with pytest.raises(GitHubAPIError) as exc_info:
        get_installation_id("mathewgomas/missing", app_jwt="jwt", transport=fake_transport)
    assert exc_info.value.status_code == 404


def test_post_commit_status_sends_expected_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    captured: dict[str, Any] = {}

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        captured["method"] = method
        captured["url"] = url
        captured["body"] = body
        return 201, {"id": 1, "state": "success"}

    res = post_commit_status(
        "mathewgomas/autogpt-agent",
        "abc1234",
        state="success",
        description="Verified repair patch passes pytest",
        target_url="https://ci.local/jobs/1",
        transport=fake_transport,
    )
    assert res["state"] == "success"
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/repos/mathewgomas/autogpt-agent/statuses/abc1234")
    assert captured["body"]["target_url"] == "https://ci.local/jobs/1"


def test_post_commit_status_rejects_invalid_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    with pytest.raises(ValueError, match="Invalid commit status state"):
        post_commit_status("mathewgomas/autogpt-agent", "abc1234", state="unknown")


def test_post_issue_comment_posts_markdown_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    captured: dict[str, Any] = {}

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        captured["url"] = url
        captured["body"] = body
        return 201, {"id": 55, "html_url": "https://github.com/mathewgomas/autogpt-agent/pull/12#issuecomment-55"}

    res = post_issue_comment("mathewgomas/autogpt-agent", 12, "Repair completed.", transport=fake_transport)
    assert res["id"] == 55
    assert captured["url"].endswith("/repos/mathewgomas/autogpt-agent/issues/12/comments")
    assert captured["body"] == {"body": "Repair completed."}


def test_get_pull_request_head_sha_extracts_head_and_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        assert url.endswith("/repos/mathewgomas/autogpt-agent/pulls/19")
        return 200, {"head": {"sha": "deadbeef123456"}, "base": {"ref": "milestone-v4"}}

    info = get_pull_request_head_sha("mathewgomas/autogpt-agent", 19, transport=fake_transport)
    assert info == {"head_sha": "deadbeef123456", "base_branch": "milestone-v4"}


def test_get_pull_request_head_sha_raises_when_missing_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        return 200, {"head": {}, "base": {"ref": "main"}}

    with pytest.raises(GitHubAPIError, match="missing head.sha"):
        get_pull_request_head_sha("mathewgomas/autogpt-agent", 19, transport=fake_transport)


def test_create_pull_request_submits_branch_and_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    captured: dict[str, Any] = {}

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        captured["method"] = method
        captured["url"] = url
        captured["body"] = body
        return 201, {"number": 42, "html_url": "https://github.com/mathewgomas/autogpt-agent/pull/42"}

    pr = create_pull_request(
        "mathewgomas/autogpt-agent",
        title="fix: repair failing test_add",
        head="fix/repair-gh-2fd4380c",
        base="main",
        body="## Failure Signature\n`079ed7b94c207862`",
        transport=fake_transport,
    )
    assert pr["number"] == 42
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/repos/mathewgomas/autogpt-agent/pulls")
    assert captured["body"]["head"] == "fix/repair-gh-2fd4380c"
    assert captured["body"]["draft"] is False
