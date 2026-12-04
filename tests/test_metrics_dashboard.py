from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from service.api.main import app


def test_memory_by_signature_endpoint() -> None:
    client = TestClient(app)
    with patch(
        "service.api.main.list_repair_memory",
        return_value=[{"id": 1, "failure_signature_hash": "079ed7b94c207862"}],
    ) as mock_list:
        resp = client.get("/memory/079ed7b94c207862")
        assert resp.status_code == 200
        assert resp.json() == {
            "failure_signature_hash": "079ed7b94c207862",
            "count": 1,
            "entries": [{"id": 1, "failure_signature_hash": "079ed7b94c207862"}],
        }
        mock_list.assert_called_once_with(failure_signature_hash="079ed7b94c207862", limit=20)


def test_metrics_and_dashboard_endpoints() -> None:
    client = TestClient(app)
    with (
        patch(
            "service.api.main.get_metrics_summary",
            return_value={
                "jobs_total": 5,
                "pass": 1,
                "fail": 0,
                "provider_error": 3,
                "timeout": 0,
                "invalid_env": 0,
                "running": 0,
                "queued": 1,
                "memory_entries": 1,
                "raw_pass_rate": 0.2,
                "valid_pass_rate": 1.0,
            },
        ),
        patch(
            "service.api.main.get_metrics_failures",
            return_value={"counts": {"AssertionError": 1}, "breakdown": [{"error_type": "AssertionError", "total": 1, "pass": 1}]},
        ),
        patch(
            "service.api.main.get_metrics_models",
            return_value={"models": [{"model": "qwen2.5-coder:1.5b", "provider": "ollama", "attempts": 1, "passes": 1, "invalid_runs": 0, "tokens": 2547, "avg_elapsed_s": 110.98}]},
        ),
        patch(
            "service.api.main.get_metrics_latency",
            return_value={"finished_count": 4, "p50_s": 6.48, "p95_s": 95.3, "p99_s": 107.8, "pass_p50_s": 111.06},
        ),
    ):
        assert client.get("/metrics/summary").json()["valid_pass_rate"] == 1.0
        assert client.get("/metrics/failures").json()["counts"] == {"AssertionError": 1}
        assert client.get("/metrics/models").json()["models"][0]["tokens"] == 2547
        assert client.get("/metrics/latency").json()["finished_count"] == 4

        dash = client.get("/dashboard")
        assert dash.status_code == 200
        assert "AutoGPT GitHub Repair" in dash.text


def test_metrics_memory_separates_enabled_vs_retrieved(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import service.api.main as api_main

    sample_payload = {
        "memory_enabled_runs": 10,
        "memory_hit_runs": 3,
        "memory_hit_rate": 0.3,
        "retrieval_cohorts": [
            {"cohort": "memory_disabled", "valid_runs": 10, "passes": 5, "pass_rate": 0.5, "avg_llm_calls": 5.0, "avg_total_tokens": 10000.0, "avg_elapsed_s": 90.0},
            {"cohort": "memory_enabled_no_hit", "valid_runs": 7, "passes": 3, "pass_rate": 0.4286, "avg_llm_calls": 6.0, "avg_total_tokens": 12000.0, "avg_elapsed_s": 110.0},
            {"cohort": "memory_retrieved", "valid_runs": 3, "passes": 3, "pass_rate": 1.0, "avg_llm_calls": 2.0, "avg_total_tokens": 3500.0, "avg_elapsed_s": 28.0},
        ],
        "cohorts": [
            {"cohort": "memory_assisted", "valid_runs": 3, "passes": 3, "avg_llm_calls": 2.0, "avg_total_tokens": 3500.0, "avg_elapsed_s": 28.0},
            {"cohort": "unassisted", "valid_runs": 17, "passes": 8, "avg_llm_calls": 5.4, "avg_total_tokens": 10800.0, "avg_elapsed_s": 98.0},
        ],
    }
    monkeypatch.setattr(api_main, "get_metrics_memory", lambda: sample_payload)

    client = TestClient(api_main.app)
    resp = client.get("/metrics/memory")
    assert resp.status_code == 200
    body = resp.json()
    assert body["memory_enabled_runs"] == 10
    assert body["memory_hit_runs"] == 3
    assert body["memory_hit_rate"] == 0.3
    assert [c["cohort"] for c in body["retrieval_cohorts"]] == [
        "memory_disabled",
        "memory_enabled_no_hit",
        "memory_retrieved",
    ]
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "memory-cohorts-table" in dash.text
