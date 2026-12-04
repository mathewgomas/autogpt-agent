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
