"""Tests for the M8.2 ablation runner and analysis pipeline."""
import json
from pathlib import Path

from tools.analyze_m8_ablation import analyze_directory, format_table
from tools.run_m8_ablation import build_run_record, extract_turn_metrics


def test_extract_turn_metrics_finds_first_edit_and_pytest():
    stdout = (
        "── Turn 1/30 Reasoning & Planning... ──\n"
        "Action: read_file(limiter.py)\n"
        "── Turn 4/30 Reasoning & Planning... ──\n"
        "Action: edit_file(storage.py)\n"
        "── Turn 6/30 Reasoning & Planning... ──\n"
        "Action: run_command(pytest -q)\n"
    )
    metrics = extract_turn_metrics(stdout)
    assert metrics == {
        "first_mutating_action_turn": 4,
        "first_pytest_turn": 6,
    }


def test_analyze_directory_aggregates_rates_and_prefers_valid_retry(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    arm = {
        "name": "guidance_only",
        "enable_state_model_template": True,
        "enable_call_signature_guard": False,
    }

    # Invalid primary on seed 1 + valid retry1 on seed 1
    rec_primary = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="primary",
        raw_summary={
            "invalid": True,
            "result": {
                "outcome": "INVALID",
                "oracle_passed": False,
                "post_test_passed": False,
                "elapsed_s": 12.0,
                "invalid_reasons": ["missing_marker"],
            },
        },
        stdout_text="",
    )
    rec_retry = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="retry1",
        raw_summary={
            "invalid": False,
            "result": {
                "outcome": "PASS",
                "oracle_passed": True,
                "post_test_passed": True,
                "post_tests_passed_count": 4,
                "elapsed_s": 300.0,
                "marker_ok": True,
                "marker_count": 6,
                "marker_before_first_action": True,
                "trajectory_hash": "078b0c9f",
            },
        },
        stdout_text="── Turn 3/30 ──\nAction: edit_file(storage.py)\n── Turn 5/30 ──\nAction: run_command(pytest)\n",
    )
    rec_s3 = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=3,
        arm=arm,
        attempt_label="primary",
        raw_summary={
            "invalid": False,
            "result": {
                "outcome": "PASS",
                "oracle_passed": True,
                "post_test_passed": True,
                "post_tests_passed_count": 4,
                "elapsed_s": 400.0,
                "marker_ok": True,
                "marker_count": 8,
                "marker_before_first_action": True,
                "trajectory_hash": "f9d3538e",
            },
        },
        stdout_text="── Turn 5/30 ──\nAction: edit_file(storage.py)\n── Turn 7/30 ──\nAction: run_command(pytest)\n",
    )

    for r in (rec_primary, rec_retry, rec_s3):
        (runs_dir / f"{r['run_id']}.json").write_text(json.dumps(r), encoding="utf-8")

    summary = analyze_directory(runs_dir)
    arm_data = summary["arms"]["guidance_only"]
    primary = arm_data["primary"]
    retry = arm_data["retry"]
    all_attempts = arm_data["all_attempts"]

    assert primary["attempts"] == 2
    assert primary["valid_runs"] == 1
    assert primary["oracle_passes"] == 1
    assert primary["oracle_pass_rate_total"] == 0.5
    assert primary["oracle_pass_rate_valid"] == 1.0
    assert primary["invalid_rate"] == 0.5
    assert primary["mean_runtime_all_s"] == 206.0
    assert primary["mean_runtime_valid_s"] == 400.0

    assert retry["attempts"] == 1
    assert retry["valid_runs"] == 1
    assert retry["oracle_passes"] == 1
    assert retry["oracle_pass_rate_total"] == 1.0

    assert all_attempts["attempts"] == 3
    assert all_attempts["valid_runs"] == 2
    assert all_attempts["oracle_passes"] == 2
    assert all_attempts["invalid_rate"] == 0.333
    assert all_attempts["mean_runtime_valid_s"] == 350.0
    assert all_attempts["mean_first_mutating_turn"] == 4.0
    assert all_attempts["mean_first_pytest_turn"] == 6.0

    table = format_table(summary)
    assert "guidance_only" in table
    assert "primary" in table
    assert "retry" in table
    assert "100.0" in table


def test_provider_exception_handler_does_not_trigger_edit_guard_fallback():
    """Ensure APITimeoutError/APIError in agent.py retries without entering Edit Guard Fallback."""
    agent_src = Path("agent.py").read_text(encoding="utf-8")
    marker = "except (APITimeoutError, APIConnectionError, APIError) as exc:"
    idx = agent_src.index(marker)
    handler_slice = agent_src[idx : idx + 600]
    assert "Edit Guard Fallback" not in handler_slice
    assert "rewrite_requested = True" not in handler_slice
