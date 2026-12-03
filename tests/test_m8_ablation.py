"""Tests for the M8.2 ablation runner and analysis pipeline."""
import json
import sys
from pathlib import Path

import pytest

from tools.analyze_m8_ablation import analyze_directory, format_table, select_effective_seed_runs
from tools.run_m8_ablation import (
    build_run_record,
    capture_ambient_env,
    extract_effective_config,
    extract_turn_metrics,
    record_post_execution_snapshot,
    resolve_arm_ablation_env,
    run_pre_execution_checkpoint,
    verify_triplet_config_parity,
    write_new_json_exclusive,
)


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


def test_extract_effective_config_and_verify_triplet_parity(tmp_path: Path):
    """effective_config captures env/run.json flags and verify_triplet_config_parity catches drift."""
    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "guidance_only", "enable_state_model_template": True, "enable_call_signature_guard": False},
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
    ]

    recs = []
    for arm in arms:
        env = {
            "ENABLE_STATE_MODEL_TEMPLATE": "1" if arm["enable_state_model_template"] else "0",
            "ENABLE_CALL_SIGNATURE_GUARD": "1" if arm["enable_call_signature_guard"] else "0",
            "ENABLE_CASE_FIX_TEMPLATE": "0",
            "ENABLE_REPAIR_PLAN": "0",
        }
        diagnostics_dir = tmp_path / arm["name"]
        diagnostics_dir.mkdir()
        (diagnostics_dir / "run.json").write_text(
            json.dumps(
                {
                    "config": {
                        "ENABLE_STATE_MODEL_TEMPLATE": env["ENABLE_STATE_MODEL_TEMPLATE"],
                        "ENABLE_CALL_SIGNATURE_GUARD": env["ENABLE_CALL_SIGNATURE_GUARD"],
                        "ENABLE_CASE_FIX_TEMPLATE": "0",
                        "ENABLE_REPAIR_PLAN": "0",
                        "BENCHMARK_MODEL": "glm-4.7-flash",
                    }
                }
            ),
            encoding="utf-8",
        )
        raw_summary = {
            "diagnostics_dir": str(diagnostics_dir),
            "invalid": False,
            "result": {"outcome": "FAIL", "elapsed_s": 100.0},
        }
        recs.append(
            build_run_record(
                experiment="m8_2_ablation",
                model="glm-4.7-flash",
                benchmark="unlocalized_stateful",
                seed=2,
                arm=arm,
                attempt_label="primary",
                raw_summary=raw_summary,
                stdout_text="",
                env_overrides=env,
            )
        )
        assert set(
            (
                "ENABLE_STATE_MODEL_TEMPLATE",
                "ENABLE_CALL_SIGNATURE_GUARD",
                "ENABLE_CASE_FIX_TEMPLATE",
                "ENABLE_REPAIR_PLAN",
                "BENCHMARK_MODEL",
            )
        ).issubset(recs[-1]["effective_config"])
        assert recs[-1]["effective_config"] == extract_effective_config(raw_summary, env)

    # Matching non-ablation flags + expected ablation flags passes cleanly
    verify_triplet_config_parity(recs, arms)

    # Drift in non-ablation flag raises RuntimeError
    recs[2]["effective_config"]["ENABLE_REPAIR_PLAN"] = "1"
    with pytest.raises(RuntimeError, match="Non-ablation config drift"):
        verify_triplet_config_parity(recs, arms)


def test_extract_effective_config_precedence(tmp_path: Path):
    """Diagnostics run.json has highest precedence, followed by result, summary, and environment fallback."""
    diagnostics_dir = tmp_path / "diagnostics"
    diagnostics_dir.mkdir()
    (diagnostics_dir / "run.json").write_text(
        json.dumps(
            {
                "config": {
                    "ENABLE_STATE_MODEL_TEMPLATE": "run_json_template",
                    "ENABLE_CALL_SIGNATURE_GUARD": "run_json_guard",
                    "ENABLE_CASE_FIX_TEMPLATE": "run_json_case_fix",
                    "ENABLE_REPAIR_PLAN": "run_json_repair_plan",
                }
            }
        ),
        encoding="utf-8",
    )
    raw_summary = {
        "diagnostics_dir": str(diagnostics_dir),
        "config": {
            "ENABLE_STATE_MODEL_TEMPLATE": "raw_template",
            "ENABLE_CALL_SIGNATURE_GUARD": "raw_guard",
            "ENABLE_CASE_FIX_TEMPLATE": "raw_case_fix",
        },
        "result": {
            "_diagnostics_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "_diagnostics_template",
                "ENABLE_CALL_SIGNATURE_GUARD": "_diagnostics_guard",
                "ENABLE_CASE_FIX_TEMPLATE": "_diagnostics_case_fix",
            },
            "config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "result_template",
                "ENABLE_CALL_SIGNATURE_GUARD": "result_guard",
                "ENABLE_CASE_FIX_TEMPLATE": "result_case_fix",
                "ENABLE_REPAIR_PLAN": "result_repair_plan",
            },
        },
    }
    env_overrides = {
        "ENABLE_STATE_MODEL_TEMPLATE": "env_template",
        "ENABLE_CALL_SIGNATURE_GUARD": "env_guard",
        "ENABLE_CASE_FIX_TEMPLATE": "env_case_fix",
        "ENABLE_REPAIR_PLAN": "env_repair_plan",
    }

    effective = extract_effective_config(raw_summary, env_overrides)
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "run_json_template"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "run_json_guard"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "run_json_case_fix"
    assert effective["ENABLE_REPAIR_PLAN"] == "run_json_repair_plan"

    second_raw = {
        "config": {
            "ENABLE_STATE_MODEL_TEMPLATE": "raw_template",
            "ENABLE_CALL_SIGNATURE_GUARD": "raw_guard",
            "ENABLE_CASE_FIX_TEMPLATE": "raw_case_fix",
            "ENABLE_REPAIR_PLAN": "raw_repair_plan",
        },
        "result": {
            "_diagnostics_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "_diagnostics_template",
                "ENABLE_CALL_SIGNATURE_GUARD": "_diagnostics_guard",
                "ENABLE_CASE_FIX_TEMPLATE": "_diagnostics_case_fix",
                "ENABLE_REPAIR_PLAN": "_diagnostics_repair_plan",
            },
            "config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "result_template",
                "ENABLE_CALL_SIGNATURE_GUARD": "result_guard",
                "ENABLE_CASE_FIX_TEMPLATE": "result_case_fix",
                "ENABLE_REPAIR_PLAN": "result_repair_plan",
            },
        },
    }
    effective = extract_effective_config(second_raw, env_overrides)
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "result_template"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "result_guard"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "result_case_fix"
    assert effective["ENABLE_REPAIR_PLAN"] == "result_repair_plan"

    third_raw = {
        "config": {
            "ENABLE_STATE_MODEL_TEMPLATE": "raw_template",
            "ENABLE_CALL_SIGNATURE_GUARD": "raw_guard",
            "ENABLE_CASE_FIX_TEMPLATE": "raw_case_fix",
            "ENABLE_REPAIR_PLAN": "raw_repair_plan",
        },
        "result": {
            "_diagnostics_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "_diagnostics_template",
                "ENABLE_CALL_SIGNATURE_GUARD": "_diagnostics_guard",
                "ENABLE_CASE_FIX_TEMPLATE": "_diagnostics_case_fix",
                "ENABLE_REPAIR_PLAN": "_diagnostics_repair_plan",
            },
        },
    }
    effective = extract_effective_config(third_raw, env_overrides)
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "_diagnostics_template"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "_diagnostics_guard"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "_diagnostics_case_fix"
    assert effective["ENABLE_REPAIR_PLAN"] == "_diagnostics_repair_plan"

    fourth_raw = {
        "config": {
            "ENABLE_STATE_MODEL_TEMPLATE": "raw_template",
            "ENABLE_CALL_SIGNATURE_GUARD": "raw_guard",
            "ENABLE_CASE_FIX_TEMPLATE": "raw_case_fix",
            "ENABLE_REPAIR_PLAN": "raw_repair_plan",
        },
    }
    effective = extract_effective_config(fourth_raw, env_overrides)
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "raw_template"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "raw_guard"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "raw_case_fix"
    assert effective["ENABLE_REPAIR_PLAN"] == "raw_repair_plan"

    effective = extract_effective_config({}, env_overrides)
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "env_template"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "env_guard"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "env_case_fix"
    assert effective["ENABLE_REPAIR_PLAN"] == "env_repair_plan"

    effective = extract_effective_config({}, {})
    assert effective["ENABLE_STATE_MODEL_TEMPLATE"] == "unrecorded"
    assert effective["ENABLE_CALL_SIGNATURE_GUARD"] == "unrecorded"
    assert effective["ENABLE_CASE_FIX_TEMPLATE"] == "unrecorded"
    assert effective["ENABLE_REPAIR_PLAN"] == "unrecorded"


@pytest.mark.parametrize("interleave", [False, True])
def test_main_runs_config_parity_for_first_seed_in_all_execution_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interleave: bool,
):
    """Default arm-major and interleaved modes both verify the complete first-seed arm set before later runs."""
    import tools.run_m8_ablation as runner

    config_path = tmp_path / "m8_2_ablation.json"
    out_dir = tmp_path / "runs"
    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "guidance_only", "enable_state_model_template": True, "enable_call_signature_guard": False},
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
    ]
    config_path.write_text(
        json.dumps(
            {
                "experiment": "m8_2_ablation",
                "model": "glm-4.7-flash",
                "benchmarks": ["unlocalized_stateful"],
                "seeds": [1, 2],
                "arms": arms,
                "retry_policy": {
                    "retry_invalid_once": False,
                    "stop_after_consecutive_harness_errors": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ZAI_API_KEY", "test-key")

    execution_order: list[tuple[str, int]] = []

    def fake_execute_single_run(*, config, benchmark, arm, seed, attempt_label):
        execution_order.append((arm["name"], seed))
        record = {
            "run_id": f"{arm['name']}-s{seed}-{attempt_label}",
            "arm": arm["name"],
            "seed": seed,
            "outcome": "FAIL",
            "oracle_passed": False,
            "invalid": False,
            "elapsed_s": 1.0,
            "provider_error": False,
            "effective_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "1" if arm["enable_state_model_template"] else "0",
                "ENABLE_CALL_SIGNATURE_GUARD": "1" if arm["enable_call_signature_guard"] else "0",
            },
        }
        return record, False

    parity_calls: list[list[dict]] = []

    def fake_verify(records, expected_arms):
        parity_calls.append(records)
        assert len(records) == len(expected_arms)
        assert all(record["seed"] == 1 for record in records)
        arm_counts = {
            arm["name"]: sum(record["arm"] == arm["name"] for record in records)
            for arm in expected_arms
        }
        assert arm_counts == {arm["name"]: 1 for arm in expected_arms}
        if interleave:
            assert not any(seed != 1 for _, seed in execution_order)
            assert execution_order[-1] == ("combined", 1)
        else:
            assert execution_order == [
                ("control", 1),
                ("control", 2),
                ("guidance_only", 1),
                ("guidance_only", 2),
                ("combined", 1),
            ]

    monkeypatch.setattr(runner, "execute_single_run", fake_execute_single_run)
    monkeypatch.setattr(runner, "verify_triplet_config_parity", fake_verify)
    monkeypatch.setattr(
        runner,
        "capture_git_state",
        lambda repo_dir=None: {
            "available": True,
            "head_commit": "abc111",
            "branch": "milestone-v4",
            "dirty": False,
            "dirty_files": [],
            "diff_sha256": "0" * 64,
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_m8_ablation.py",
            "--config",
            str(config_path),
            "--out-dir",
            str(out_dir),
            "--cooldown-s",
            "0",
            "--execute",
            *(["--interleave"] if interleave else []),
        ],
    )

    assert runner.main() == 0
    assert len(parity_calls) == 1
    if interleave:
        assert execution_order == [
            ("control", 1),
            ("guidance_only", 1),
            ("combined", 1),
            ("control", 2),
            ("guidance_only", 2),
            ("combined", 2),
        ]
    else:
        assert execution_order == [
            ("control", 1),
            ("control", 2),
            ("guidance_only", 1),
            ("guidance_only", 2),
            ("combined", 1),
            ("combined", 2),
        ]


def test_build_run_record_does_not_silently_accept_malformed_diagnostics_config():
    """Malformed diagnostics must not populate effective keys or erase valid source values."""
    arm = {
        "name": "guidance_only",
        "enable_state_model_template": True,
        "enable_call_signature_guard": False,
    }
    env_overrides = {
        "ENABLE_STATE_MODEL_TEMPLATE": "1",
        "ENABLE_CALL_SIGNATURE_GUARD": "0",
        "ENABLE_CASE_FIX_TEMPLATE": "0",
        "ENABLE_REPAIR_PLAN": "0",
    }
    raw_summary = {
        "invalid": False,
        "result": {
            "outcome": "FAIL",
            "elapsed_s": 100.0,
            "_diagnostics_config": ["malformed_diagnostics_marker"],
            "config": {
                "ENABLE_CASE_FIX_TEMPLATE": "0",
                "ENABLE_REPAIR_PLAN": "1",
            },
        },
    }

    effective = extract_effective_config(raw_summary, env_overrides)
    record = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="primary",
        raw_summary=raw_summary,
        stdout_text="",
        env_overrides=env_overrides,
    )

    record_config = record["effective_config"]
    assert record_config["ENABLE_STATE_MODEL_TEMPLATE"] == "1"
    assert record_config["ENABLE_CALL_SIGNATURE_GUARD"] == "0"
    assert record_config["ENABLE_CASE_FIX_TEMPLATE"] == "0"
    assert record_config["ENABLE_REPAIR_PLAN"] == "1"
    assert "malformed_diagnostics_marker" not in record_config.values()
    # The existing record schema preserves diagnostics provenance in diagnostics_config.
    assert record_config.get("diagnostics_config") == ["malformed_diagnostics_marker"]


@pytest.mark.parametrize(
    ("outcome", "timed_out", "provider_error"),
    [
        ("TIMEOUT", True, False),
        ("PROVIDER_ERROR", False, True),
        ("PROVIDER_ERROR", True, True),
    ],
)
def test_build_run_record_preserves_independent_failure_signals(
    outcome: str,
    timed_out: bool,
    provider_error: bool,
):
    arm = {
        "name": "guidance_only",
        "enable_state_model_template": True,
        "enable_call_signature_guard": False,
    }
    provider_error_detail = "RateLimitError: Error code: 429"
    invalid_reasons = [
        f"outcome={outcome}",
        *(["diagnostics timed_out=true"] if timed_out else []),
        *([f"provider_error={provider_error_detail}"] if provider_error else []),
    ]
    raw_summary = {
        "invalid": True,
        "result": {
            "outcome": outcome,
            "timed_out": timed_out,
            "provider_error": provider_error_detail if provider_error else None,
            "invalid_reasons": invalid_reasons,
        },
    }
    record = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="primary",
        raw_summary=raw_summary,
        stdout_text="",
    )
    assert record["outcome"] == outcome
    assert record["timed_out"] is timed_out
    assert record["provider_error"] is provider_error
    assert record["invalid"] is True
    assert record["invalid_reasons"] == invalid_reasons


def test_retry_record_preserves_independent_effective_config():
    """Primary and retry records retain separate attempt provenance."""
    arm = {
        "name": "guidance_only",
        "enable_state_model_template": True,
        "enable_call_signature_guard": False,
    }
    primary_raw = {
        "invalid": True,
        "result": {
            "outcome": "INVALID",
            "elapsed_s": 100.0,
            "invalid_reasons": ["missing_marker"],
            "_diagnostics_config": {
                "ENABLE_CASE_FIX_TEMPLATE": "0",
                "ENABLE_REPAIR_PLAN": "0",
            },
        },
    }
    retry_raw = {
        "invalid": False,
        "result": {
            "outcome": "PASS",
            "oracle_passed": True,
            "post_test_passed": True,
            "elapsed_s": 200.0,
            "_diagnostics_config": {
                "ENABLE_CASE_FIX_TEMPLATE": "1",
                "ENABLE_REPAIR_PLAN": "1",
            },
        },
    }

    primary = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="primary",
        raw_summary=primary_raw,
        stdout_text="",
    )
    retry = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=1,
        arm=arm,
        attempt_label="retry1",
        raw_summary=retry_raw,
        stdout_text="",
    )

    assert primary["effective_config"] == extract_effective_config(primary_raw)
    assert retry["effective_config"] == extract_effective_config(retry_raw)
    assert primary["effective_config"] != retry["effective_config"]
    primary_before = json.loads(json.dumps(primary))
    retry_before = json.loads(json.dumps(retry))
    effective = select_effective_seed_runs([primary, retry])
    assert len(effective) == 1
    assert effective[0]["run_id"] == "guidance_only-s1-retry1"
    assert primary == primary_before
    assert retry == retry_before

    valid_primary = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=2,
        arm=arm,
        attempt_label="primary",
        raw_summary={
            "invalid": False,
            "result": {
                "outcome": "FAIL",
                "elapsed_s": 150.0,
            },
        },
        stdout_text="",
    )
    valid_primary_before = json.loads(json.dumps(valid_primary))
    passing_retry = build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=2,
        arm=arm,
        attempt_label="retry1",
        raw_summary={
            "invalid": False,
            "result": {
                "outcome": "PASS",
                "oracle_passed": True,
                "elapsed_s": 175.0,
            },
        },
        stdout_text="",
    )
    passing_retry_before = json.loads(json.dumps(passing_retry))
    effective = select_effective_seed_runs([valid_primary, passing_retry])
    assert len(effective) == 1
    assert effective[0]["run_id"] == "guidance_only-s2-primary"
    assert valid_primary == valid_primary_before
    assert passing_retry == passing_retry_before


def test_verify_triplet_config_parity_ignores_nested_diagnostics_ablation_flags():
    """Nested diagnostics_config containing treatment flags must not trigger false-positive drift."""
    import pytest

    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "guidance_only", "enable_state_model_template": True, "enable_call_signature_guard": False},
        {"name": "validator_only", "enable_state_model_template": False, "enable_call_signature_guard": True},
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
    ]

    recs = []
    for arm in arms:
        tpl = "1" if arm["enable_state_model_template"] else "0"
        grd = "1" if arm["enable_call_signature_guard"] else "0"
        recs.append(
            {
                "arm": arm["name"],
                "run_id": f"{arm['name']}-s2-primary",
                "effective_config": {
                    "BENCHMARK_MODEL": "glm-4.7-flash",
                    "ENABLE_STATE_MODEL_TEMPLATE": tpl,
                    "ENABLE_CALL_SIGNATURE_GUARD": grd,
                    "diagnostics_config": {
                        "BENCHMARK_MODEL": "glm-4.7-flash",
                        "ENABLE_STATE_MODEL_TEMPLATE": tpl,
                        "ENABLE_CALL_SIGNATURE_GUARD": grd,
                        "ENABLE_CASE_FIX_TEMPLATE": "0",
                        "ENABLE_REPAIR_PLAN": "0",
                        "ENABLE_TRACE_PROMPT": "0",
                        "LLM_TIMEOUT": "180",
                    },
                },
            }
        )

    verify_triplet_config_parity(recs, arms)

    # True non-ablation drift inside nested diagnostics_config still raises RuntimeError
    recs[1]["effective_config"]["diagnostics_config"]["LLM_TIMEOUT"] = "300"
    with pytest.raises(RuntimeError, match="Non-ablation config drift"):
        verify_triplet_config_parity(recs, arms)


def test_verify_triplet_config_parity_catches_nested_vs_flat_ablation_mismatch():
    """Nested diagnostics_config disagreeing with top-level ablation flag raises RuntimeError."""
    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "guidance_only", "enable_state_model_template": True, "enable_call_signature_guard": False},
    ]
    recs = [
        {
            "arm": "control",
            "run_id": "control-s2-primary",
            "effective_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "0",
                "ENABLE_CALL_SIGNATURE_GUARD": "0",
                "diagnostics_config": {
                    "ENABLE_STATE_MODEL_TEMPLATE": "0",
                    "ENABLE_CALL_SIGNATURE_GUARD": "0",
                },
            },
        },
        {
            "arm": "guidance_only",
            "run_id": "guidance_only-s2-primary",
            "effective_config": {
                "ENABLE_STATE_MODEL_TEMPLATE": "1",
                "ENABLE_CALL_SIGNATURE_GUARD": "0",
                "diagnostics_config": {
                    "ENABLE_STATE_MODEL_TEMPLATE": "0",
                    "ENABLE_CALL_SIGNATURE_GUARD": "0",
                },
            },
        },
    ]
    with pytest.raises(RuntimeError, match="Nested diagnostics_config mismatch"):
        verify_triplet_config_parity(recs, arms)


def test_verify_triplet_config_parity_catches_nested_non_ablation_drift():
    """Nested diagnostics_config differing on a non-ablation flag raises RuntimeError."""
    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "guidance_only", "enable_state_model_template": True, "enable_call_signature_guard": False},
    ]
    recs = []
    for arm in arms:
        tpl = "1" if arm["enable_state_model_template"] else "0"
        recs.append(
            {
                "arm": arm["name"],
                "run_id": f"{arm['name']}-s2-primary",
                "effective_config": {
                    "BENCHMARK_MODEL": "glm-4.7-flash",
                    "ENABLE_STATE_MODEL_TEMPLATE": tpl,
                    "ENABLE_CALL_SIGNATURE_GUARD": "0",
                    "diagnostics_config": {
                        "ENABLE_STATE_MODEL_TEMPLATE": tpl,
                        "ENABLE_CALL_SIGNATURE_GUARD": "0",
                        "LLM_TIMEOUT": "300" if arm["name"] == "guidance_only" else "180",
                    },
                },
            }
        )
    with pytest.raises(RuntimeError, match="Non-ablation config drift"):
        verify_triplet_config_parity(recs, arms)


def test_resolve_arm_ablation_env_requires_explicit_booleans():
    """Arm ablation flags must be explicitly present as bools, never defaulted or coerced."""
    assert resolve_arm_ablation_env(
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True}
    ) == {
        "ENABLE_STATE_MODEL_TEMPLATE": "1",
        "ENABLE_CALL_SIGNATURE_GUARD": "1",
    }

    with pytest.raises(ValueError, match="missing required explicit boolean flag"):
        resolve_arm_ablation_env({"name": "partial", "enable_state_model_template": False})

    with pytest.raises(ValueError, match="must be an explicit bool"):
        resolve_arm_ablation_env(
            {"name": "string_flag", "enable_state_model_template": "0", "enable_call_signature_guard": False}
        )


def test_capture_ambient_env_records_values_and_unset(monkeypatch: pytest.MonkeyPatch):
    """Ambient checkpoint helper captures tracked keys and marks absent/empty keys as 'unset'."""
    monkeypatch.setenv("LLM_TIMEOUT", "180")
    monkeypatch.setenv("ENABLE_CASE_FIX_TEMPLATE", "0")
    monkeypatch.delenv("ENABLE_REPAIR_PLAN", raising=False)
    monkeypatch.setenv("ENABLE_TRACE_PROMPT", "")
    monkeypatch.setenv("BENCHMARK_MODEL", "glm-4.7-flash")

    assert capture_ambient_env() == {
        "LLM_TIMEOUT": "180",
        "ENABLE_CASE_FIX_TEMPLATE": "0",
        "ENABLE_REPAIR_PLAN": "unset",
        "ENABLE_TRACE_PROMPT": "unset",
        "BENCHMARK_MODEL": "glm-4.7-flash",
    }


def test_main_gates_execution_without_execute_flag_and_checks_key_once_with_execute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Without --execute, main() exits 0 without credentials; with --execute and no key, main() returns 2 cleanly."""
    import tools.run_m8_ablation as runner

    config_path = tmp_path / "m8_2_ablation.json"
    out_dir = tmp_path / "runs"
    config_path.write_text(
        json.dumps(
            {
                "experiment": "m8_2_ablation",
                "model": "glm-4.7-flash",
                "benchmarks": ["unlocalized_stateful"],
                "seeds": [2],
                "arms": [
                    {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False}
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("ZAI_API_KEY", raising=False)

    called = False

    def fake_execute(**kwargs):
        nonlocal called
        called = True
        return {}, False

    monkeypatch.setattr(runner, "execute_single_run", fake_execute)

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_m8_ablation.py", "--config", str(config_path), "--out-dir", str(out_dir)],
    )
    assert runner.main() == 0
    assert called is False
    assert not out_dir.exists()
    assert "Execution gated: pass --execute" in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_m8_ablation.py", "--config", str(config_path), "--out-dir", str(out_dir), "--execute"],
    )
    assert runner.main() == 2
    assert called is False
    assert not out_dir.exists()
    assert "ZAI_API_KEY is unset or empty" in capsys.readouterr().err


def test_pre_and_post_execution_checkpoints_non_clobbering_and_git_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Checkpoints validate arm distinctiveness, never overwrite files, and detect tracked diff_sha256 drift."""
    import tools.run_m8_ablation as runner

    out_dir = tmp_path / "runs"

    existing = out_dir / "checkpoint_existing.json"
    write_new_json_exclusive(existing, {"v": 1})
    with pytest.raises(FileExistsError):
        write_new_json_exclusive(existing, {"v": 2})

    dup_arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "control_dup", "enable_state_model_template": False, "enable_call_signature_guard": False},
    ]
    with pytest.raises(RuntimeError, match="duplicate treatment flags"):
        run_pre_execution_checkpoint(
            out_dir=out_dir,
            config_path=tmp_path / "cfg.json",
            experiment="m8_2_ablation",
            model="glm-4.7-flash",
            arms=dup_arms,
            seeds=[2],
            plan=[("unlocalized_stateful", dup_arms[0], 2)],
            interleave=True,
        )

    valid_arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
    ]
    git_states = iter(
        [
            {
                "available": True,
                "head_commit": "abc111",
                "branch": "milestone-v4",
                "dirty": False,
                "dirty_files": [],
                "diff_sha256": "1" * 64,
            },
            {
                "available": True,
                "head_commit": "abc111",
                "branch": "milestone-v4",
                "dirty": True,
                "dirty_files": [" M agent.py"],
                "diff_sha256": "2" * 64,
            },
        ]
    )
    monkeypatch.setattr(runner, "capture_git_state", lambda repo_dir=None: next(git_states))

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text('{"retry_policy": {"retry_invalid_once": false}}\n', encoding="utf-8")
    pre = run_pre_execution_checkpoint(
        out_dir=out_dir,
        config_path=cfg_file,
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        arms=valid_arms,
        seeds=[2],
        plan=[("unlocalized_stateful", a, 2) for a in valid_arms],
        interleave=True,
        retry_policy={"retry_invalid_once": False},
    )
    assert (out_dir / pre["checkpoint_file"]).is_file()
    assert pre["config_sha256"] is not None and len(pre["config_sha256"]) == 64
    assert pre["retry_invalid_once"] is False
    assert set(pre["ambient_config"]) == {
        "LLM_TIMEOUT",
        "ENABLE_CASE_FIX_TEMPLATE",
        "ENABLE_REPAIR_PLAN",
        "ENABLE_TRACE_PROMPT",
        "BENCHMARK_MODEL",
    }

    post = record_post_execution_snapshot(
        out_dir=out_dir,
        pre_checkpoint=pre,
        exit_code=0,
        completed_primaries=1,
        skipped_primaries=1,
    )
    assert (out_dir / post["checkpoint_file"]).is_file()
    assert post["pre_checkpoint_file"] == pre["checkpoint_file"]
    assert post["git_changed"] is True
    assert post["completed_primaries"] == 1
    assert post["skipped_primaries"] == 1


@pytest.mark.parametrize("abort_mode", ["retry_invalid_env", "parity_runtime_error"])
def test_post_checkpoint_written_on_retry_abort_and_parity_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    abort_mode: str,
):
    """Post-execution checkpoint is always persisted even on retry abort or parity RuntimeError."""
    import tools.run_m8_ablation as runner

    config_path = tmp_path / "m8_2_ablation.json"
    out_dir = tmp_path / "runs"
    arms = [
        {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
        {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
    ]
    config_path.write_text(
        json.dumps(
            {
                "experiment": "m8_2_ablation",
                "model": "glm-4.7-flash",
                "benchmarks": ["unlocalized_stateful"],
                "seeds": [2],
                "arms": arms,
                "retry_policy": {"retry_invalid_once": True, "stop_after_consecutive_harness_errors": 2},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    monkeypatch.setattr(
        runner,
        "capture_git_state",
        lambda repo_dir=None: {
            "available": True,
            "head_commit": "abc111",
            "branch": "milestone-v4",
            "dirty": False,
            "dirty_files": [],
            "diff_sha256": "0" * 64,
        },
    )

    def fake_execute_single_run(*, config, benchmark, arm, seed, attempt_label):
        outcome = "INVALID_ENV" if (abort_mode == "retry_invalid_env" and attempt_label == "retry1") else "FAIL"
        return (
            {
                "run_id": f"{arm['name']}-s{seed}-{attempt_label}",
                "arm": arm["name"],
                "seed": seed,
                "outcome": outcome,
                "oracle_passed": False,
                "invalid": abort_mode == "retry_invalid_env",
                "elapsed_s": 1.0,
                "provider_error": False,
                "effective_config": resolve_arm_ablation_env(arm),
            },
            False,
        )

    monkeypatch.setattr(runner, "execute_single_run", fake_execute_single_run)
    if abort_mode == "parity_runtime_error":
        monkeypatch.setattr(
            runner,
            "verify_triplet_config_parity",
            lambda recs, expected: (_ for _ in ()).throw(RuntimeError("drift")),
        )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_m8_ablation.py", "--config", str(config_path), "--out-dir", str(out_dir), "--cooldown-s", "0", "--execute"],
    )

    if abort_mode == "parity_runtime_error":
        with pytest.raises(RuntimeError, match="drift"):
            runner.main()
        expected_exit = 1
    else:
        assert runner.main() == 2
        expected_exit = 2

    post_files = sorted(out_dir.glob("checkpoint_post_execution_*.json"))
    assert len(post_files) == 1
    post_data = json.loads(post_files[0].read_text(encoding="utf-8"))
    assert post_data["exit_code"] == expected_exit


def test_select_effective_seed_runs_ignores_orphaned_invalid_retry_after_valid_primary():
    """Valid primary is retained when an orphaned invalid retry exists for the same (arm, seed)."""
    valid_primary = {
        "run_id": "guidance_only-s7-primary",
        "arm": "guidance_only",
        "seed": 7,
        "outcome": "PASS",
        "invalid": False,
    }
    orphaned_invalid_retry = {
        "run_id": "guidance_only-s7-retry1",
        "arm": "guidance_only",
        "seed": 7,
        "outcome": "PROVIDER_ERROR",
        "invalid": True,
    }
    selected = select_effective_seed_runs([valid_primary, orphaned_invalid_retry])
    assert [r["run_id"] for r in selected] == ["guidance_only-s7-primary"]


def test_provider_error_backoff_and_circuit_breaker_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Runner applies exponential backoff on PROVIDER_ERROR even when retry_invalid_once=False and aborts at threshold."""
    import tools.run_m8_ablation as runner

    cfg_path = tmp_path / "cfg_no_retry.json"
    cfg_path.write_text(
        json.dumps(
            {
                "experiment": "m8_2_ablation",
                "model": "glm-4.7-flash",
                "benchmarks": ["unlocalized_stateful"],
                "seeds": [9, 10],
                "arms": [
                    {"name": "control", "enable_state_model_template": False, "enable_call_signature_guard": False},
                    {"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
                ],
                "retry_policy": {
                    "retry_invalid_once": False,
                    "stop_after_consecutive_harness_errors": 2,
                    "stop_after_consecutive_provider_errors": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    sleeps: list[float] = []
    calls: list[str] = []

    def fake_exec(*, config, benchmark, arm, seed, attempt_label):
        run_id = f"{arm['name']}-s{seed}-{attempt_label}"
        calls.append(run_id)
        return (
            {
                "run_id": run_id,
                "experiment": "m8_2_ablation",
                "benchmark": benchmark,
                "arm": arm["name"],
                "seed": seed,
                "attempt": attempt_label,
                "outcome": "PROVIDER_ERROR",
                "provider_error": "RateLimitError: 429",
                "oracle_passed": False,
                "invalid": True,
                "elapsed_s": 10.0,
            },
            False,
        )

    monkeypatch.setenv("ZAI_API_KEY", "test-zai-key")
    monkeypatch.setattr(runner, "execute_single_run", fake_exec)
    monkeypatch.setattr(runner.time, "sleep", lambda s: sleeps.append(float(s)))

    out_dir = tmp_path / "runs"
    rc = runner.main(
        [
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
            "--cooldown-s",
            "10",
            "--execute",
        ]
    )
    assert rc == 3
    assert calls == ["control-s9-primary", "control-s10-primary"]
    assert sleeps == [20.0]


def test_build_run_record_embeds_self_contained_forensic_telemetry(tmp_path: Path):
    """build_run_record persists turn_count, first_provider_error_turn, UTC start, and run.json tokens/latency."""
    import tools.run_m8_ablation as runner

    diag_dir = tmp_path / "diagnostics" / "unlocalized_stateful-20261202T090431_977536Z-s10-e4413e20-c4964177"
    diag_dir.mkdir(parents=True)
    run_json_path = diag_dir / "run.json"
    stdout_path = diag_dir / "agent.stdout.txt"

    run_json_path.write_text(
        json.dumps(
            {
                "calls": 5,
                "prompt_tokens_total": 7500,
                "completion_tokens_total": 1562,
                "total_tokens": 9062,
                "latency_ms_total": 403400,
            }
        ),
        encoding="utf-8",
    )
    stdout_path.write_text(
        "\n".join(
            [
                "── Turn 1/30 Reasoning & Planning... ──",
                "── Turn 2/30 Reasoning & Planning... ──",
                "── Turn 3/30 Reasoning & Planning... ──",
                "Error code: 429 - RateLimitError",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rec = runner.build_run_record(
        experiment="m8_2_ablation",
        model="glm-4.7-flash",
        benchmark="unlocalized_stateful",
        seed=10,
        arm={"name": "combined", "enable_state_model_template": True, "enable_call_signature_guard": True},
        attempt_label="primary",
        raw_summary={
            "diagnostics_dir": str(diag_dir),
            "run_json": str(run_json_path),
            "agent_stdout": str(stdout_path),
            "result": {
                "outcome": "PROVIDER_ERROR",
                "provider_error": True,
                "elapsed_s": 413.4,
                "trajectory_hash": "e4413e20",
            },
        },
        stdout_text="",
    )

    assert rec["turn_count"] == 3
    assert rec["first_provider_error_turn"] == 3
    assert rec["utc_started_at"] == "20261202T090431_977536Z"
    assert rec["llm_calls"] == 5
    assert rec["prompt_tokens_total"] == 7500
    assert rec["completion_tokens_total"] == 1562
    assert rec["total_tokens"] == 9062
    assert rec["latency_ms_total"] == 403400
    assert rec["diagnostics_dir"] == str(diag_dir)
