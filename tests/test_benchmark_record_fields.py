import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_runner", ROOT / "benchmarks" / "runner.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def test_goal_hash_is_stable_and_prompt_sensitive():
    a = runner.goal_hash("fix the bug in checkout.py")
    assert a == runner.goal_hash("fix the bug in checkout.py")
    assert len(a) == 8 and a != runner.goal_hash("fix the bug")


def test_config_snapshot_reflects_environment(monkeypatch):
    monkeypatch.delenv("ENABLE_CASE_FIX_TEMPLATE", raising=False)
    assert runner.config_snapshot()["ENABLE_CASE_FIX_TEMPLATE"] == "1"
    monkeypatch.setenv("ENABLE_CASE_FIX_TEMPLATE", "0")
    assert runner.config_snapshot()["ENABLE_CASE_FIX_TEMPLATE"] == "0"


def test_state_model_template_flag_is_recorded_default_off(monkeypatch):
    monkeypatch.delenv("ENABLE_STATE_MODEL_TEMPLATE", raising=False)
    assert runner.config_snapshot()["ENABLE_STATE_MODEL_TEMPLATE"] == "0"
    monkeypatch.setenv("ENABLE_STATE_MODEL_TEMPLATE", "1")
    assert runner.config_snapshot()["ENABLE_STATE_MODEL_TEMPLATE"] == "1"
