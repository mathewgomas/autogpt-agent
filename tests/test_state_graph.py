from __future__ import annotations

import subprocess
from pathlib import Path

from repair_skill.contracts import FailureReport
from repair_skill.state_graph import localize_fault, RepairGraphState, run_repair_state_graph


def _init_git_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(tmp_path), check=True)
    (tmp_path / "paginator.py").write_text(
        "def paginate(items: list[int], page: int, size: int) -> list[int]:\n"
        "    start = page * size\n"
        "    return items[start : start + size]\n",
        encoding="utf-8",
    )
    (tmp_path / "test_paginator.py").write_text(
        "from paginator import paginate\n\n"
        "def test_paginate_first_page() -> None:\n"
        "    assert paginate([1, 2, 3, 4], 1, 2) == [1, 2]\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, stdout=subprocess.DEVNULL)
    return tmp_path


def _sample_report() -> FailureReport:
    return FailureReport(
        runner="pytest",
        command=["pytest", "-q"],
        exit_code=1,
        failing_files=["test_paginator.py"],
        failing_nodes=["test_paginator.py::test_paginate_first_page"],
        error_types=["AssertionError"],
        failure_signature_hash="deadbeef12345678",
        excerpt="AssertionError: assert [3, 4] == [1, 2]",
    )


def test_localize_fault_resolves_imported_symbol(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    state = RepairGraphState(workspace=repo, report=_sample_report())
    localize_fault(state)

    assert len(state.localized_targets) == 1
    target = state.localized_targets[0]
    assert target.file_path == "paginator.py"
    assert target.symbol_name == "paginate"
    assert "start = page * size" in target.source_code


def test_state_graph_retries_after_rejected_attempt_and_passes(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    responses = [
        # Attempt 1: syntax error -> rejected by AST verifier
        {
            "content": "```python\ndef paginate(items: list[int], page: int, size: int) -> list[int]:\n    return items[\n```",
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "latency_ms": 50,
        },
        # Attempt 2: valid 1-indexed fix -> passes pytest
        {
            "content": (
                "```python\n"
                "def paginate(items: list[int], page: int, size: int) -> list[int]:\n"
                "    start = (page - 1) * size\n"
                "    return items[start : start + size]\n"
                "```"
            ),
            "prompt_tokens": 140,
            "completion_tokens": 35,
            "total_tokens": 175,
            "latency_ms": 60,
        },
    ]
    call_idx = {"i": 0}

    def fake_llm(**kwargs):
        idx = call_idx["i"]
        call_idx["i"] += 1
        return responses[idx]

    final_state = run_repair_state_graph(
        workspace=repo,
        report=_sample_report(),
        max_attempts=3,
        llm_fn=fake_llm,
    )

    assert final_state.outcome == "PASS"
    assert final_state.llm_calls == 2
    assert final_state.total_tokens == 295
    assert len(final_state.rejections) == 1
    assert final_state.rejections[0].category == "ast_rejection"
    assert "start = (page - 1) * size" in final_state.verified_patch
