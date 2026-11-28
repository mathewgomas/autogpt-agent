import copy
import json
from types import SimpleNamespace

import pytest

import agent

GOAL = (
    "Fix the boundary bug in app/rate_limiter.py so the failing test passes. "
    "Leave the test files unchanged."
)

BUGGY = """from collections import deque


class SlidingWindowLimiter:
    def __init__(self, max_requests, window_seconds):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, now):
        while self.timestamps and (now - self.timestamps[0]) > self.window_seconds:
            self.timestamps.popleft()
        if len(self.timestamps) >= self.max_requests:
            return False
        self.timestamps.append(now)
        return True
"""

TESTS = """from app.rate_limiter import SlidingWindowLimiter


def test_timestamp_expires_at_exact_window_boundary():
    limiter = SlidingWindowLimiter(max_requests=1, window_seconds=10)
    assert limiter.allow(0)
    assert not limiter.allow(5)
    assert limiter.allow(10)
"""


class StopAgent(Exception):
    """Raised by the fake client to end the run once the payload is captured."""


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _response(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, role="assistant")
    message.model_dump = lambda **_: {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in (tool_calls or [])
        ] or None,
    }
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )


class RecordingClient:
    def __init__(self, scripted):
        self.calls = []
        self._scripted = list(scripted)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self._scripted:
            raise StopAgent
        return self._scripted.pop(0)


def _make_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "app" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "app" / "rate_limiter.py").write_text(BUGGY, encoding="utf-8")
    (workspace / "tests" / "test_rate_limiter.py").write_text(TESTS, encoding="utf-8")
    (workspace / "conftest.py").write_text("# pytest configuration\n", encoding="utf-8")
    return workspace


def _snapshot(workspace):
    return {
        str(p.relative_to(workspace)): p.read_bytes()
        for p in workspace.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    }


def _install_fakes(monkeypatch, tmp_path, workspace, client):
    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)  # restores the original cwd on teardown
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)


@pytest.mark.parametrize(
    "blocked_path", ["conftest.py", "app/rate_limiter_test.py", "test/helpers.py"]
)
def test_guard_blocks_test_like_files_and_reports_the_reason(tmp_path, monkeypatch, blocked_path):
    assert agent.classify_goal(GOAL) == "repair"
    workspace = _make_workspace(tmp_path)
    before = _snapshot(workspace)
    call = _tool_call(
        "call_1",
        "patch_file",
        {"path": blocked_path, "target_block": "x = 1", "replacement_block": "x = 2"},
    )
    client = RecordingClient([_response(tool_calls=[call])])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(client.calls) == 2
    payload = "\n".join(str(m.get("content", "")) for m in client.calls[1]["messages"])
    assert f"do not modify test file '{blocked_path}'" in payload, payload
    assert "Tool error:" in payload, payload
    assert _snapshot(workspace) == before


def test_guard_does_not_block_a_valid_implementation_patch(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    call = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/rate_limiter.py",
            "target_block": "(now - self.timestamps[0]) > self.window_seconds",
            "replacement_block": "(now - self.timestamps[0]) >= self.window_seconds",
        },
    )
    client = RecordingClient([_response(tool_calls=[call])])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    try:
        agent.run_coding_agent()
    except StopAgent:
        pass

    patched = (workspace / "app" / "rate_limiter.py").read_text(encoding="utf-8")
    assert "(now - self.timestamps[0]) >= self.window_seconds" in patched
    for recorded in client.calls:
        text = "\n".join(str(m.get("content", "")) for m in recorded["messages"])
        assert "do not modify test file" not in text


def test_identical_block_patch_is_rejected_before_dispatch(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    before = _snapshot(workspace)
    noop_patch = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/rate_limiter.py",
            "target_block": "self.max_requests = max_requests",
            "replacement_block": "self.max_requests = max_requests",
        },
    )
    client = RecordingClient([_response(tool_calls=[noop_patch])])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    patch_dispatches = []

    def recording_dispatch(name, arguments):
        if name == "patch_file":
            patch_dispatches.append(copy.deepcopy(arguments))
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", recording_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert patch_dispatches == [], (
        "An identical-block patch must be rejected before patch_file dispatch."
    )
    assert len(client.calls) == 2
    followup_payload = "\\n".join(
        str(message.get("content", ""))
        for message in client.calls[1]["messages"]
    )
    assert "Rejected no-op patch" in followup_payload, followup_payload
    assert "materially different" in followup_payload, followup_payload
    assert _snapshot(workspace) == before

def test_repeated_rejected_patch_is_blocked_after_reread(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)

    valid_patch = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/rate_limiter.py",
            "target_block": "(now - self.timestamps[0]) > self.window_seconds",
            "replacement_block": "(now - self.timestamps[0]) >= self.window_seconds",
        },
    )
    rejected_args = {
        "path": "app/rate_limiter.py",
        "target_block": "this block does not exist in the source",
        "replacement_block": "a materially different replacement",
    }
    rejected_patch = _tool_call("call_2", "patch_file", rejected_args)
    reread = _tool_call(
        "call_3",
        "read_file",
        {"path": "app/rate_limiter.py"},
    )
    repeated_patch = _tool_call("call_4", "patch_file", rejected_args)

    client = RecordingClient([
        _response(tool_calls=[valid_patch]),
        _response(tool_calls=[rejected_patch]),
        _response(tool_calls=[reread]),
        _response(tool_calls=[repeated_patch]),
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    patch_dispatches = []

    def recording_dispatch(name, arguments):
        if name == "patch_file":
            patch_dispatches.append(copy.deepcopy(arguments))
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", recording_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(patch_dispatches) == 2, (
        "The valid patch and first rejected patch should dispatch, but the "
        f"identical retry should be blocked; observed {len(patch_dispatches)}."
    )
    assert patch_dispatches[1] == rejected_args

    final_payload = "\\n".join(
        str(message.get("content", ""))
        for message in client.calls[-1]["messages"]
    )
    assert "same patch" in final_payload.lower() or (
        "unchanged source" in final_payload.lower()
    ), final_payload


def test_patch_dispatch_limit_blocks_seventh_attempt_for_same_path(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)

    calls = []
    for index in range(7):
        calls.append(
            _tool_call(
                f"call_{index + 1}",
                "patch_file",
                {
                    "path": "app/rate_limiter.py",
                    "target_block": f"missing target block {index}",
                    "replacement_block": f"replacement block {index}",
                },
            )
        )

    client = RecordingClient([
        _response(tool_calls=[call]) for call in calls
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    patch_dispatches = []

    def recording_dispatch(name, arguments):
        if name == "patch_file":
            patch_dispatches.append(copy.deepcopy(arguments))
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", recording_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(patch_dispatches) == 6, (
        "Exactly six actual patch_file dispatches should be allowed per path; "
        f"observed {len(patch_dispatches)}."
    )

    final_payload = "\\n".join(
        str(message.get("content", ""))
        for message in client.calls[-1]["messages"]
    )
    assert "reached the limit of 6 actual patch_file dispatches" in final_payload
    assert "Recent test failure context" in final_payload


def test_rejected_patch_is_allowed_again_after_source_changes(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    patch_args = {
        "path": "app/rate_limiter.py",
        "target_block": "missing target",
        "replacement_block": "replacement",
    }
    patch_calls = [
        _tool_call("call_1", "patch_file", patch_args),
        _tool_call("call_2", "patch_file", patch_args),
    ]
    client = RecordingClient([
        _response(tool_calls=[call]) for call in patch_calls
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    dispatched = []

    def changing_dispatch(name, arguments):
        if name == "patch_file":
            dispatched.append(copy.deepcopy(arguments))
            if len(dispatched) == 1:
                source_path = workspace / "app" / "rate_limiter.py"
                source_path.write_text(
                    source_path.read_text(encoding="utf-8") + "\n# source changed\n",
                    encoding="utf-8",
                )
                return "Rejected patch: target block not found"
            return "Rejected patch: target block still not found"
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", changing_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert dispatched == [patch_args, patch_args], (
        "A rejected patch should be eligible for another dispatch when the "
        "source hash changes."
    )


def test_successful_patch_is_not_recorded_as_rejected(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    patch_args = {
        "path": "app/rate_limiter.py",
        "target_block": "a target block",
        "replacement_block": "a replacement block",
    }
    patch_calls = [
        _tool_call("call_1", "patch_file", patch_args),
        _tool_call("call_2", "patch_file", patch_args),
    ]
    client = RecordingClient([
        _response(tool_calls=[call]) for call in patch_calls
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    dispatched = []

    def successful_dispatch(name, arguments):
        if name == "patch_file":
            dispatched.append(copy.deepcopy(arguments))
            return "Successfully patched 'app/rate_limiter.py'"
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", successful_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert dispatched == [patch_args, patch_args], (
        "Successful patch dispatches must not be entered in the rejected "
        "signature set, even when the source hash remains unchanged."
    )


def _noop_args():
    return {
        "path": "app/rate_limiter.py",
        "target_block": "self.max_requests = max_requests",
        "replacement_block": "self.max_requests = max_requests",
    }


def _count_phrase(call):
    return sum(
        str(m.get("content", "")).count("rejected before dispatch because its target and")
        for m in call["messages"]
    )


def test_consecutive_noop_turns_get_targeted_followup_once(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    client = RecordingClient([
        _response(tool_calls=[_tool_call("call_1", "patch_file", _noop_args())]),
        _response(tool_calls=[_tool_call("call_2", "patch_file", _noop_args())]),
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    original_dispatch = agent.dispatch_tool
    dispatches = []

    def recording_dispatch(name, arguments):
        if name == "patch_file":
            dispatches.append(arguments)
        return original_dispatch(name, arguments)

    monkeypatch.setattr(agent, "dispatch_tool", recording_dispatch)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert dispatches == []
    assert _count_phrase(client.calls[-1]) == 1


def test_noop_streak_resets_after_a_code_edit(tmp_path, monkeypatch):
    workspace = _make_workspace(tmp_path)
    valid_patch = {
        "path": "app/rate_limiter.py",
        "target_block": "(now - self.timestamps[0]) > self.window_seconds",
        "replacement_block": "(now - self.timestamps[0]) >= self.window_seconds",
    }
    client = RecordingClient([
        _response(tool_calls=[_tool_call("call_1", "patch_file", _noop_args())]),
        _response(tool_calls=[_tool_call("call_2", "patch_file", valid_patch)]),
        _response(tool_calls=[_tool_call("call_3", "patch_file", _noop_args())]),
    ])
    _install_fakes(monkeypatch, tmp_path, workspace, client)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert _count_phrase(client.calls[-1]) == 2
