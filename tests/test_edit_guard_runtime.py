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
