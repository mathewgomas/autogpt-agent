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


def test_rejected_patch_error_reaches_next_model_request(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "app" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "app" / "rate_limiter.py").write_text(BUGGY, encoding="utf-8")
    (workspace / "tests" / "test_rate_limiter.py").write_text(TESTS, encoding="utf-8")

    assert agent.classify_goal(GOAL) == "repair"

    bad_patch = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/rate_limiter.py",
            "target_block": "        return nonexistent_value",
            "replacement_block": "        return True",
        },
    )
    client = RecordingClient([_response(tool_calls=[bad_patch])])

    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)  # restores the original cwd on teardown
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(client.calls) == 2
    payload = "\n".join(str(m.get("content", "")) for m in client.calls[1]["messages"])
    assert "Tool error:" in payload, payload
    assert "target_block not found in 'app/rate_limiter.py'" in payload, payload
    assert "valid complete Python source" not in payload, payload
    assert (workspace / "app" / "rate_limiter.py").read_text(encoding="utf-8") == BUGGY


def test_rejected_function_patch_with_current_context_skips_forced_rewrite_hijack(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "app" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "app" / "rate_limiter.py").write_text(BUGGY, encoding="utf-8")
    (workspace / "app" / "storage.py").write_text(
        "class BucketStore:\n"
        "    def save(self, tenant_id, rec, now=None):\n"
        "        self._records[tenant_id] = rec\n",
        encoding="utf-8",
    )
    (workspace / "tests" / "test_rate_limiter.py").write_text(TESTS, encoding="utf-8")

    stale_cross_file_patch = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/storage.py",
            "target_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        self._records[tenant_id] = rec\n"
                "        rec.stale_field = 1"
            ),
            "replacement_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        if now is not None:\n"
                "            rec.updated_at = now\n"
                "        self._records[tenant_id] = rec"
            ),
        },
    )
    client = RecordingClient([_response(tool_calls=[stale_cross_file_patch])])

    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(client.calls) == 2
    payload = "\n".join(str(m.get("content", "")) for m in client.calls[1]["messages"])
    assert "Current `save` in 'app/storage.py':" in payload
    assert "valid complete Python source" not in payload


def test_rejected_function_patch_escalates_on_second_mismatch_for_same_function(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "app" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "app" / "rate_limiter.py").write_text(BUGGY, encoding="utf-8")
    (workspace / "app" / "storage.py").write_text(
        "class BucketStore:\n"
        "    def save(self, tenant_id, rec, now=None):\n"
        "        self._records[tenant_id] = rec\n",
        encoding="utf-8",
    )
    (workspace / "tests" / "test_rate_limiter.py").write_text(TESTS, encoding="utf-8")

    stale_patch = _tool_call(
        "call_1",
        "patch_file",
        {
            "path": "app/storage.py",
            "target_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        self._records[tenant_id] = rec\n"
                "        rec.stale_field = 1"
            ),
            "replacement_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        if now is not None:\n"
                "            rec.updated_at = now\n"
                "        self._records[tenant_id] = rec"
            ),
        },
    )
    stale_patch_2 = _tool_call(
        "call_2",
        "patch_file",
        {
            "path": "app/storage.py",
            "target_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        self._records[tenant_id] = rec\n"
                "        rec.still_wrong = 2"
            ),
            "replacement_block": (
                "    def save(self, tenant_id, rec, now=None):\n"
                "        if now is not None:\n"
                "            rec.updated_at = now\n"
                "        self._records[tenant_id] = rec"
            ),
        },
    )
    client = RecordingClient([_response(tool_calls=[stale_patch]), _response(tool_calls=[stale_patch_2])])

    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    assert len(client.calls) == 3
    payload = "\n".join(str(m.get("content", "")) for m in client.calls[2]["messages"])
    assert "implementation function in a single ```python block" in payload
