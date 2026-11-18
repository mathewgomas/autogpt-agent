import copy
import json
from types import SimpleNamespace

import pytest

import agent

GOAL = (
    "Fix the bugs in pricing.py and invoice.py so the failing tests pass. "
    "Leave the test files unchanged."
)

PRICING = (
    "def apply_discount(price: float, discount_pct: float) -> float:\n"
    "    return round(price - discount_pct, 2)\n"
)
INVOICE = (
    "from pricing import apply_discount\n\n"
    "def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:\n"
    "    discounted = apply_discount(price, discount_pct)\n"
    "    return round(discounted * (1 + tax_rate), 2)\n"
)
TESTS = (
    "from pricing import apply_discount\n"
    "from invoice import calculate_invoice_total\n\n"
    "def test_apply_discount():\n"
    "    assert apply_discount(200.0, 10.0) == 180.0\n\n"
    "def test_calculate_invoice_total():\n"
    "    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
)


class StopAgent(Exception):
    pass


def _response(tool_calls):
    message = SimpleNamespace(content=None, tool_calls=tool_calls, role="assistant")
    message.model_dump = lambda **_: {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in tool_calls
        ],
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


def test_forced_rewrite_targets_the_failing_callee_not_the_first_file(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "pricing.py").write_text(PRICING, encoding="utf-8")
    (workspace / "invoice.py").write_text(INVOICE, encoding="utf-8")
    (workspace / "test_billing.py").write_text(TESTS, encoding="utf-8")

    bad_patch = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name="patch_file",
            arguments=json.dumps({
                "path": "pricing.py",
                "target_block": "    return nonexistent_value",
                "replacement_block": "    return 0",
            }),
        ),
    )
    client = RecordingClient([_response([bad_patch])])
    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    payload = "\n".join(str(m.get("content", "")) for m in client.calls[1]["messages"])
    assert "Current `apply_discount` in pricing.py" in payload, payload
    assert "Current `calculate_invoice_total`" not in payload, payload
