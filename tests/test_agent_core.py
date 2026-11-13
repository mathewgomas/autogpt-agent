import os
from pathlib import Path

from agent import extract_mentioned_files
from memory.memory import MEMORY_FILE, load_recent_memories, save_memory
from tools.file_tools import patch_file, read_file, write_file
from tools.project_tools import tree_view
from tools.registry import dispatch_tool


def test_write_file_ast_guard_rejects_broken_python(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    res = write_file(str(target), "def broken_func(:\n    pass\n")
    assert "Rejected write" in res
    assert not target.exists()


def test_write_and_read_file_valid_python(tmp_path: Path) -> None:
    target = tmp_path / "valid.py"
    code = "def greet(name: str) -> str:\n    return f'Hello, {name}'\n"
    write_res = write_file(str(target), code)
    assert "Successfully wrote" in write_res
    assert read_file(str(target)) == code


def test_patch_file_applies_surgical_fix_and_validates_syntax(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    write_file(str(target), "def multiply(a: int, b: int) -> int:\n    return a + b\n")

    # 1. Reject patch with invalid syntax
    bad_patch = patch_file(str(target), "return a + b", "return a *")
    assert "Rejected patch" in bad_patch
    assert "return a + b" in read_file(str(target))

    # 2. Reject patch when target_block does not match
    missing_block = patch_file(str(target), "return a - b", "return a * b")
    assert "Error: target_block not found" in missing_block

    # 3. Apply valid surgical replacement
    good_patch = patch_file(str(target), "return a + b", "return a * b")
    assert "Successfully patched" in good_patch
    assert "return a * b" in read_file(str(target))


def test_registry_dispatch_and_tree_view(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("# skip\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)

    tree = tree_view(".")
    assert "src/main.py" in tree
    assert not any(".venv" in entry for entry in tree)

    content = dispatch_tool("read_file", {"path": "src/main.py"})
    assert content == "print('ok')\n"


def test_extract_mentioned_files() -> None:
    prompt = "Inspect agent.py, ./config.py, and tools/registry.py before editing."
    extracted = extract_mentioned_files(prompt)
    assert extracted == {"agent.py", "config.py", "tools/registry.py"}


def test_memory_anchoring_after_chdir(tmp_path: Path, monkeypatch) -> None:
    marker = f"pytest-anchor-check-{os.getpid()}"
    monkeypatch.chdir(tmp_path)

    save_memory(marker, metadata={"suite": "unit"})

    # Ensure logs did not leak into the temporary working directory
    assert not (tmp_path / "logs" / "memory.jsonl").exists()
    assert MEMORY_FILE.exists()

    recent = load_recent_memories(limit=5)
    assert any(item.get("entry") == marker for item in recent)


def test_extract_code_block_and_build_rewrite_prompt() -> None:
    from agent import build_rewrite_prompt, extract_code_block

    reply = "Here is the fix:\n```python\ndef multiply(a: int, b: int) -> int:\n    return a * b\n```\n"
    extracted = extract_code_block(reply)
    assert extracted == "def multiply(a: int, b: int) -> int:\n    return a * b\n"
    assert extract_code_block("No code fence here") is None

    prompt = build_rewrite_prompt("calculator.py", "return a + b", "AssertionError: assert 7 == 12")
    assert "Current contents of calculator.py:" in prompt
    assert "AssertionError: assert 7 == 12" in prompt
    assert "No tests, no explanation." in prompt


def test_extract_inline_tool_calls_variants() -> None:
    from agent import extract_inline_tool_calls

    # 1. Python-style fn_name({...}) syntax
    py_style = 'patch_file({"path": "calculator.py", "target_block": "a + b", "replacement_block": "a * b"})'
    assert extract_inline_tool_calls(py_style) == [
        {"name": "patch_file", "arguments": {"path": "calculator.py", "target_block": "a + b", "replacement_block": "a * b"}}
    ]

    # 2. JSON with `parameters` key and stringified arguments
    param_style = '{"name": "read_file", "parameters": "{\\"path\\": \\"calculator.py\\"}"}'
    assert extract_inline_tool_calls(param_style) == [
        {"name": "read_file", "arguments": {"path": "calculator.py"}}
    ]


def test_validate_rewrite_and_pick_target(tmp_path: Path) -> None:
    from agent import pick_target, validate_rewrite

    old_src = "from pricing import apply_discount\n\ndef calc(x: float) -> float:\n    return x\n"

    # Rejects identical code
    assert "identical" in (validate_rewrite(old_src, old_src) or "")
    # Rejects added/shadowed functions or tests
    assert "add or redefine" in (validate_rewrite(old_src, old_src + "\ndef apply_discount(a): pass\n") or "")
    # Rejects removed imports/functions
    assert "removed" in (validate_rewrite(old_src, "def calc(x: float) -> float:\n    return x * 2\n") or "")
    # Rejects syntax errors
    assert "syntax error" in (validate_rewrite(old_src, "def calc(:\n") or "")
    # Accepts valid body-only modification
    assert validate_rewrite(old_src, "from pricing import apply_discount\n\ndef calc(x: float) -> float:\n    return x * 1.05\n") is None

    # pick_target selects module defining function on failing '>' assert line
    (tmp_path / "pricing.py").write_text("def apply_discount(p, d):\n    return p - d\n", encoding="utf-8")
    (tmp_path / "invoice.py").write_text("def calc_total(p):\n    return p\n", encoding="utf-8")
    failure = "test_billing.py:5: in test_discount\n>       assert apply_discount(200.0, 10.0) == 180.0\nE       assert 190.0 == 180.0"
    assert pick_target(failure, ["invoice.py", "pricing.py"], str(tmp_path)) == "pricing.py"
