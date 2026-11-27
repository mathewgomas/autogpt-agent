from agent import describe_edit_rejection, edit_error_text
from tools.file_tools import patch_file

SRC = "class A:\n    def f(self):\n        return 1\n"


def _write(tmp_path, text=SRC):
    p = tmp_path / "mod.py"
    p.write_text(text, encoding="utf-8")
    return p


def test_missing_target_block_rejected_file_unchanged(tmp_path):
    p = _write(tmp_path)
    out = patch_file(str(p), "return 999", "return 2")
    assert out.startswith("Error: target_block not found")
    assert p.read_text(encoding="utf-8") == SRC


def test_empty_target_block_rejected(tmp_path):
    p = _write(tmp_path)
    for tb in ("", "   \n"):
        assert patch_file(str(p), tb, "return 2").startswith("Rejected patch: target_block is empty")
    assert p.read_text(encoding="utf-8") == SRC


def test_ambiguous_target_block_rejected(tmp_path):
    src = "def f():\n    return 1\n\ndef g():\n    return 1\n"
    p = _write(tmp_path, src)
    assert "matches 2 locations" in patch_file(str(p), "    return 1", "    return 2")
    assert p.read_text(encoding="utf-8") == src


def test_invalid_syntax_patch_rejected(tmp_path):
    p = _write(tmp_path)
    assert patch_file(str(p), "return 1", "return (").startswith("Rejected patch: SyntaxError")
    assert p.read_text(encoding="utf-8") == SRC


def test_valid_patch_succeeds(tmp_path):
    p = _write(tmp_path)
    assert patch_file(str(p), "        return 1", "        return 2") == f"Successfully patched '{p}'"
    assert "return 2" in p.read_text(encoding="utf-8")


def test_edit_error_text_str_dict_and_bound():
    assert edit_error_text("Error:  x\n y") == "Error: x y"
    assert edit_error_text({"error": "Blocked: z"}) == "Blocked: z"
    assert len(edit_error_text("e" * 2000)) == 500


def test_rejection_guidance_carries_real_patch_error():
    err = "Error: target_block not found in 'app/x.py'. Check exact lines with read_file first."
    msg = describe_edit_rejection("patch_file", err)
    assert err in msg and "patch_file" in msg
    assert "valid complete Python source" not in msg
    assert "```python" in msg and "test-file changes" in msg


def test_rejection_guidance_handles_missing_error():
    msg = describe_edit_rejection("write_file", "")
    assert "write_file" in msg and "no error text" in msg


def test_reindent_replacement_preserves_method_indentation(tmp_path):
    src = (
        "class TokenBucket:\n"
        "    def consume(self, amount: int, now: float) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        if self.tokens >= amount:\n"
        "            self.tokens -= amount\n"
        "            return True\n"
        "        return False\n"
    )
    p = tmp_path / "rate_limiter.py"
    p.write_text(src, encoding="utf-8")
    out = patch_file(
        str(p),
        "elapsed = max(0.0, now - self.last_ts)",
        "elapsed = max(0.0, now - self.last_ts)\nself.last_ts = max(self.last_ts, now)",
    )
    assert out == f"Successfully patched '{p}'"
    assert "        self.last_ts = max(self.last_ts, now)\n" in p.read_text(encoding="utf-8")


def test_not_found_target_block_reports_sibling_test_file(tmp_path):
    impl = tmp_path / "rate_limiter.py"
    impl.write_text("class TokenBucket:\n    pass\n", encoding="utf-8")
    test_f = tmp_path / "test_rate_limiter.py"
    test_f.write_text("def test_bucket():\n    assert True\n", encoding="utf-8")
    out = patch_file(str(impl), "def test_bucket():", "def test_bucket():\n    pass")
    assert "That block is from test_rate_limiter.py; copy it from" in out


def test_patch_file_stale_target_block_includes_current_function_body(tmp_path):
    p = tmp_path / "limiter.py"
    p.write_text(
        "class TenantLimiter:\n"
        "    def allow(self, cost: int = 1) -> bool:\n"
        "        self.tokens -= cost\n"
        "        self.last_ts = 10.0\n"
        "        return True\n",
        encoding="utf-8",
    )
    stale_block = (
        "    def allow(self, cost: int = 1) -> bool:\n"
        "        self.tokens -= cost\n"
        "        return True"
    )
    out = patch_file(str(p), stale_block, "    def allow(self, cost: int = 1) -> bool:\n        return False")
    assert out.startswith(f"Error: target_block not found in '{p}'.")
    assert f"Current `allow` in '{p}':" in out
    assert "self.last_ts = 10.0" in out
