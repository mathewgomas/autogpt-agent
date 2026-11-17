from agent import (
    apply_function_rewrite,
    build_function_prompt,
    enclosing_class_context,
    find_func,
    pick_target,
    stub_function,
)

SRC = '''class Reader:
    def __init__(self):
        self.kind = "reader"

    def load(self):
        return "r"


class Writer:
    def __init__(self):
        self.kind = "writer"

    def load(self):
        return "w"
'''


def test_find_func_is_qualified_and_refuses_ambiguity():
    assert find_func(SRC, "Writer.load").body[0].value.value == "w"
    assert find_func(SRC, "Reader.load").body[0].value.value == "r"
    assert find_func(SRC, "load") is None


def test_rewrite_changes_only_the_qualified_method():
    out, err = apply_function_rewrite(SRC, "Writer.load", 'def load(self):\n    return "W"\n')
    assert err is None
    assert 'return "W"' in out and 'return "r"' in out and 'return "w"' not in out


def test_rewrite_refuses_ambiguous_bare_name():
    out, err = apply_function_rewrite(SRC, "load", 'def load(self):\n    return "W"\n')
    assert out is None and "ambiguous" in err
    assert "Reader.load" in err and "Writer.load" in err


def test_stub_and_class_context_follow_the_qualified_method():
    stub = stub_function(SRC, "Writer.load")
    assert "# TODO" in stub and 'return "w"' not in stub and 'return "r"' not in stub
    ctx = enclosing_class_context(SRC, "Writer.load")
    assert "class Writer" in ctx and "class Reader" not in ctx and '"writer"' in ctx


def test_pick_target_qualifies_ambiguous_method_from_receiver(tmp_path):
    (tmp_path / "io_mod.py").write_text(SRC, encoding="utf-8")
    failure = (
        "    def test_writer():\n"
        "        writer = Writer()\n"
        '>       assert writer.load() == "x"\n'
        "E       assert 'w' == 'x'\n"
    )
    assert pick_target(failure, ["io_mod.py"], str(tmp_path)) == ("io_mod.py", "Writer.load")


def test_pick_target_keeps_bare_name_when_receiver_unknown(tmp_path):
    (tmp_path / "io_mod.py").write_text(SRC, encoding="utf-8")
    failure = '>       assert obj.load() == "x"\n'
    assert pick_target(failure, ["io_mod.py"], str(tmp_path)) == ("io_mod.py", "load")


def test_pick_target_leaves_unique_names_bare(tmp_path):
    (tmp_path / "lim.py").write_text(
        "class Limiter:\n    def allow(self, now):\n        return True\n", encoding="utf-8"
    )
    failure = "        limiter = Limiter()\n>       assert limiter.allow(1)\n"
    assert pick_target(failure, ["lim.py"], str(tmp_path)) == ("lim.py", "allow")


def test_function_prompt_uses_short_name_for_qualified_target():
    msg = build_function_prompt(
        "io_mod.py", "Writer.load", "    def load(self):\n        # TODO", "", "failure",
        class_context="class Writer:",
    )
    assert "Write the complete `load`" in msg
    assert "Writer.load" not in msg
