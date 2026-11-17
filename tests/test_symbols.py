import ast

from tools.symbols import format_candidates, list_symbols, resolve_symbol

SRC = '''
def helper():
    return 1


class Reader:
    def load(self):
        return "r"


class Writer:
    def load(self):
        return "w"

    async def flush(self):
        return 0

    def save(self):
        def inner():
            return 2
        return inner()


class Outer:
    class Inner:
        def run(self):
            return 3
'''


def _body(sym):
    return ast.get_source_segment(SRC, sym.node)


def test_list_symbols_in_source_order_excluding_closures():
    assert [s.qualname for s in list_symbols(SRC)] == [
        "helper", "Reader.load", "Writer.load", "Writer.flush", "Writer.save", "Outer.Inner.run",
    ]


def test_qualified_name_selects_the_right_class():
    sym, cands = resolve_symbol(SRC, "Writer.load")
    assert sym is not None and cands == []
    assert 'return "w"' in _body(sym) and 'return "r"' not in _body(sym)
    sym, _ = resolve_symbol(SRC, "Reader.load")
    assert 'return "r"' in _body(sym)


def test_bare_name_with_two_methods_is_ambiguous():
    sym, cands = resolve_symbol(SRC, "load")
    assert sym is None
    assert [c.qualname for c in cands] == ["Reader.load", "Writer.load"]
    assert format_candidates(cands).startswith("Reader.load (line ")


def test_unique_bare_and_partial_names_resolve():
    assert resolve_symbol(SRC, "helper")[0].qualname == "helper"
    assert resolve_symbol(SRC, "save")[0].qualname == "Writer.save"
    assert resolve_symbol(SRC, "run")[0].qualname == "Outer.Inner.run"
    assert resolve_symbol(SRC, "Inner.run")[0].qualname == "Outer.Inner.run"
    assert isinstance(resolve_symbol(SRC, "flush")[0].node, ast.AsyncFunctionDef)


def test_missing_empty_and_closure_names_do_not_resolve():
    for name in ("nope", "", "  ", "inner", "Writer.nope"):
        assert resolve_symbol(SRC, name) == (None, [])


def test_exact_match_beats_suffix_match():
    src = "def load():\n    return 0\n\n\nclass Writer:\n    def load(self):\n        return 1\n"
    assert resolve_symbol(src, "load")[0].qualname == "load"
    assert resolve_symbol(src, "Writer.load")[0].qualname == "Writer.load"


def test_duplicate_qualname_is_ambiguous():
    src = (
        "class C:\n"
        "    @property\n    def value(self):\n        return 1\n\n"
        "    @value.setter\n    def value(self, v):\n        pass\n"
    )
    sym, cands = resolve_symbol(src, "C.value")
    assert sym is None and len(cands) == 2


def test_syntax_error_yields_nothing():
    assert list_symbols("def broken(:\n") == []
    assert resolve_symbol("def broken(:\n", "broken") == (None, [])
