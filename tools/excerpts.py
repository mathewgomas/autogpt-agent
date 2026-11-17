"""Budgeted, function-aware excerpts of Python source for prompts."""
import ast
from typing import Dict, Iterable, List, Tuple

from tools.symbols import Symbol, list_symbols

Range = Tuple[int, int]  # inclusive, 1-based line numbers


def _symbol_range(sym: Symbol) -> Range:
    node = sym.node
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return start, node.end_lineno


def _class_headers(tree: ast.Module) -> Dict[Tuple[str, ...], Range]:
    headers: Dict[Tuple[str, ...], Range] = {}

    def visit(body, path: Tuple[str, ...]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                child_path = (*path, node.name)
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                first = node.body[0]
                first_start = min(
                    [first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])]
                )
                headers[child_path] = (start, max(start, first_start - 1))
                visit(node.body, child_path)

    visit(tree.body, ())
    return headers


def _merge(ranges: List[Range]) -> List[Range]:
    merged: List[Range] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _render(lines: List[str], ranges: List[Range]) -> str:
    out: List[str] = []
    cursor = 0
    for start, end in _merge(ranges):
        gap = lines[cursor:start - 1]
        if any(line.strip() for line in gap):
            out.append(f"# ... ({len(gap)} lines omitted)")
        elif gap and out:
            out.append("")
        out.extend(lines[start - 1:end])
        cursor = end
    tail = lines[cursor:]
    if any(line.strip() for line in tail):
        out.append(f"# ... ({len(tail)} lines omitted)")
    return "\n".join(out)


def build_excerpt(src: str, wanted: Iterable[str], budget: int = 2000) -> str:
    """Return `src` if it fits in `budget` characters, else a function-aware excerpt.

    The excerpt keeps whole functions: the wanted symbols first (bare or qualified
    names, each with its class headers and constructor), then the imports, then other
    symbols in source order while they fit. The first wanted symbol is always included
    in full, even when it alone exceeds the budget, so a patch target can be copied
    verbatim. Unparseable source falls back to a plain head cut.
    """
    if len(src) <= budget:
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src[:budget]

    lines = src.splitlines()
    symbols = list_symbols(src)
    headers = _class_headers(tree)
    constructors = {s.class_path: s for s in symbols if s.name == "__init__" and s.class_path}

    def group_for(sym: Symbol) -> List[Range]:
        group = [_symbol_range(sym)]
        for depth in range(1, len(sym.class_path) + 1):
            header = headers.get(sym.class_path[:depth])
            if header:
                group.append(header)
        init = constructors.get(sym.class_path)
        if init is not None and init is not sym:
            group.append(_symbol_range(init))
        return group

    chosen: List[Range] = []

    def add(group: List[Range], force: bool = False) -> None:
        nonlocal chosen
        candidate = chosen + group
        if force or len(_render(lines, candidate)) <= budget:
            chosen = candidate

    names = list(dict.fromkeys(n for n in wanted if n))
    picked: List[Symbol] = []
    for name in names:
        for sym in symbols:
            matches = sym.name == name or sym.qualname == name or sym.qualname.endswith("." + name)
            if matches and sym not in picked:
                picked.append(sym)

    for index, sym in enumerate(picked):
        add(group_for(sym), force=(index == 0))

    import_ranges = [
        (n.lineno, n.end_lineno)
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    before = chosen
    add(import_ranges)
    if chosen is before:
        for rng in import_ranges:
            add([rng])

    for sym in symbols:
        if sym not in picked:
            add(group_for(sym))

    return _render(lines, chosen) if chosen else src[:budget]
