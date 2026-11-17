"""Unambiguous, class-aware lookup of functions and methods in Python source."""
import ast
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

FuncNode = Union[ast.FunctionDef, ast.AsyncFunctionDef]


@dataclass(frozen=True)
class Symbol:
    qualname: str                 # "helper", "Writer.load", "Outer.Inner.run"
    node: FuncNode
    class_path: Tuple[str, ...]   # enclosing classes, outermost first; () at module level

    @property
    def name(self) -> str:
        return self.node.name


def list_symbols(src: str) -> List[Symbol]:
    """Module-level functions and methods of (possibly nested) classes, in source order.

    Functions defined inside other functions, and definitions nested in module-level
    if/try blocks, are intentionally not listed.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []

    found: List[Symbol] = []

    def visit(body, class_path: Tuple[str, ...]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append(Symbol(".".join((*class_path, node.name)), node, class_path))
            elif isinstance(node, ast.ClassDef):
                visit(node.body, (*class_path, node.name))

    visit(tree.body, ())
    return found


def resolve_symbol(src: str, name: str) -> Tuple[Optional[Symbol], List[Symbol]]:
    """Resolve `name` (bare or qualified) to exactly one symbol.

    Returns (symbol, []) on a unique match, (None, candidates) when several symbols
    match, and (None, []) when nothing matches. An exact qualified-name match wins
    over a dot-boundary suffix match.
    """
    name = (name or "").strip()
    if not name:
        return None, []

    symbols = list_symbols(src)

    exact = [s for s in symbols if s.qualname == name]
    if len(exact) == 1:
        return exact[0], []
    if exact:
        return None, exact

    suffix = [s for s in symbols if s.qualname.endswith("." + name)]
    if len(suffix) == 1:
        return suffix[0], []
    return None, suffix


def format_candidates(candidates: List[Symbol]) -> str:
    return ", ".join(f"{s.qualname} (line {s.node.lineno})" for s in candidates)
