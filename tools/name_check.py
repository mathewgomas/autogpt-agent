"""Static check for names a rewrite uses but never defines or imports."""
import ast
import builtins
from typing import List, Optional, Set

_ALWAYS = {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__",
           "__builtins__", "__class__"}


def undefined_names(src: str) -> Optional[Set[str]]:
    """Names loaded but never bound anywhere in `src`; None if the check cannot be trusted."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    defined = set(dir(builtins)) | _ALWAYS
    used: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(n.name)
        elif isinstance(n, ast.arg):
            defined.add(n.arg)
        elif isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                used.add(n.id)
            else:
                defined.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == "*":
                    return None
                defined.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            defined.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            defined.update(n.names)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            defined.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            defined.add(n.rest)
    return used - defined


def _imported_names(src: str) -> List[str]:
    names: List[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return names
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                names.append((a.asname or a.name).split(".")[0])
    return sorted(set(names))


def undefined_name_error(old_src: str, new_src: str) -> Optional[str]:
    """Error text if `new_src` newly uses names that are neither defined nor imported."""
    new = undefined_names(new_src)
    if not new:
        return None
    old = undefined_names(old_src) or set()
    added = sorted(new - old)
    if not added:
        return None
    imported = _imported_names(new_src)
    hint = f" (already imported here: {', '.join(imported[:12])})" if imported else ""
    return (
        f"Your rewrite uses undefined name(s): {', '.join(added)}. "
        f"Only call functions that are defined in this file or already imported{hint}. "
        "Do not invent helper functions or call code from other modules unless it is already imported."
    )
