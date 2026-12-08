from tools.name_check import undefined_name_error
from tools.schema_guard import validate_domain_attributes
import ast
import os
import re
from pathlib import Path
from typing import Dict, Any

READ_ONLY_TESTS: bool = False


def set_readonly_tests(enabled: bool) -> None:
    global READ_ONLY_TESTS
    READ_ONLY_TESTS = bool(enabled)


def _readonly_tests_active() -> bool:
    return READ_ONLY_TESTS or os.getenv("REPAIR_READONLY_TESTS", "").strip() == "1"


def _is_test_path(path: str) -> bool:
    p = Path(path)
    parts = {part.lower() for part in p.parts}
    name = p.name.lower()
    return (
        "tests" in parts
        or "test" in parts
        or name == "conftest.py"
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _readonly_test_rejection(target: Path, path: str, verb: str) -> str:
    parent = target.parent if target.parent.exists() else Path.cwd()
    impl = sorted(
        p.name for p in parent.glob("*.py")
        if not _is_test_path(p.name) and p.name != "__init__.py"
    )
    suffix = f" ({', '.join(impl[:3])})." if impl else "."
    return (
        f"Rejected {verb}: '{path}' is a read-only test file. "
        f"Fix the bug in the implementation file instead{suffix}"
    )

def validate_syntax(path: str, content: str) -> Dict[str, Any]:
    file_path = Path(path)
    if file_path.suffix == ".py":
        try:
            ast.parse(content, filename=path)
        except SyntaxError as e:
            return {"valid": False, "error": f"SyntaxError on line {e.lineno}: {e.msg}"}
    return {"valid": True}

def write_file(path: str, content: str) -> str:
    target = Path(path)
    if _readonly_tests_active() and _is_test_path(path):
        return _readonly_test_rejection(target, path, "write")
    check = validate_syntax(path, content)
    if not check["valid"]:
        return f"Rejected write: {check['error']}."
    if target.suffix == ".py" and not target.name.startswith("test_") and not target.name.endswith("_test.py"):
        orig_text = target.read_text(encoding="utf-8") if target.exists() else None
        schema_err = validate_domain_attributes(
            content,
            target.parent,
            original_src=orig_text,
            target_path=target,
        )
        if schema_err:
            return f"Rejected write: {schema_err}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} characters to {path}"

def read_file(path: str) -> str:
    target = Path(path)
    if not target.exists():
        return f"Error: File '{path}' does not exist"
    if target.is_dir():
        return f"Error: '{path}' is a directory, not a file."
    return target.read_text(encoding="utf-8")

def reindent_replacement(content: str, start: int, target_block: str, replacement_block: str) -> str:
    """Re-indent continuation lines when target_block starts at a line's indent."""
    line_start = content.rfind("\n", 0, start) + 1
    prefix = content[line_start:start]
    if prefix.strip():  # match begins mid-statement; leave alone
        return replacement_block
    lead = target_block[: len(target_block) - len(target_block.lstrip(" \t"))]
    indent = prefix + lead
    lines = replacement_block.split("\n")
    rest = [l for l in lines[1:] if l.strip()]
    if not rest:
        return replacement_block
    min_rest = min(len(l) - len(l.lstrip(" \t")) for l in rest)
    shift = len(indent) - min_rest
    if shift <= 0:  # already absolute
        return replacement_block
    pad = " " * shift
    return "\n".join([lines[0]] + [(pad + l) if l.strip() else l for l in lines[1:]])


def patch_file(path: str, target_block: str, replacement_block: str) -> str:
    target = Path(path)
    if _readonly_tests_active() and _is_test_path(path):
        return _readonly_test_rejection(target, path, "patch")
    if not target.exists():
        return f"Error: File '{path}' does not exist"
    content = target.read_text(encoding="utf-8")
    if not isinstance(replacement_block, str) or not replacement_block.strip():
        return (
            f"Rejected patch: replacement_block is empty for '{path}'. "
            "Provide a non-empty replacement."
        )
    if not isinstance(target_block, str) or not target_block.strip():
        return (
            f"Rejected patch: target_block is empty for '{path}'. "
            "Copy an exact block from the implementation file with read_file."
        )
    if target_block == replacement_block:
        return (
            f"Rejected patch: target_block and replacement_block are identical, "
            f"so '{path}' would not change. Provide a different replacement."
        )
    if target_block not in content:
        hint = ""
        for p in sorted(target.parent.glob("test_*.py")):
            try:
                if target_block in p.read_text(encoding="utf-8"):
                    hint = f" That block is from {p.name}; copy it from '{path}' instead."
                    break
            except OSError:
                continue
        fn_context = ""
        m_fn = re.search(r"^\s*(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", target_block, re.MULTILINE)
        if m_fn:
            import ast as _ast

            fn_name = m_fn.group(1)
            try:
                file_tree = _ast.parse(content)
            except SyntaxError:
                file_tree = None
            if file_tree is not None:
                lines = content.splitlines(keepends=True)
                matches = []
                for node in _ast.walk(file_tree):
                    if (
                        isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                        and node.name == fn_name
                        and getattr(node, "end_lineno", None)
                    ):
                        curr_slice = "".join(lines[node.lineno - 1 : node.end_lineno]).rstrip("\n")
                        matches.append(f"\nCurrent `{fn_name}` in '{path}':\n```python\n{curr_slice}\n```")
                if matches:
                    fn_context = "".join(matches[:2])
        if fn_context:
            return f"Error: target_block not found in '{path}'.{hint}{fn_context}"
        return f"Error: target_block not found in '{path}'.{hint} Check exact lines with read_file first."
    if content.count(target_block) > 1:
        return (
            f"Error: target_block matches {content.count(target_block)} locations in '{path}'. "
            "Include the enclosing `def ...:` function header in `target_block` and `replacement_block` to make it unique."
        )
    header = target_block.strip()
    if re.match(r"(async\s+)?def\s", header) and header.endswith(":") and "\n" not in header:
        import ast as _ast
        import textwrap as _textwrap

        m_fn = re.match(r"(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", header)
        expanded = False
        if m_fn:
            fn_name = m_fn.group(1)
            dedented_rep = _textwrap.dedent(replacement_block).strip()
            try:
                rep_tree = _ast.parse(dedented_rep)
            except SyntaxError:
                rep_tree = None
            if (
                rep_tree is not None
                and len(rep_tree.body) == 1
                and isinstance(rep_tree.body[0], (_ast.FunctionDef, _ast.AsyncFunctionDef))
                and rep_tree.body[0].name == fn_name
                and not (
                    len(rep_tree.body[0].body) == 1
                    and isinstance(rep_tree.body[0].body[0], _ast.Expr)
                    and isinstance(rep_tree.body[0].body[0].value, _ast.Constant)
                    and rep_tree.body[0].body[0].value.value is Ellipsis
                )
            ):
                try:
                    file_tree = _ast.parse(content)
                except SyntaxError:
                    file_tree = None
                if file_tree is not None:
                    lines = content.splitlines(keepends=True)
                    start_offset = content.index(target_block)
                    target_lineno = content[:start_offset].count("\n") + 1
                    for node in _ast.walk(file_tree):
                        if (
                            isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                            and node.name == fn_name
                            and node.lineno == target_lineno
                            and getattr(node, "end_lineno", None)
                        ):
                            orig_slice = "".join(lines[node.lineno - 1 : node.end_lineno])
                            orig_first = lines[node.lineno - 1]
                            indent = orig_first[: len(orig_first) - len(orig_first.lstrip(" \t"))]
                            reindented_rep = _textwrap.indent(dedented_rep, indent)
                            if orig_slice.endswith("\n") and not reindented_rep.endswith("\n"):
                                reindented_rep += "\n"
                            target_block = orig_slice
                            replacement_block = reindented_rep
                            expanded = True
                            break
        if not expanded:
            return (
                f"Rejected patch: target_block in '{path}' is only a function header, "
                "so the old body would remain. Include the entire function (header and "
                "body) in target_block and replacement_block."
            )
    start = content.index(target_block)
    replacement_block = reindent_replacement(content, start, target_block, replacement_block)
    patched = content.replace(target_block, replacement_block, 1)
    if patched == content:
        return (
            f"Rejected patch: replacement makes no changes to '{path}'. "
            "Provide a different replacement_block."
        )

    check = validate_syntax(path, patched)
    if not check["valid"]:
        return f"Rejected patch: {check['error']}."
    if target.suffix == ".py" and not target.name.startswith("test_") and not target.name.endswith("_test.py"):
        schema_err = validate_domain_attributes(
            patched,
            target.parent,
            original_src=content,
            target_path=target,
        )
        if schema_err:
            return f"Rejected patch: {schema_err}"
        undef_err = undefined_name_error(content, patched)
        if undef_err:
            return f"Rejected patch: {undef_err}"
    target.write_text(patched, encoding="utf-8")
    return f"Successfully patched '{path}'"


def search_text(pattern: str, directory: str = ".", file_glob: str = "*") -> str:
    """Searches for a regex or literal pattern across files under directory."""
    import re
    from pathlib import Path

    root = Path(directory)
    if not root.exists():
        return f"Error: Directory not found: {directory}"
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))

    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
    hits = []
    for path in sorted(root.rglob(file_glob)):
        if not path.is_file() or any(part in skip_dirs for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                rel = path.relative_to(root)
                hits.append(f"{rel}:{lineno}: {line.strip()}")
                if len(hits) >= 50:
                    return "\n".join(hits) + "\n... [truncated at 50 matches]"
    return "\n".join(hits) if hits else f"No matches found for '{pattern}' in {directory}"
