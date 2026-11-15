import ast
from pathlib import Path
from typing import Any, Dict, List


def index_python_file(path: str) -> Dict[str, Any]:
    """Extracts top-level classes, functions, constants, and imports from a Python file via AST."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return {"error": f"File '{path}' does not exist."}

    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except Exception as exc:
        return {"error": f"Failed to parse '{path}': {exc}"}

    classes: List[str] = []
    functions: List[str] = []
    constants: List[str] = []
    imports: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            functions.append(f"{node.name}({', '.join(args)})")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    constants.append(target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    return {
        "file": str(file_path),
        "classes": classes,
        "functions": functions,
        "constants": constants,
        "imports": sorted(set(imports)),
    }


def format_repo_digest(paths: List[str]) -> str:
    """Builds a compact AST symbol digest across multiple Python files."""
    sections: List[str] = []
    for p in paths:
        info = index_python_file(p)
        if "error" in info:
            sections.append(f"{Path(p).name}: {info['error']}")
            continue
        lines = [f"{Path(p).name}"]
        if info["classes"]:
            lines.append("  Classes: " + ", ".join(info["classes"]))
        if info["functions"]:
            lines.append("  Functions:\n    " + "\n    ".join(info["functions"]))
        if info["constants"]:
            lines.append("  Variables: " + ", ".join(info["constants"]))
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
