"""AST-based domain class attribute validator for candidate Python patches."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set


def collect_class_schemas(sources: List[str]) -> Dict[str, Set[str]]:
    """Extract {ClassName: {attr1, attr2, ...}} from dataclasses, annotations, and __init__."""
    schemas: Dict[str, Set[str]] = {}
    for src in sources:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            attrs = schemas.setdefault(node.name, set())
            for item in node.body:
                # Dataclass / typed class attributes: `tokens: float`
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    attrs.add(item.target.id)
                # Class-level assignments: `DEFAULT_TTL = 30`
                elif isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name):
                            attrs.add(t.id)
                # Methods / properties / __init__ `self.x = ...`
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    attrs.add(item.name)
                    if item.name == "__init__":
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Assign):
                                for t in sub.targets:
                                    if (
                                        isinstance(t, ast.Attribute)
                                        and isinstance(t.value, ast.Name)
                                        and t.value.id == "self"
                                    ):
                                        attrs.add(t.attr)
                            elif (
                                isinstance(sub, ast.AnnAssign)
                                and isinstance(sub.target, ast.Attribute)
                                and isinstance(sub.target.value, ast.Name)
                                and sub.target.value.id == "self"
                            ):
                                attrs.add(sub.target.attr)
    return schemas


def collect_return_types(sources: List[str]) -> Dict[str, str]:
    """Extract {func_or_method_name: ReturnTypeName} from function return annotations."""
    ret_types: Dict[str, str] = {}
    for src in sources:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(
                node.returns, ast.Name
            ):
                ret_types[node.name] = node.returns.id
    return ret_types


def validate_domain_attributes(
    candidate_src: str,
    workspace_dir: Optional[str | Path] = None,
) -> Optional[str]:
    """Return an error message if `candidate_src` accesses an unknown attribute on a known domain class."""
    try:
        cand_tree = ast.parse(candidate_src)
    except SyntaxError:
        return None

    sources: List[str] = [candidate_src]
    if workspace_dir:
        ws = Path(workspace_dir)
        if ws.is_dir():
            for py_file in sorted(ws.rglob("*.py")):
                if ".venv" in py_file.parts or "__pycache__" in py_file.parts:
                    continue
                try:
                    sources.append(py_file.read_text(encoding="utf-8"))
                except OSError:
                    continue

    schemas = collect_class_schemas(sources)
    if not schemas:
        return None
    ret_types = collect_return_types(sources)

    for node in ast.walk(cand_tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        var_types: Dict[str, str] = {}
        # 1. Parameter annotations: `def foo(bucket: BucketRecord)`
        for arg in node.args.args + node.args.kwonlyargs:
            if isinstance(arg.annotation, ast.Name) and arg.annotation.id in schemas:
                var_types[arg.arg] = arg.annotation.id
        # 2. Local variable bindings: `rec = BucketRecord(...)` or `rec = store.get_or_create(...)`
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                lhs = sub.targets[0].id
                rhs = sub.value
                if isinstance(rhs, ast.Call):
                    if isinstance(rhs.func, ast.Name) and rhs.func.id in schemas:
                        var_types[lhs] = rhs.func.id
                    elif isinstance(rhs.func, ast.Attribute) and rhs.func.attr in ret_types:
                        rtype = ret_types[rhs.func.attr]
                        if rtype in schemas:
                            var_types[lhs] = rtype
            elif (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Name)
                and isinstance(sub.annotation, ast.Name)
                and sub.annotation.id in schemas
            ):
                var_types[sub.target.id] = sub.annotation.id

        # 3. Validate attribute reads/writes on typed variables
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                var_name = sub.value.id
                cls_name = var_types.get(var_name)
                if cls_name and sub.attr not in schemas[cls_name]:
                    valid = ", ".join(sorted(a for a in schemas[cls_name] if not a.startswith("__")))
                    return (
                        f"Unknown attribute '{var_name}.{sub.attr}' on '{cls_name}' "
                        f"(line {getattr(sub, 'lineno', '?')}). Valid '{cls_name}' attributes: [{valid}]."
                    )
    return None
