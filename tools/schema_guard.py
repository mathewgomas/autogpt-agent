"""AST-based cross-module object-contract extraction, prompt formatting, and validation."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def collect_class_schemas(sources: List[str]) -> Dict[str, Set[str]]:
    """Extract {ClassName: {attr_or_method, ...}} from dataclasses, annotations, and __init__."""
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
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    attrs.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name):
                            attrs.add(t.id)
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
    """Extract {func_or_method_name: ReturnTypeName} from return type annotations."""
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


def _infer_rhs_type(
    rhs: Optional[ast.AST],
    schemas: Dict[str, Set[str]],
    ret_types: Dict[str, str],
    param_types: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    if isinstance(rhs, ast.IfExp):
        return (
            _infer_rhs_type(rhs.body, schemas, ret_types, param_types)
            or _infer_rhs_type(rhs.orelse, schemas, ret_types, param_types)
        )
    if isinstance(rhs, ast.Name) and param_types and rhs.id in param_types:
        return param_types[rhs.id]
    if not isinstance(rhs, ast.Call):
        return None
    if isinstance(rhs.func, ast.Name) and rhs.func.id in schemas:
        return rhs.func.id
    if isinstance(rhs.func, ast.Attribute) and rhs.func.attr in ret_types:
        rtype = ret_types[rhs.func.attr]
        if rtype in schemas:
            return rtype
    return None


def collect_self_attr_types(
    sources: List[str],
    schemas: Dict[str, Set[str]],
    ret_types: Dict[str, str],
) -> Dict[str, Dict[str, str]]:
    """Extract {EnclosingClass: {self_attr: ConcreteTypeName}} from class bodies and __init__."""
    self_types: Dict[str, Dict[str, str]] = {}
    for src in sources:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            attr_map = self_types.setdefault(node.name, {})
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and isinstance(item.annotation, ast.Name)
                    and item.annotation.id in schemas
                ):
                    attr_map[item.target.id] = item.annotation.id
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__":
                    param_types: Dict[str, str] = {}
                    for arg in item.args.args + item.args.kwonlyargs:
                        if isinstance(arg.annotation, ast.Name) and arg.annotation.id in schemas:
                            param_types[arg.arg] = arg.annotation.id
                    for sub in ast.walk(item):
                        if (
                            isinstance(sub, ast.AnnAssign)
                            and isinstance(sub.target, ast.Attribute)
                            and isinstance(sub.target.value, ast.Name)
                            and sub.target.value.id == "self"
                            and isinstance(sub.annotation, ast.Name)
                            and sub.annotation.id in schemas
                        ):
                            attr_map[sub.target.attr] = sub.annotation.id
                        elif isinstance(sub, ast.Assign):
                            inferred = _infer_rhs_type(sub.value, schemas, ret_types, param_types)
                            if inferred:
                                for t in sub.targets:
                                    if (
                                        isinstance(t, ast.Attribute)
                                        and isinstance(t.value, ast.Name)
                                        and t.value.id == "self"
                                    ):
                                        attr_map[t.attr] = inferred
    return self_types


def _load_workspace_sources(
    candidate_src: str,
    workspace_dir: Optional[str | Path],
    exclude_path: Optional[str | Path] = None,
) -> List[str]:
    sources: List[str] = [candidate_src]
    excl = Path(exclude_path).resolve() if exclude_path else None
    if workspace_dir:
        ws = Path(workspace_dir)
        if ws.is_dir():
            for py_file in sorted(ws.rglob("*.py")):
                if ".venv" in py_file.parts or "__pycache__" in py_file.parts:
                    continue
                if excl is not None and py_file.resolve() == excl:
                    continue
                try:
                    sources.append(py_file.read_text(encoding="utf-8"))
                except OSError:
                    continue
    return sources


def _collect_attr_pairs(src: Optional[str]) -> Set[Tuple[str, str]]:
    """Collect (receiver_repr, attr_name) pairs present in `src` for diff-aware filtering."""
    if not src:
        return set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    pairs: Set[Tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                pairs.add((node.value.id, node.attr))
            elif (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
            ):
                pairs.add((f"self.{node.value.attr}", node.attr))
    return pairs


def _resolve_function_receivers(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_cls: Optional[str],
    schemas: Dict[str, Set[str]],
    ret_types: Dict[str, str],
    self_attr_types: Dict[str, Dict[str, str]],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    var_types: Dict[str, str] = {}
    self_attrs = dict(self_attr_types.get(enclosing_cls or "", {}))

    for arg in fn_node.args.args + fn_node.args.kwonlyargs:
        if isinstance(arg.annotation, ast.Name) and arg.annotation.id in schemas:
            var_types[arg.arg] = arg.annotation.id

    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            lhs = sub.targets[0].id
            inferred = _infer_rhs_type(sub.value, schemas, ret_types)
            if inferred:
                var_types[lhs] = inferred
        elif (
            isinstance(sub, ast.AnnAssign)
            and isinstance(sub.target, ast.Name)
            and isinstance(sub.annotation, ast.Name)
            and sub.annotation.id in schemas
        ):
            var_types[sub.target.id] = sub.annotation.id

    return var_types, self_attrs


def format_object_contracts(
    target_src: str,
    workspace_dir: Optional[str | Path] = None,
    fn_name: Optional[str] = None,
) -> str:
    """Format resolved receiver object contracts (attributes & methods) for repair prompts."""
    try:
        tree = ast.parse(target_src)
    except SyntaxError:
        return ""
    sources = _load_workspace_sources(target_src, workspace_dir)
    schemas = collect_class_schemas(sources)
    if not schemas:
        return ""
    ret_types = collect_return_types(sources)
    self_attr_types = collect_self_attr_types(sources, schemas, ret_types)

    contracts: Dict[str, str] = {}
    short_fn = fn_name.rsplit(".", 1)[-1] if fn_name else None

    def _visit(node: ast.AST, enclosing_cls: Optional[str] = None) -> None:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                _visit(item, node.name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if short_fn and node.name != short_fn:
                return
            var_types, self_attrs = _resolve_function_receivers(
                node, enclosing_cls, schemas, ret_types, self_attr_types
            )
            for attr_name, cls_name in sorted(self_attrs.items()):
                members = ", ".join(sorted(a for a in schemas[cls_name] if not a.startswith("__")))
                contracts[f"self.{attr_name}"] = f"self.{attr_name}: {cls_name} -> valid members: [{members}]"
            for var_name, cls_name in sorted(var_types.items()):
                members = ", ".join(sorted(a for a in schemas[cls_name] if not a.startswith("__")))
                contracts[var_name] = f"{var_name}: {cls_name} -> valid members: [{members}]"

    for top in tree.body:
        _visit(top, None)

    if not contracts:
        return ""
    lines = ["Resolved receiver object contracts (do NOT invent attributes or methods outside these):"]
    lines.extend(f"- {line}" for line in contracts.values())
    return "\n".join(lines)


def validate_domain_attributes(
    candidate_src: str,
    workspace_dir: Optional[str | Path] = None,
    *,
    original_src: Optional[str] = None,
    target_path: Optional[str | Path] = None,
) -> Optional[str]:
    """Return an error if `candidate_src` introduces an unknown attribute/method on a resolved receiver."""
    try:
        cand_tree = ast.parse(candidate_src)
    except SyntaxError:
        return None

    sources = _load_workspace_sources(candidate_src, workspace_dir, exclude_path=target_path)
    schemas = collect_class_schemas(sources)
    if not schemas:
        return None
    ret_types = collect_return_types(sources)
    self_attr_types = collect_self_attr_types(sources, schemas, ret_types)
    baseline_pairs = _collect_attr_pairs(original_src)

    def _check_func(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        enclosing_cls: Optional[str],
    ) -> Optional[str]:
        var_types, self_attrs = _resolve_function_receivers(
            fn_node, enclosing_cls, schemas, ret_types, self_attr_types
        )
        for sub in ast.walk(fn_node):
            if not isinstance(sub, ast.Attribute):
                continue
            # Case A: `var.attr`
            if isinstance(sub.value, ast.Name):
                var_name = sub.value.id
                if baseline_pairs and (var_name, sub.attr) in baseline_pairs:
                    continue
                cls_name = var_types.get(var_name)
                if cls_name and sub.attr not in schemas[cls_name]:
                    valid = ", ".join(sorted(a for a in schemas[cls_name] if not a.startswith("__")))
                    return (
                        f"Unknown attribute '{var_name}.{sub.attr}' on '{cls_name}' "
                        f"(line {getattr(sub, 'lineno', '?')}). Valid '{cls_name}' members: [{valid}]."
                    )
            # Case B: `self.attr.member`
            elif (
                isinstance(sub.value, ast.Attribute)
                and isinstance(sub.value.value, ast.Name)
                and sub.value.value.id == "self"
            ):
                attr_name = sub.value.attr
                if baseline_pairs and (f"self.{attr_name}", sub.attr) in baseline_pairs:
                    continue
                cls_name = self_attrs.get(attr_name)
                if cls_name and sub.attr not in schemas[cls_name]:
                    valid = ", ".join(sorted(a for a in schemas[cls_name] if not a.startswith("__")))
                    return (
                        f"Unknown member 'self.{attr_name}.{sub.attr}' on '{cls_name}' "
                        f"(line {getattr(sub, 'lineno', '?')}). Valid '{cls_name}' members: [{valid}]."
                    )
        return None

    for top in cand_tree.body:
        if isinstance(top, ast.ClassDef):
            for item in top.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    err = _check_func(item, top.name)
                    if err:
                        return err
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            err = _check_func(top, None)
            if err:
                return err
    return None
