"""Read-only repository dependency graph, call-relationship summary, and failure-relevance ranking."""
from __future__ import annotations

import ast
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tools.symbols import Symbol, list_symbols, resolve_symbol

SKIP_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
}


@dataclass(frozen=True)
class ImportBinding:
    local_name: str
    target_module: str                   # workspace-relative POSIX path, e.g. "billing/tax.py"
    target_symbol: Optional[str] = None  # symbol name inside target_module, or None for module import


@dataclass(frozen=True)
class CallEdge:
    caller_module: str
    caller_symbol: str
    callee_module: str
    callee_symbol: str
    line: int


@dataclass(frozen=True)
class RankedModule:
    module: str
    score: float
    reasons: Tuple[str, ...]


@dataclass
class RepoGraph:
    root: str
    modules: List[str]
    imports_of: Dict[str, List[str]]
    imported_by: Dict[str, List[str]]
    defined_symbols: Dict[str, List[Symbol]]
    defined_classes: Dict[str, List[str]]
    import_bindings: Dict[str, Dict[str, ImportBinding]]
    syntax_errors: Dict[str, str] = field(default_factory=dict)
    defined_assignments: Dict[str, List[str]] = field(default_factory=dict)


def _is_test_module(rel_posix: str) -> bool:
    p = Path(rel_posix)
    name = p.name
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "tests" in p.parts
    )


def _discover_python_files(root: Path, files: Optional[Sequence[str]] = None) -> List[str]:
    if files is not None:
        discovered: Set[str] = set()
        for f in files:
            cand = (root / f).resolve()
            try:
                rel = cand.relative_to(root)
            except ValueError:
                continue
            if not cand.is_file() or cand.suffix != ".py":
                continue
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            discovered.add(rel.as_posix())
        return sorted(discovered)

    discovered_all: List[str] = []
    for p in sorted(root.rglob("*.py")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        discovered_all.append(rel.as_posix())
    return discovered_all


def _module_candidates_for_dotted(
    dotted: str, known_modules: Set[str]
) -> List[str]:
    """Resolve an absolute dotted module path to workspace-relative .py paths."""
    if not dotted:
        return []
    parts = dotted.split(".")
    rel_stem = "/".join(parts)
    exact_hits: List[str] = []
    for suffix in (f"{rel_stem}.py", f"{rel_stem}/__init__.py"):
        if suffix in known_modules and suffix not in exact_hits:
            exact_hits.append(suffix)
    if exact_hits:
        return exact_hits

    if len(parts) == 1:
        suffix_hits = sorted(
            m for m in known_modules if m.endswith(f"/{parts[0]}.py")
        )
        if len(suffix_hits) == 1:
            return suffix_hits
    return []


def _resolve_relative_module(
    importer: str, level: int, module: Optional[str], known_modules: Set[str]
) -> List[str]:
    """Resolve relative import (`level >= 1`) from `importer` to workspace module paths."""
    importer_parts = Path(importer).parts
    pkg_parts = list(importer_parts[:-1])
    up = level - 1
    if up > len(pkg_parts):
        return []
    base_parts = pkg_parts[: len(pkg_parts) - up]
    target_parts = base_parts + module.split(".") if module else base_parts

    if not target_parts:
        return []
    rel_stem = "/".join(target_parts)
    hits: List[str] = []
    for candidate in (f"{rel_stem}.py", f"{rel_stem}/__init__.py"):
        if candidate in known_modules and candidate not in hits:
            hits.append(candidate)
    return hits


def build_module_dependency_graph(
    cwd: str, files: Optional[Sequence[str]] = None
) -> RepoGraph:
    """Build a read-only module dependency graph and internal import-binding index."""
    root = Path(cwd).resolve()
    candidates = _discover_python_files(root, files=files)

    parsed_trees: Dict[str, ast.AST] = {}
    syntax_errors: Dict[str, str] = {}
    defined_symbols: Dict[str, List[Symbol]] = {}
    defined_classes: Dict[str, List[str]] = {}
    defined_assignments: Dict[str, List[str]] = {}

    for rel in candidates:
        try:
            src = (root / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            syntax_errors[rel] = f"{exc.msg} (line {exc.lineno})"
            continue
        except (OSError, UnicodeDecodeError) as exc:
            syntax_errors[rel] = str(exc)
            continue

        parsed_trees[rel] = tree
        defined_symbols[rel] = list_symbols(src)
        defined_classes[rel] = [
            n.name for n in tree.body if isinstance(n, ast.ClassDef)
        ]
        mod_assigns: List[str] = []
        for n in tree.body:
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in mod_assigns:
                        mod_assigns.append(tgt.id)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                if n.target.id not in mod_assigns:
                    mod_assigns.append(n.target.id)
        defined_assignments[rel] = mod_assigns

    modules = sorted(parsed_trees.keys())
    known_modules = set(modules)

    imports_of: Dict[str, List[str]] = {m: [] for m in modules}
    imported_by: Dict[str, List[str]] = {m: [] for m in modules}
    import_bindings: Dict[str, Dict[str, ImportBinding]] = {m: {} for m in modules}

    def _add_dep(src_mod: str, dst_mod: str) -> None:
        if dst_mod == src_mod or dst_mod not in known_modules:
            return
        if dst_mod not in imports_of[src_mod]:
            imports_of[src_mod].append(dst_mod)
        if src_mod not in imported_by[dst_mod]:
            imported_by[dst_mod].append(src_mod)

    for rel in modules:
        tree = parsed_trees[rel]
        bindings = import_bindings[rel]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    matches = _module_candidates_for_dotted(alias.name, known_modules)
                    local_name = alias.asname or alias.name.split(".")[0]
                    for m in matches:
                        _add_dep(rel, m)
                    if len(matches) == 1:
                        bindings[local_name] = ImportBinding(
                            local_name=local_name,
                            target_module=matches[0],
                            target_symbol=None,
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base_matches = _resolve_relative_module(
                        rel, node.level, node.module, known_modules
                    )
                else:
                    base_matches = _module_candidates_for_dotted(
                        node.module or "", known_modules
                    )

                for alias in node.names:
                    if alias.name == "*":
                        for m in base_matches:
                            _add_dep(rel, m)
                        continue

                    local_name = alias.asname or alias.name
                    sub_dotted = (
                        f"{node.module}.{alias.name}" if node.module else alias.name
                    )
                    sub_matches = (
                        _resolve_relative_module(rel, node.level, sub_dotted, known_modules)
                        if node.level > 0
                        else _module_candidates_for_dotted(sub_dotted, known_modules)
                    )
                    if sub_matches:
                        for m in sub_matches:
                            _add_dep(rel, m)
                        if len(sub_matches) == 1:
                            bindings[local_name] = ImportBinding(
                                local_name=local_name,
                                target_module=sub_matches[0],
                                target_symbol=None,
                            )
                        continue

                    for m in base_matches:
                        _add_dep(rel, m)
                    if len(base_matches) == 1:
                        bindings[local_name] = ImportBinding(
                            local_name=local_name,
                            target_module=base_matches[0],
                            target_symbol=alias.name,
                        )

    for m in modules:
        imports_of[m].sort()
        imported_by[m].sort()

    return RepoGraph(
        root=str(root),
        modules=modules,
        imports_of=imports_of,
        imported_by=imported_by,
        defined_symbols=defined_symbols,
        defined_classes=defined_classes,
        import_bindings=import_bindings,
        syntax_errors=syntax_errors,
        defined_assignments=defined_assignments,
    )


def _bfs_neighbors(
    adjacency: Dict[str, List[str]], start: str
) -> Dict[str, List[str]]:
    if start not in adjacency:
        return {"direct": [], "transitive": []}
    direct = sorted(adjacency.get(start, []))
    visited: Set[str] = {start}
    ordered: List[str] = []
    queue: deque[str] = deque(direct)
    for node in direct:
        visited.add(node)
    while queue:
        curr = queue.popleft()
        ordered.append(curr)
        for nxt in sorted(adjacency.get(curr, [])):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return {"direct": direct, "transitive": ordered}


def transitive_dependencies(graph: RepoGraph, module: str) -> Dict[str, List[str]]:
    """Return deterministic direct and transitive upstream modules imported by `module`."""
    return _bfs_neighbors(graph.imports_of, module)


def transitive_dependents(graph: RepoGraph, module: str) -> Dict[str, List[str]]:
    """Return deterministic direct and transitive downstream modules that import `module`."""
    return _bfs_neighbors(graph.imported_by, module)


def _resolve_target_symbol(
    graph: RepoGraph, target_module: str, symbol_name: str
) -> Optional[str]:
    """Resolve `symbol_name` to a canonical function/method qualname or class name in `target_module`."""
    root = Path(graph.root)
    try:
        src = (root / target_module).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    sym, ambiguous = resolve_symbol(src, symbol_name)
    if sym is not None and not ambiguous:
        return sym.qualname
    if symbol_name in graph.defined_classes.get(target_module, []):
        return symbol_name
    return None


def summarize_call_relationships(
    cwd: str,
    graph: Optional[RepoGraph] = None,
    files: Optional[Sequence[str]] = None,
) -> List[CallEdge]:
    """Summarize cross-module function, class instantiation, and method call edges."""
    repo = graph if graph is not None else build_module_dependency_graph(cwd, files=files)
    edges: List[CallEdge] = []
    seen: Set[Tuple[str, str, str, str, int]] = set()

    for rel in repo.modules:
        bindings = repo.import_bindings.get(rel, {})
        if not bindings:
            continue
        symbols = repo.defined_symbols.get(rel, [])
        if not symbols:
            continue

        class_attr_instances: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for sym in symbols:
            if "." not in sym.qualname:
                continue
            cls_owner = sym.qualname.split(".", 1)[0]
            for node in ast.walk(sym.node):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    if isinstance(node.value.func, ast.Name) and node.value.func.id in bindings:
                        b = bindings[node.value.func.id]
                        if b.target_symbol and b.target_symbol in repo.defined_classes.get(b.target_module, []):
                            for tgt in node.targets:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                ):
                                    class_attr_instances[(cls_owner, tgt.attr)] = (
                                        b.target_module,
                                        b.target_symbol,
                                    )

        for sym in symbols:
            cls_owner = sym.qualname.split(".", 1)[0] if "." in sym.qualname else ""
            local_instances: Dict[str, Tuple[str, str]] = {}
            for node in ast.walk(sym.node):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    if isinstance(node.value.func, ast.Name) and node.value.func.id in bindings:
                        b = bindings[node.value.func.id]
                        if b.target_symbol and b.target_symbol in repo.defined_classes.get(b.target_module, []):
                            for tgt in node.targets:
                                if isinstance(tgt, ast.Name):
                                    local_instances[tgt.id] = (b.target_module, b.target_symbol)

            for node in ast.walk(sym.node):
                if not isinstance(node, ast.Call):
                    continue
                callee_mod: Optional[str] = None
                callee_sym: Optional[str] = None

                if isinstance(node.func, ast.Name) and node.func.id in bindings:
                    b = bindings[node.func.id]
                    if b.target_symbol:
                        resolved = _resolve_target_symbol(repo, b.target_module, b.target_symbol)
                        if resolved:
                            callee_mod, callee_sym = b.target_module, resolved
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    recv = node.func.value.id
                    attr = node.func.attr
                    if recv in bindings:
                        b = bindings[recv]
                        if b.target_symbol is None:
                            resolved = _resolve_target_symbol(repo, b.target_module, attr)
                            if resolved:
                                callee_mod, callee_sym = b.target_module, resolved
                        else:
                            resolved = _resolve_target_symbol(
                                repo, b.target_module, f"{b.target_symbol}.{attr}"
                            )
                            if resolved:
                                callee_mod, callee_sym = b.target_module, resolved
                    elif recv in local_instances:
                        inst_mod, inst_cls = local_instances[recv]
                        resolved = _resolve_target_symbol(
                            repo, inst_mod, f"{inst_cls}.{attr}"
                        )
                        if resolved:
                            callee_mod, callee_sym = inst_mod, resolved
                elif (
                    cls_owner
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Attribute)
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == "self"
                ):
                    inst_info = class_attr_instances.get((cls_owner, node.func.value.attr))
                    if inst_info:
                        inst_mod, inst_cls = inst_info
                        resolved = _resolve_target_symbol(
                            repo, inst_mod, f"{inst_cls}.{node.func.attr}"
                        )
                        if resolved:
                            callee_mod, callee_sym = inst_mod, resolved

                if callee_mod and callee_sym:
                    key = (rel, sym.qualname, callee_mod, callee_sym, node.lineno)
                    if key not in seen:
                        seen.add(key)
                        edges.append(
                            CallEdge(
                                caller_module=rel,
                                caller_symbol=sym.qualname,
                                callee_module=callee_mod,
                                callee_symbol=callee_sym,
                                line=node.lineno,
                            )
                        )

    edges.sort(key=lambda e: (e.caller_module, e.line, e.caller_symbol, e.callee_module, e.callee_symbol))
    return edges


def _extract_failure_signals(failure: str) -> Tuple[Set[str], Set[str]]:
    """Extract mentioned file paths and candidate function/test symbol names from pytest output."""
    fail_section = failure.split("= FAILURES =", 1)[-1]
    mentioned_paths: Set[str] = set()
    for m in re.finditer(r"([A-Za-z0-9_./\\-]+\.py):\d+", fail_section):
        mentioned_paths.add(Path(m.group(1)).as_posix())
    for m in re.finditer(r"FAILED\s+([^\s:]+\.py)", fail_section):
        mentioned_paths.add(Path(m.group(1)).as_posix())

    symbol_names: Set[str] = set()
    for m in re.finditer(r"FAILED\s+[^\s:]+::test_([A-Za-z0-9_]+)", fail_section):
        symbol_names.add(m.group(1))
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", fail_section):
        name = m.group(1)
        if not name.startswith("test_") and name not in {"assert", "len", "round", "int", "float", "str", "list", "dict", "set"}:
            symbol_names.add(name)
    for m in re.finditer(r"NameError:\s*name\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+is\s+not\s+defined", fail_section):
        symbol_names.add(m.group(1))
    return mentioned_paths, symbol_names


def rank_relevant_modules(
    graph: RepoGraph,
    call_edges: Sequence[CallEdge],
    failure: str,
) -> List[RankedModule]:
    """Rank non-test workspace modules by failure evidence, call graph, and dependency distance."""
    mentioned_paths, symbol_names = _extract_failure_signals(failure or "")
    impl_modules = [m for m in graph.modules if not _is_test_module(m)]

    mod_symbol_names: Dict[str, Set[str]] = {
        m: (
            {s.name for s in graph.defined_symbols.get(m, [])}
            | set(graph.defined_classes.get(m, []))
            | set(graph.defined_assignments.get(m, []))
        )
        for m in impl_modules
    }

    seed_modules: Set[str] = set()
    for m in impl_modules:
        if m in mentioned_paths or any(mp.endswith("/" + m) or m.endswith("/" + mp) for mp in mentioned_paths):
            seed_modules.add(m)
        if mod_symbol_names[m] & symbol_names:
            seed_modules.add(m)

    upstream_dist: Dict[str, int] = {}
    q: deque[Tuple[str, int]] = deque((s, 0) for s in sorted(seed_modules))
    while q:
        curr, d = q.popleft()
        if curr in upstream_dist and upstream_dist[curr] <= d:
            continue
        upstream_dist[curr] = d
        for dep in graph.imports_of.get(curr, []):
            if dep in mod_symbol_names and (dep not in upstream_dist or upstream_dist[dep] > d + 1):
                q.append((dep, d + 1))

    callee_counts: Dict[str, int] = {m: 0 for m in impl_modules}
    caller_counts: Dict[str, int] = {m: 0 for m in impl_modules}
    for edge in call_edges:
        if edge.callee_module in callee_counts and edge.caller_module in seed_modules:
            callee_counts[edge.callee_module] += 1
        if edge.caller_module in caller_counts and edge.callee_module in seed_modules:
            caller_counts[edge.caller_module] += 1

    ranked: List[RankedModule] = []
    for m in impl_modules:
        score = 0.0
        reasons: List[str] = []

        if m in mentioned_paths or any(mp.endswith("/" + m) or m.endswith("/" + mp) for mp in mentioned_paths):
            score += 4.0
            reasons.append("mentioned in failing traceback")

        matched_syms = sorted(mod_symbol_names[m] & symbol_names)
        if matched_syms:
            score += 3.0 * len(matched_syms)
            reasons.append(f"defines failing symbol(s): {', '.join(matched_syms)}")

        down_dependents = [
            dep for dep in graph.imported_by.get(m, []) if dep in seed_modules and dep != m
        ]
        if down_dependents and m in seed_modules:
            score += 2.5
            reasons.append(f"upstream callee of failing module(s): {', '.join(sorted(down_dependents))}")

        if m in upstream_dist and upstream_dist[m] > 0:
            dist = upstream_dist[m]
            score += round(2.0 / dist, 3)
            reasons.append(f"transitive upstream dependency (distance {dist})")

        if callee_counts[m] > 0:
            score += 1.5 * callee_counts[m]
            reasons.append(f"called {callee_counts[m]} time(s) by implicated module(s)")

        if caller_counts[m] > 0:
            score += 0.5 * caller_counts[m]
            reasons.append(f"calls {caller_counts[m]} implicated callee(s)")

        if not reasons:
            reasons.append("no direct failure or dependency signal")

        ranked.append(RankedModule(module=m, score=round(score, 3), reasons=tuple(reasons)))

    ranked.sort(key=lambda r: (-r.score, r.module))
    return ranked


@dataclass(frozen=True)
class RepairPlan:
    primary_target: Optional[str]
    ordered_targets: Tuple[RankedModule, ...]
    impacted_context: str
    verification_steps: Tuple[str, ...]


def _order_targets_callee_first(
    graph: RepoGraph,
    ranked_targets: Sequence[RankedModule],
) -> List[RankedModule]:
    """Order implicated modules so upstream callees appear before downstream callers (cycle-safe)."""
    by_mod = {r.module: r for r in ranked_targets}
    target_set = set(by_mod.keys())
    in_degree: Dict[str, int] = {m: 0 for m in target_set}
    dependents_map: Dict[str, List[str]] = {m: [] for m in target_set}

    # Edge dep -> mod means `dep` must be repaired before `mod` (since `mod` imports `dep`)
    for mod in target_set:
        for dep in graph.imports_of.get(mod, []):
            if dep in target_set and dep != mod:
                in_degree[mod] += 1
                dependents_map[dep].append(mod)

    ready = sorted(
        [m for m, deg in in_degree.items() if deg == 0],
        key=lambda m: (-by_mod[m].score, m),
    )
    ordered: List[RankedModule] = []
    visited: Set[str] = set()

    while ready:
        curr = ready.pop(0)
        if curr in visited:
            continue
        visited.add(curr)
        ordered.append(by_mod[curr])
        for nxt in dependents_map[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0 and nxt not in visited:
                ready.append(nxt)
                ready.sort(key=lambda m: (-by_mod[m].score, m))

    # Break any remaining cycle deterministically by highest score then module name
    remaining = sorted(
        [by_mod[m] for m in target_set if m not in visited],
        key=lambda r: (-r.score, r.module),
    )
    ordered.extend(remaining)
    return ordered


def _extract_implicated_definitions(
    cwd: str,
    module_rel: str,
    failure: str,
    max_chars: int = 380,
) -> List[str]:
    """Extract top-level module constants and implicated function snippets from a ranked module."""
    if max_chars <= 40 or not cwd or not module_rel:
        return []
    mod_path = Path(cwd) / module_rel
    try:
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []

    src_lines = src.splitlines()
    snippets: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            seg = "\n".join(src_lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
            if seg and len(seg) <= 220:
                snippets.append(seg)
        elif isinstance(node, ast.FunctionDef):
            if re.search(rf"\b{re.escape(node.name)}\b", failure):
                seg = "\n".join(src_lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
                if seg and len(seg) <= 260:
                    snippets.append(seg)

    if not snippets:
        return []

    out: List[str] = [f"Key definitions in {module_rel}:"]
    used = len(out[0])
    for snip in snippets:
        for ln in snip.splitlines():
            line = f"  {ln}"
            if used + len(line) + 1 > max_chars:
                return out if len(out) > 1 else []
            out.append(line)
            used += len(line) + 1
    return out if len(out) > 1 else []


def _scope_line(cwd: str, target: str, max_names: int = 12) -> str:
    """Name the symbols callable in the edit target without a new import."""
    import os
    if not cwd or not target:
        return ""
    rel = os.path.relpath(target, cwd) if os.path.isabs(target) else target
    rel = os.path.normpath(rel).replace(os.sep, "/")
    try:
        tree = ast.parse((Path(cwd) / rel).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return ""
    names: List[str] = []

    def add(n: str) -> None:
        if n and n not in names:
            names.append(n)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            add(node.target.id)
        elif isinstance(node, ast.Import):
            for a in node.names:
                add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    add(a.asname or a.name)
    if not names:
        return ""
    shown = ", ".join(names[:max_names]) + (", ..." if len(names) > max_names else "")
    return (
        f"Names defined or imported in {rel}: {shown}. "
        "A function from another module is callable here only after you import it."
    )


def _unused_callee_param_notes(
    cwd: str,
    edges: Sequence[CallEdge],
    max_notes: int = 3,
) -> List[str]:
    """Flag non-self/cls parameters accepted by cross-module callees but never referenced in their bodies."""
    if not cwd or not edges:
        return []
    root = Path(cwd)
    parsed_cache: Dict[str, Optional[ast.AST]] = {}
    notes: List[str] = []
    seen: Set[Tuple[str, str, str]] = set()

    for e in edges:
        if e.callee_module not in parsed_cache:
            try:
                parsed_cache[e.callee_module] = ast.parse(
                    (root / e.callee_module).read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError, SyntaxError):
                parsed_cache[e.callee_module] = None
        tree = parsed_cache[e.callee_module]
        if tree is None:
            continue

        parts = e.callee_symbol.split(".")
        target_fn: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
        if len(parts) == 2:
            cls_name, fn_name = parts
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == cls_name:
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == fn_name:
                            target_fn = sub
                            break
        elif len(parts) == 1:
            fn_name = parts[0]
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
                    target_fn = node
                    break

        if target_fn is None:
            continue

        all_args = [
            a.arg
            for a in (
                list(target_fn.args.posonlyargs)
                + list(target_fn.args.args)
                + list(target_fn.args.kwonlyargs)
            )
            if a.arg not in {"self", "cls"} and not a.arg.startswith("_")
        ]
        if not all_args:
            continue

        # Exclude docstring expression from body name scan
        body_nodes = list(target_fn.body)
        if (
            body_nodes
            and isinstance(body_nodes[0], ast.Expr)
            and isinstance(body_nodes[0].value, ast.Constant)
            and isinstance(body_nodes[0].value.value, str)
        ):
            body_nodes = body_nodes[1:]

        used_names: Set[str] = set()
        for bnode in body_nodes:
            for sub in ast.walk(bnode):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    used_names.add(sub.id)

        for arg_name in all_args:
            if arg_name not in used_names:
                key = (e.callee_module, e.callee_symbol, arg_name)
                if key not in seen:
                    seen.add(key)
                    notes.append(f"{e.callee_module}::{e.callee_symbol} ignores parameter '{arg_name}'")
                    if len(notes) >= max_notes:
                        return notes
    return notes


def _normalize_repo_target(cwd: str, target: str) -> str:
    import os

    if not target:
        return ""
    rel = os.path.relpath(target, cwd) if os.path.isabs(target) else target
    return os.path.normpath(rel).replace(os.sep, "/")


def format_repo_context(
    cwd: str,
    failure: str,
    graph: Optional[RepoGraph] = None,
    call_edges: Optional[Sequence[CallEdge]] = None,
    max_modules: int = 4,
    max_edges: int = 12,
    budget: int = 1600,
    target: str = "",
    def_reserve: int = 420,
) -> str:
    """Format a deterministic, character-bounded impacted-module context summary."""
    if budget <= 0:
        return ""
    repo = graph if graph is not None else build_module_dependency_graph(cwd)
    edges = list(call_edges) if call_edges is not None else summarize_call_relationships(cwd, graph=repo)
    implicated = [r for r in rank_relevant_modules(repo, edges, failure) if r.score > 0][:max_modules]
    if not implicated:
        return ""

    ordered = _order_targets_callee_first(repo, implicated)
    normalized_target = _normalize_repo_target(cwd, target)
    primary = next(
        (r for r in ordered if r.module == normalized_target),
        ordered[0],
    )
    focus_set = {r.module for r in ordered}

    lines: List[str] = [
        f"Primary target: {primary.module} (score={primary.score}; {'; '.join(primary.reasons)})"
    ]

    for r in ordered:
        deps = transitive_dependencies(repo, r.module)
        rev = transitive_dependents(repo, r.module)
        dep_str = ", ".join(deps["transitive"]) if deps["transitive"] else "none"
        rev_str = ", ".join(rev["direct"]) if rev["direct"] else "none"
        lines.append(
            f"- {r.module} (score={r.score}): depends_on=[{dep_str}] | referenced_by=[{rev_str}]"
        )

    relevant_edges = [
        e for e in edges
        if e.caller_module in focus_set or e.callee_module in focus_set
    ][:max_edges]

    unused_notes = _unused_callee_param_notes(cwd, relevant_edges)
    if unused_notes:
        lines.append("Unused callee parameters: " + "; ".join(unused_notes))

    scope = _scope_line(cwd, target)
    if scope:
        lines.append(scope)

    # Reserve room for key definitions after high-signal unused-parameter warnings.
    head_chars = sum(len(l) + 1 for l in lines)
    def_lines = _extract_implicated_definitions(
        cwd,
        ordered[0].module,
        failure,
        max_chars=max(0, min(def_reserve, budget - head_chars - 16)),
    )
    room = budget - head_chars - sum(len(l) + 1 for l in def_lines)
    edge_header = "Cross-module call relationships:"
    edge_lines: List[str] = []
    used_edges = len(edge_header) + 1
    for e in relevant_edges:
        edge_line = f"- {e.caller_module}:{e.line} {e.caller_symbol} -> {e.callee_module}::{e.callee_symbol}"
        if used_edges + len(edge_line) + 1 > room:
            break
        edge_lines.append(edge_line)
        used_edges += len(edge_line) + 1
    if edge_lines:
        lines.append(edge_header)
        lines.extend(edge_lines)
    lines.extend(def_lines)

    out_lines: List[str] = []
    used = 0
    for line in lines:
        add_len = len(line) + (1 if out_lines else 0)
        if used + add_len > budget:
            if not out_lines:
                trimmed = line[: max(0, budget - 3)] + ("..." if budget > 3 else "")
                if trimmed:
                    out_lines.append(trimmed[:budget])
            break
        out_lines.append(line)
        used += add_len

    return "\n".join(out_lines)


def build_repair_plan(
    cwd: str,
    failure: str,
    graph: Optional[RepoGraph] = None,
    call_edges: Optional[Sequence[CallEdge]] = None,
    max_modules: int = 4,
    max_edges: int = 12,
    budget: int = 1600,
) -> RepairPlan:
    """Build a deterministic, callee-first repair and verification plan from repository graph signals."""
    repo = graph if graph is not None else build_module_dependency_graph(cwd)
    edges = list(call_edges) if call_edges is not None else summarize_call_relationships(cwd, graph=repo)
    implicated = [r for r in rank_relevant_modules(repo, edges, failure) if r.score > 0][:max_modules]
    ordered = tuple(_order_targets_callee_first(repo, implicated))
    primary_target = ordered[0].module if ordered else None
    impacted_context = format_repo_context(
        cwd,
        failure,
        graph=repo,
        call_edges=edges,
        max_modules=max_modules,
        max_edges=max_edges,
        budget=budget,
    )

    verification_steps: List[str] = []
    for r in ordered:
        verification_steps.append(f"Verify unit behavior of {r.module}")
    if ordered:
        verification_steps.append("Run full pytest suite to confirm zero regressions")

    return RepairPlan(
        primary_target=primary_target,
        ordered_targets=ordered,
        impacted_context=impacted_context,
        verification_steps=tuple(verification_steps),
    )
