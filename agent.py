import shlex
import ast
import json
import hashlib
import os
import time
import shutil
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from config import CODER_MODEL, ENABLE_DEEP_REVIEW, FAST_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, REVIEW_MODEL
from providers.zai import EpisodeTracker, call_glm_turn, resolve_provider_config
from llm import apply_seed_options, coder_llm, planner_llm, review_llm
from planner import plan_tasks
from memory.memory import load_recent_memories, save_memory
from tools.code_index import format_repo_digest
from tools.test_discovery import detect_test_command
from tools.symbols import Symbol, format_candidates, list_symbols, resolve_symbol
from tools.schema_guard import format_object_contracts, validate_domain_attributes
from tools.excerpts import build_excerpt
from tools.repair_plan import build_repair_plan, format_repair_plan_prompt
from tools.registry import TOOL_DEFINITIONS, dispatch_tool

console = Console()

SYSTEM_PROMPT = """You are an Autonomous GitHub Coding Agent. You execute changes directly via tool calls—NEVER output instructions or claim a file is fixed without calling a tool.

Execution Rules:
1. Read requested or failing files first using `read_file`.
2. Fix bugs by calling `patch_file` or `write_file`. If asked for a ```python code block, reply with ONLY the complete corrected code inside a single ```python block.
3. After modifying code, call `run_command` with {"command": "pytest"} to verify all tests pass (exit_code 0).
Unit Handling Rules:
- Percentage-style variables (e.g., discount_pct=10.0): 10.0 means 10%. Convert using x / 100 (10.0 -> 0.10, 15.0 -> 0.15).
- Fraction-style variables (e.g., tax_rate=0.05): already represent a decimal fraction (5%, 7%). Do NOT divide by 100 (0.05 -> 0.05, 0.07 -> 0.07).
- Never add imports for modules you have not verified through read_file, tree_view, or search_text. If unsure, do not invent imports.

Cross-File Dependency Rule:
- When one module or test passes and another still fails, inspect all functions involved in the failing traceback across every module. Do not stop after fixing one file.
- If pytest shows `test_<symbol>` failing (e.g., `test_calculate_invoice_total`), you must inspect `<symbol>` (e.g., `calculate_invoice_total`) and any imported functions it calls.
"""

FENCE_RE = re.compile(r"```[\w.]*[ \t]*\n(.*?)```", re.S)


def extract_mentioned_files(text: str) -> Set[str]:
    """Extracts explicit file paths mentioned in the user prompt."""
    matches = re.findall(r"\b[\w./-]+\.(?:py|js|ts|tsx|jsx|json|md|yml|yaml|toml|sh|txt)\b", text)
    return {m.lstrip("./") for m in matches}

def classify_goal(goal: str) -> str:
    """Classifies user intent into repair, architecture, or review (repair always takes priority)."""
    g = goal.lower()
    if any(
        phrase in g
        for phrase in (
            "apply patch",
            "apply the minimal patch",
            "fix",
            "pytest",
            "failing test",
            "repair",
            "bug",
        )
    ):
        return "repair"
    if any(
        phrase in g
        for phrase in (
            "architecture",
            "summarize",
            "explain repository",
            "explain components",
        )
    ):
        return "architecture"
    return "review"
    if "architecture" in g or "summarize" in g or "explain components" in g:
        return "architecture"
    if "review" in g or "inspect" in g or "audit" in g:
        return "review"
    return "bugfix"




def extract_code_block(content: str) -> Optional[str]:
    """Extracts code from the first fenced code block."""
    m = FENCE_RE.search(content or "")
    return m.group(1) if m else None


def top_level_names(src: str) -> Set[str]:
    names: Set[str] = set()
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(f"def:{n.name}")
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names.update(f"imp:{a.asname or a.name}" for a in n.names)
        elif isinstance(n, ast.Assign):
            names.update(f"var:{t.id}" for t in n.targets if isinstance(t, ast.Name))
    return names


def _extract_collaborator_calls(tree: ast.AST) -> dict[str, list[tuple[int, set[str]]]]:
    """Collect (positional_arg_count, keyword_names) for self.<collab>.<method>(...) calls."""
    calls: dict[str, list[tuple[int, set[str]]]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if (
            isinstance(owner, ast.Attribute)
            and isinstance(owner.value, ast.Name)
            and owner.value.id == "self"
        ):
            target = f"self.{owner.attr}.{node.func.attr}"
            pos_count = sum(1 for a in node.args if not isinstance(a, ast.Starred))
            kw_names = {k.arg for k in node.keywords if k.arg is not None}
            calls.setdefault(target, []).append((pos_count, kw_names))
    return calls


def validate_rewrite(old: str, new: str) -> Optional[str]:
    try:
        new_tree = ast.parse(new)
        new_names = top_level_names(new)
    except SyntaxError as e:
        return f"Your code has a syntax error: {e}"
    try:
        old_tree = ast.parse(old)
        old_names = top_level_names(old)
    except SyntaxError:
        old_tree = None
        old_names = new_names
    if new.strip() == old.strip():
        return "Your output is identical to the current file. Change the buggy line."
    added = sorted(s.split(":", 1)[1] for s in (new_names - old_names))
    if added:
        return f"Do not add or redefine {added}. Only change the existing function bodies."
    removed = sorted(s.split(":", 1)[1] for s in (old_names - new_names))
    if removed:
        return f"You removed {removed}. Keep every existing function and import."
    if old_tree is not None:
        def _raises_by_fn(tree: ast.AST) -> Dict[str, Set[str]]:
            out: Dict[str, Set[str]] = {}
            def _visit(node: ast.AST, prefix: str = "") -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.ClassDef):
                        _visit(child, f"{prefix}{child.name}.")
                    elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found = out.setdefault(prefix + child.name, set())
                        for sub in ast.walk(child):
                            if isinstance(sub, ast.Raise) and sub.exc is not None:
                                exc = sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc
                                found.add(ast.unparse(exc))
                    else:
                        _visit(child, prefix)
            _visit(tree)
            return out

        before_raises = _raises_by_fn(old_tree)
        after_raises = _raises_by_fn(new_tree)
        for fn_qual, raised in before_raises.items():
            if fn_qual in after_raises:
                missing = sorted(raised - after_raises[fn_qual])
                if missing:
                    return f"Do not remove raise {', '.join(missing)} from {fn_qual}."

    if old_tree is not None and os.getenv("ENABLE_CALL_SIGNATURE_GUARD", "1") == "1":
        old_calls = _extract_collaborator_calls(old_tree)
        new_calls = _extract_collaborator_calls(new_tree)
        for target, old_sigs in old_calls.items():
            if target not in new_calls:
                return (
                    f"Do not remove collaborator call {target}(...); "
                    "preserve existing persistence and state calls."
                )
            min_old_pos = min(pos for pos, _ in old_sigs)
            min_old_kws = min(len(kws) for _, kws in old_sigs)
            common_old_kws = set.intersection(*(kws for _, kws in old_sigs))
            for new_pos, new_kws in new_calls[target]:
                effective_pos = new_pos + len(new_kws - common_old_kws)
                if effective_pos < min_old_pos:
                    return (
                        f"Do not drop required arguments from {target}(...): "
                        f"expected at least {min_old_pos} positional argument(s), got {new_pos}."
                    )
                if min_old_pos == 1 and min_old_kws > 0 and len(new_kws) == 0 and new_pos == 1:
                    return (
                        f"Do not drop required keyword arguments from {target}(...)."
                    )
    return None


def module_level_code_error(src: str) -> Optional[str]:
    for n in ast.parse(src).body:
        if isinstance(n, (ast.Assert, ast.Expr)) and not (
            isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)
        ):
            return "Do not add module-level assert or call statements. Only function bodies may change."
    return None


def validate_new_imports(old_src: str, new_src: str, cwd: str) -> Optional[str]:
    """Rejects newly introduced imports whose target module does not exist locally or in Python."""
    import importlib.util
    import sys

    def _imported_roots(src: str) -> Set[str]:
        roots: Set[str] = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        return roots

    added = sorted(_imported_roots(new_src) - _imported_roots(old_src))
    for mod in added:
        if mod in getattr(sys, "stdlib_module_names", set()):
            continue
        root = Path(cwd)
        if (root / f"{mod}.py").exists() or (root / mod / "__init__.py").exists():
            continue
        if importlib.util.find_spec(mod) is not None:
            continue
        return f"Hallucinated import '{mod}': module does not exist in {cwd} or Python environment."
    return None


def _extract_defined_symbols(src: str) -> Set[str]:
    """Extracts all class, function, and method names defined in Python source."""
    syms: Set[str] = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return syms
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            syms.add(node.name)
    return syms


def validate_patch_relevance(old_src: str, new_src: str, user_goal: str = "") -> Optional[str]:
    """Blocks cross-domain overwrites and unknown top-level symbol introductions."""
    if not old_src.strip():
        return None
    try:
        old_tree = ast.parse(old_src)
        new_tree = ast.parse(new_src)
    except SyntaxError as exc:
        return f"SyntaxError in proposed patch: {exc}"

    old_syms = _extract_defined_symbols(old_src)
    new_syms = _extract_defined_symbols(new_src)

    # 1. Existing file symbols must not be completely wiped out (prevents cross-file overwrite)
    if old_syms and not (old_syms & new_syms):
        return (
            f"Patch relevance check failed: existing symbols {sorted(old_syms)} were completely replaced "
            f"with unrelated symbols {sorted(new_syms)}."
        )

    # 2. Top-level new functions/classes must either exist in old_src or be explicitly requested in user_goal
    old_top = {
        n.name for n in old_tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    new_top = {
        n.name for n in new_tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    unknown_top = sorted(n for n in (new_top - old_top) if n not in user_goal)
    if unknown_top:
        return f"Patch introduces unknown symbol {unknown_top[0]}"

    return None


def validate_full_file_replacement(
    old_src: str,
    new_src: str,
    user_goal: str = "",
) -> Optional[str]:
    """Validate a complete Python-file replacement before it can be written."""
    if not new_src.strip():
        return "Rejected empty Python file replacement."

    try:
        ast.parse(new_src)
    except SyntaxError as exc:
        return f"Invalid Python replacement: {exc}"

    if re.search(r"^\s*\.\.\.\s*$", new_src, re.M):
        return "Incomplete Python replacement: remove all '...' placeholders."

    module_error = module_level_code_error(new_src)
    if module_error:
        return module_error

    if old_src.strip():
        structure_error = validate_rewrite(old_src, new_src)
        if structure_error:
            return f"Unsafe full-file replacement: {structure_error}"

        relevance_error = validate_patch_relevance(
            old_src, new_src, user_goal
        )
        if relevance_error:
            return relevance_error

    return None


def canonical_source(text: str) -> str:
    return (
        text.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
        .replace("\r\n", "\n")
        .strip()
    )


def same_python(a: str, b: str) -> bool:
    ca, cb = canonical_source(a), canonical_source(b)
    if ca == cb:
        return True
    try:
        tree_a = ast.parse(ca)
        tree_b = ast.parse(cb)
        if ast.dump(tree_a) == ast.dump(tree_b):
            return True
        # Also ignore AnnAssign annotation-only differences (e.g. `Deque[float]` vs `Deque`)
        for tree in (tree_a, tree_b):
            for node in ast.walk(tree):
                if isinstance(node, ast.AnnAssign):
                    node.annotation = ast.Name(id="_", ctx=ast.Load())
        return ast.dump(tree_a) == ast.dump(tree_b)
    except SyntaxError:
        return False


def is_regurgitated_schema(args: Any) -> Optional[str]:
    """Detect when a small model copies OpenAI JSON Schema property definitions as tool arguments."""
    if not isinstance(args, dict):
        return None
    for key, val in args.items():
        if isinstance(val, dict) and (
            "type" in val or "description" in val or "properties" in val
        ):
            return key
    return None


def salvage_unified_diff(src: str, reply: str) -> str | None:
    """Apply simple unified diff `-` / `+` line replacements onto `src` if `reply` contains diff hunks."""
    if not ("diff --git" in reply or "@@" in reply or "\n- " in reply or "\n+ " in reply):
        return None
    lines = reply.splitlines()
    # Strip markdown fences if wrapped in ```diff ... ```
    cleaned = [l for l in lines if not l.strip().startswith("```")]
    removed: list[str] = []
    added: list[str] = []
    pairs: list[tuple[list[str], list[str]]] = []
    for line in cleaned:
        if line.startswith(("---", "+++", "diff --git", "index ", "@@")):
            if removed or added:
                pairs.append((removed, added))
                removed, added = [], []
            continue
        if line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        else:
            if removed or added:
                pairs.append((removed, added))
                removed, added = [], []
    if removed or added:
        pairs.append((removed, added))
    if not pairs:
        return None

    updated = src
    applied = False
    for rem_lines, add_lines in pairs:
        if not rem_lines:
            continue
        old_block = "\n".join(rem_lines)
        new_block = "\n".join(add_lines)
        if old_block in updated:
            updated = updated.replace(old_block, new_block, 1)
            applied = True
        else:
            # Indentation-tolerant single/multi-line match
            stripped_old = "\n".join(l.strip() for l in rem_lines)
            src_lines = updated.splitlines()
            n = len(rem_lines)
            for idx in range(len(src_lines) - n + 1):
                window = src_lines[idx : idx + n]
                if "\n".join(l.strip() for l in window) == stripped_old:
                    indent = window[0][: len(window[0]) - len(window[0].lstrip())]
                    indented_new = [
                        (indent + l.lstrip() if l.strip() else l)
                        for l in add_lines
                    ]
                    src_lines[idx : idx + n] = indented_new
                    updated = "\n".join(src_lines) + ("\n" if src.endswith("\n") else "")
                    applied = True
                    break
    if not applied or updated == src:
        return None
    try:
        ast.parse(updated)
        return updated
    except SyntaxError:
        return None


def build_noop_diagnosis(rel_target: str, source_text: str, failure_text: str) -> str:
    boundary_hint = ""
    if "<" in source_text and "==" in source_text and "window_seconds" in source_text:
        boundary_hint = (
            "The current implementation contains:\n"
            "while age < window_seconds:\n"
            "    if age == window_seconds:\n\n"
            "The equality branch is unreachable.\n"
            "When age == window_seconds:\n"
            "    age < window_seconds is False\n"
            "Therefore expired timestamps are never removed.\n"
            "Generate a patch that changes the boundary logic (e.g. `now - self.timestamps[0] >= self.window_seconds`).\n\n"
        )
    return (
        f"The patch made no changes to {rel_target}.\n\n"
        f"{boundary_hint}"
        f"Failing pytest output:\n{failure_text}\n\n"
        "Generate a DIFFERENT patch using `write_file` or `patch_file`. "
        "Do not rerun pytest until you have modified the code."
    )




def detect_repetitive_reasoning_block(candidate_thought: str) -> bool:
    """Return True when a single model reply degenerates into repeated paragraphs, sentences, or word n-grams."""
    from collections import Counter as _Counter

    raw = candidate_thought or ""
    if not raw.strip():
        return False

    # 1. Repeated paragraphs (>= 3 identical paragraphs of >= 80 chars)
    paras = [" ".join(p.split()).strip() for p in raw.split("\n\n") if len(" ".join(p.split()).strip()) >= 80]
    if paras and max(_Counter(paras).values()) >= 3:
        return True

    # Strip fenced code blocks so legitimate repetitive test/table literals aren't flagged
    prose = re.sub(r"```[\s\S]*?```", " ", raw)
    norm = " ".join(prose.split()).strip()
    if len(norm) < 200:
        return False

    # 2. Repeated sentences inside a single paragraph (>= 4 identical sentences of >= 40 chars)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm) if len(s.strip()) >= 40]
    if sentences and max(_Counter(sentences).values()) >= 4:
        return True

    # 3. Sliding 10-word n-gram window (>= 5 exact repeats across >= 60 words)
    words = norm.lower().split()
    if len(words) >= 60:
        ngrams = [" ".join(words[i : i + 10]) for i in range(len(words) - 9)]
        if ngrams and max(_Counter(ngrams).values()) >= 5:
            return True

    return False


def detect_reasoning_loop(
    recent_thoughts: List[str],
    candidate_thought: str,
    threshold: float = 0.78,
) -> bool:
    """Return True on intra-turn degenerate repetition OR cross-turn diagnosis oscillation."""
    import difflib as _difflib

    raw = candidate_thought or ""
    if detect_repetitive_reasoning_block(raw):
        return True

    # 2. Cross-turn repetition / oscillation against last 3 reasoning turns
    norm = " ".join(raw.split()).strip()
    if len(norm) < 80:
        return False
    head_probe = norm[:900]
    tail_probe = norm[-900:]
    for prev in recent_thoughts[-3:]:
        if _difflib.SequenceMatcher(None, prev[:900], head_probe).ratio() >= threshold:
            return True
        if _difflib.SequenceMatcher(None, prev[-900:], tail_probe).ratio() >= threshold:
            return True
    return False


def check_redundant_file_read(
    read_counts: Dict[Tuple[str, str], int],
    target_path: Path,
    max_reads: int = 2,
) -> Optional[str]:
    """Track (resolved_path, content_sha256) reads; return a compact nudge once `max_reads` is exceeded."""
    import hashlib as _hashlib

    if not target_path.exists() or not target_path.is_file():
        return None
    digest = _hashlib.sha256(target_path.read_bytes()).hexdigest()[:12]
    key = (str(target_path.resolve()), digest)
    count = read_counts.get(key, 0) + 1
    read_counts[key] = count
    if count > max_reads:
        return (
            f"Loop Guard: '{target_path.name}' (sha256={digest}) is unchanged and was already read {count - 1} times. "
            "Do not re-read unchanged files—propose one concrete `patch_file` edit for the remaining failing assertion or stop."
        )
    return None


def update_non_mutating_streak(streak: int, turn_made_code_edit: bool) -> int:
    """Reset consecutive non-mutating turn count on a successful file edit, otherwise increment."""
    return 0 if turn_made_code_edit else streak + 1


def compact_message_history(messages: List[Dict[str, Any]], keep_recent: int = 4, max_old_chars: int = 280) -> List[Dict[str, Any]]:
    """Keep system/task prefix and the most recent `keep_recent` messages intact; truncate older verbose tool/test payloads."""
    if len(messages) <= keep_recent + 2:
        return [dict(m) for m in messages]
    head = [dict(m) for m in messages[:2]]
    middle = messages[2:-keep_recent]
    tail = [dict(m) for m in messages[-keep_recent:]]
    compacted_mid: List[Dict[str, Any]] = []
    for m in middle:
        cm = dict(m)
        content = cm.get("content")
        if isinstance(content, str) and len(content) > max_old_chars:
            cm["content"] = (
                content[: max_old_chars // 2]
                + f"\n... [compacted {len(content) - max_old_chars} chars] ...\n"
                + content[-max_old_chars // 2 :]
            )
        compacted_mid.append(cm)
    return head + compacted_mid + tail


def is_valid_pytest_pass(result: Dict[str, Any]) -> bool:
    """Returns True only when pytest exited 0 and actually executed passing tests."""
    try:
        exit_code = int(result.get("exit_code", -1))
    except (TypeError, ValueError):
        return False
    stdout = str(result.get("stdout", "") or "").lower()
    return exit_code == 0 and ("passed" in stdout)



def try_apply_fenced_python_patch(content: str, working_dir: str, user_goal: str) -> Optional[str]:
    """If the model emits a complete Python file in a fenced block instead of calling write_file, validate via AST and apply."""
    blocks = re.findall(r"```python\s*\n([\s\S]*?)```", content)
    if not blocks:
        return None
    candidate = blocks[0].strip() + "\n"
    # Match candidate against explicit .py files mentioned in user_goal
    mentioned = re.findall(r"([\w./-]+\.py)", user_goal)
    for rel_path in mentioned:
        target = Path(working_dir) / rel_path
        if target.exists() and target.is_file():
            old_src = target.read_text(encoding="utf-8")
            if old_src.strip() == candidate.strip():
                continue
            if (
                validate_patch_relevance(old_src, candidate, user_goal) is None
                and validate_new_imports(old_src, candidate, working_dir) is None
                and validate_domain_attributes(
                    candidate,
                    working_dir,
                    original_src=old_src,
                    target_path=target,
                )
                is None
            ):
                target.write_text(candidate, encoding="utf-8")
                return rel_path
    return None



def revert_file(cwd: str, rel: str) -> None:
    subprocess.run(["git", "checkout", "--", rel], cwd=cwd, capture_output=True)


def run_pytest(cwd: str) -> Tuple[bool, str]:
    venv_py = Path(cwd) / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.exists() else "python"
    command = f"{py_exe} -m pytest -x --tb=short"

    r = dispatch_tool("run_command", {"command": command, "cwd": cwd})
    if not isinstance(r, dict):
        return False, str(r)

    ok = r.get("exit_code") == 0
    stdout = r.get("stdout", "")
    stderr = r.get("stderr", "")
    out = "\n".join(part for part in (stdout, stderr) if part)
    return ok, out


def project_python_files(cwd: str) -> List[Path]:
    """Return project Python files, excluding generated and environment directories."""
    root = Path(cwd)
    ignored = {".git", ".venv", "venv", "__pycache__", "node_modules"}
    return sorted(
        p for p in root.rglob("*.py")
        if not any(part in ignored for part in p.relative_to(root).parts)
    )


def _resolve_workspace_module(mod_name: str, root: Path) -> List[str]:
    """Resolve an unambiguous dotted module name to workspace-relative Python file(s)."""
    parts = [part for part in (mod_name or "").split(".") if part]
    if not parts:
        return []
    rel_base = Path(*parts)
    candidates = [
        rel_base.with_suffix(".py"),
        rel_base / "__init__.py",
    ]
    resolved: List[str] = []
    for cand in candidates:
        full = (root / cand).resolve()
        try:
            rel = full.relative_to(root)
        except ValueError:
            continue
        if full.is_file():
            resolved.append(rel.as_posix())
    return resolved if len(resolved) == 1 else []


def expand_local_imports(seed_paths: Iterable[str], cwd: str) -> List[str]:
    """Expand seed paths with direct, unambiguous local workspace imports only."""
    root = Path(cwd).resolve()
    discovered: Set[str] = set()
    seeds: List[str] = []

    for raw in seed_paths:
        rel = str(raw).lstrip("./")
        if not rel:
            continue
        full = (root / rel).resolve()
        try:
            norm = full.relative_to(root).as_posix()
        except ValueError:
            continue
        if full.is_file() and norm not in discovered:
            discovered.add(norm)
            seeds.append(norm)

    # Inspect only the original seeds. Newly discovered modules are not traversed.
    for rel_path in seeds:
        full_path = root / rel_path
        if full_path.suffix != ".py":
            continue
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue

        for node in ast.walk(tree):
            module_names = []
            if isinstance(node, ast.Import):
                module_names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                module_names.append(node.module)
                module_names.extend(
                    f"{node.module}.{alias.name}"
                    for alias in node.names
                    if alias.name != "*"
                )

            for module_name in module_names:
                for match in _resolve_workspace_module(module_name, root):
                    discovered.add(match)

    return sorted(discovered)


def is_test_file(path: Path, root: Optional[Path] = None) -> bool:
    """Identify pytest test modules and configuration files.

    Directory names are judged relative to the workspace root (the working directory
    when no root is given), so a workspace that merely lives under a directory named
    "test" or "tests" is not misclassified.
    """
    if path.is_absolute():
        try:
            path = path.relative_to(root if root is not None else Path.cwd())
        except (ValueError, OSError):
            pass
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    return (
        "tests" in parts
        or "test" in parts
        or name == "conftest.py"
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def failure_names(failure: str) -> List[str]:
    """Function and class names called by the failing assertions, in order of appearance."""
    fail_section = failure.split("= FAILURES =", 1)[-1]
    asserts = "\n".join(l for l in fail_section.splitlines() if l.lstrip().startswith(">"))
    skip = {"assert", "round", "len", "int", "float", "str", "sum", "abs"}
    names = [n for n in re.findall(r"(\w+)\(", asserts) if n not in skip]
    names += [n for n in re.findall(r"=\s*(\w+)\(", fail_section) if n not in skip]
    names += [
        n
        for n in re.findall(r":\d+:\s+in\s+([A-Za-z_][A-Za-z0-9_]*)", fail_section)
        if n not in skip and not n.startswith("test_")
    ]
    return list(dict.fromkeys(names))


def _qualify_from_failure(failure: str, name: str, matches: List[Symbol]) -> str:
    """Resolve an ambiguous method name from `receiver = ClassName(...)` in pytest output."""
    receivers = re.findall(rf"(\w+)\.{re.escape(name)}\(", failure)
    for receiver in dict.fromkeys(receivers):
        for cls in re.findall(rf"\b{re.escape(receiver)}\s*=\s*(\w+)\(", failure):
            hits = [m for m in matches if m.class_path and m.class_path[-1] == cls]
            if len(hits) == 1:
                return hits[0].qualname
    return ""


def qualify_excerpt_names(
    failure: str, names: List[str], source: str
) -> List[str]:
    """Qualify excerpt targets using symbols and evidence from one source file."""
    symbols = list_symbols(source)
    qualified: List[str] = []

    for name in names:
        matches = [
            sym for sym in symbols
            if sym.name == name
            or sym.qualname == name
            or sym.qualname.endswith("." + name)
        ]

        if len(matches) > 1:
            resolved = _qualify_from_failure(failure, name, matches)
            qualified.append(resolved or name)
        elif len(matches) == 1:
            qualified.append(matches[0].qualname)
        else:
            # Preserve class names and other useful names not represented as functions.
            qualified.append(name)

    return list(dict.fromkeys(qualified))


def rank_repair_targets(failure: str, candidates: List[str], cwd: str) -> List[Tuple[str, str]]:
    """Return failing (file, function) pairs ordered with upstream callees before callers."""
    root = Path(cwd).resolve()
    cand_set = {Path(c).as_posix() for c in candidates}
    defined_syms: Dict[str, List[Symbol]] = {}
    sources: Dict[str, str] = {}
    imports_map: Dict[str, Set[str]] = {}

    for candidate in candidates:
        norm_cand = Path(candidate).as_posix()
        fp = Path(cwd, candidate)
        try:
            source = fp.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        sources[candidate] = source
        defined_syms[candidate] = list_symbols(source)
        deps: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for match in _resolve_workspace_module(alias.name, root):
                        if match in cand_set and match != norm_cand:
                            deps.add(match)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for match in _resolve_workspace_module(node.module, root):
                    if match in cand_set and match != norm_cand:
                        deps.add(match)
        imports_map[norm_cand] = deps

    fail_section = failure.split("= FAILURES =", 1)[-1]
    candidate_names = failure_names(failure)
    if not candidate_names:
        candidate_names = list(
            dict.fromkeys(re.findall(r"FAILED\s+[^\s:]+::test_([A-Za-z0-9_]+)", fail_section))
        )

    pairs: List[Tuple[str, str]] = []
    for name in candidate_names:
        for candidate in candidates:
            if candidate not in sources:
                continue
            matches = [s for s in defined_syms[candidate] if s.name == name]
            if len(matches) > 1:
                qualified = _qualify_from_failure(failure, name, matches) or name
                pair = (candidate, qualified)
            elif len(matches) == 1:
                pair = (candidate, name)
            else:
                continue
            if pair not in pairs:
                pairs.append(pair)

    ordered: List[Tuple[str, str]] = []
    visited: Set[Tuple[str, str]] = set()

    def visit(pair: Tuple[str, str]) -> None:
        if pair in visited:
            return
        visited.add(pair)
        norm_file = Path(pair[0]).as_posix()
        for dep_norm in sorted(imports_map.get(norm_file, set())):
            for other in pairs:
                if Path(other[0]).as_posix() == dep_norm:
                    visit(other)
        ordered.append(pair)

    for pair in pairs:
        visit(pair)

    return ordered


def _find_undefined_symbol_target(
    cwd: str,
    current_target: str,
    current_fn: str,
    rewrite_error: str,
    failure: str,
    candidates: List[str],
) -> Optional[Tuple[str, str]]:
    """If a rewrite fails due to an undefined symbol defined in a ranked callee module, return that target."""
    if not rewrite_error or "undefined name(s):" not in rewrite_error:
        return None
    tail = rewrite_error.split("undefined name(s):", 1)[1].split(".", 1)[0].strip()
    undef_names = {
        tok.strip(" .,;:'\"")
        for tok in tail.split(",")
        if tok.strip(" .,;:'\"")
    }
    if not undef_names:
        return None

    ranked = rank_repair_targets(failure, candidates, cwd) if candidates else []
    search_files: List[Tuple[str, str]] = list(ranked)
    for cand in candidates:
        if not any(f == cand for f, _ in search_files):
            search_files.append((cand, ""))

    for cand_file, cand_fn in search_files:
        fpath = Path(cwd) / cand_file
        if not fpath.exists():
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        defined_funcs: Set[str] = set()
        defined_globals: Set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_funcs.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        defined_globals.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined_globals.add(node.target.id)

        matched_funcs = undef_names & defined_funcs
        if matched_funcs:
            target_fn = cand_fn if cand_fn in matched_funcs else sorted(matched_funcs)[0]
            if (cand_file, target_fn) != (current_target, current_fn):
                return (cand_file, target_fn)
        if undef_names & defined_globals:
            target_fn = cand_fn or first_function(fpath.read_text(encoding="utf-8"))
            if target_fn and (cand_file, target_fn) != (current_target, current_fn):
                return (cand_file, target_fn)
    return None


def should_rotate(reasons: List[str]) -> bool:
    """Return True when the last two rejection reasons on the active target are identical."""
    return len(reasons) >= 2 and reasons[-1] == reasons[-2]


def reset_rejections(reasons: List[str]) -> int:
    """Clear accumulated rejection reasons and return the reset streak count."""
    reasons.clear()
    return 0


def pick_target(failure: str, candidates: List[str], cwd: str) -> Tuple[str, str]:
    """Find the highest-priority file and function or method called by the failing assertion."""
    ranked = rank_repair_targets(failure, candidates, cwd)
    if ranked:
        fail_tail = failure.split("= FAILURES =", 1)[-1]
        is_input_sink_error = bool(
            re.search(r"\b(KeyError|ValueError|TypeError|AttributeError):", fail_tail)
            and not re.search(r"\bAssertionError\b", fail_tail)
        )
        return ranked[-1] if is_input_sink_error else ranked[0]
    return (candidates[0], "") if candidates else ("", "")


def _next_unvisited_target(
    failure: str,
    candidates: List[str],
    cwd: str,
    visited: Set[Tuple[str, str]],
) -> Tuple[str, str]:
    """Pick the highest-priority (file, fn) not yet in `visited`, rotating across ranked and sibling targets."""
    ranked = rank_repair_targets(failure, candidates, cwd)
    for pair in ranked:
        if pair not in visited:
            return pair
    ordered_files: List[str] = []
    for f, _ in ranked:
        if f not in ordered_files:
            ordered_files.append(f)
    for f in candidates:
        if f not in ordered_files:
            ordered_files.append(f)
    for cand in ordered_files:
        fp = Path(cwd, cand)
        if not fp.exists():
            continue
        try:
            syms = list_symbols(fp.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            syms = []
        for sym in syms:
            if sym.name.startswith("__") and sym.name.endswith("__"):
                continue
            pair = (cand, sym.qualname)
            if pair not in visited and (cand, sym.name) not in visited:
                return pair
    return pick_target(failure, candidates, cwd)


def first_function(src: str) -> str:
    try:
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef):
                return n.name
    except SyntaxError:
        pass
    return ""


def find_func(src: str, name: str) -> Optional[ast.FunctionDef]:
    """Find a top-level function or class method by bare or qualified name.

    Returns None when the name is missing or ambiguous; use resolve_symbol for candidates.
    """
    symbol, _ = resolve_symbol(src, name)
    return symbol.node if symbol else None


def _extract_func_source(src: str, fn: str) -> str:
    """Return the exact source lines of `fn` without stripping its body."""
    node = find_func(src, fn)
    if not node:
        return src
    lines = src.splitlines()
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


def stub_function(src: str, fn: str) -> str:
    """Signature (+ docstring) with the buggy body removed, so the model can't copy it."""
    node = find_func(src, fn)
    if not node or not node.body:
        return src
    lines = src.splitlines()
    first = node.body[0]
    is_doc = (
        isinstance(first, ast.Expr)
        and isinstance(getattr(first, "value", None), ast.Constant)
        and isinstance(first.value.value, str)
    )
    end = first.end_lineno if is_doc else first.lineno - 1
    header = [l for l in lines[node.lineno - 1 : end] if not l.strip().startswith("#") or is_doc]
    indent = " " * first.col_offset
    return "\n".join(header + [f"{indent}# TODO: write the correct body"])



def bind_assertion_call_args(fn_src: str, fn_name: str, failure: str) -> Dict[str, Any]:
    """Bind parameter names in `fn_src` to literal arguments from `> assert fn(...)` in `failure`."""
    short = fn_name.rsplit(".", 1)[-1]
    try:
        fn_tree = ast.parse(fn_src)
    except SyntaxError:
        return {}
    fnode = next(
        (
            n for n in ast.walk(fn_tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == short
        ),
        None,
    )
    if fnode is None:
        return {}
    params = [a.arg for a in fnode.args.args if a.arg not in ("self", "cls")]

    m = re.search(rf">\s+assert\s+({re.escape(short)}\([^\n]+?\))\s*(?:==|!=|<=|>=|<|>)", failure)
    if not m:
        m = re.search(rf"(?:^|\s)assert\s+({re.escape(short)}\([^\n]+?\))\s*(?:==|!=|<=|>=|<|>)", failure)
    if not m:
        return {}
    try:
        call_expr = ast.parse(m.group(1), mode="eval").body
    except SyntaxError:
        return {}
    if not isinstance(call_expr, ast.Call):
        return {}

    bound: Dict[str, Any] = {}
    for idx, arg_node in enumerate(call_expr.args):
        if idx < len(params):
            try:
                bound[params[idx]] = ast.literal_eval(arg_node)
            except Exception:
                pass
    for kw in call_expr.keywords:
        if kw.arg:
            try:
                bound[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                pass
    return bound


def _div_by_100_vars(fn_src: str) -> List[str]:
    """Return variable names divided by 100 in `fn_src`."""
    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return []
    found: List[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and node.right.value in (100, 100.0)
            and isinstance(node.left, ast.Name)
            and node.left.id not in found
        ):
            found.append(node.left.id)
    return found


def undivided_percentage_vars(
    fn_src: str,
    bound_args: Dict[str, Any],
) -> List[str]:
    """Return parameter names bound to >1 values used in arithmetic without `/ 100` or helper delegation."""
    if not bound_args:
        return []
    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return []

    div100 = set(_div_by_100_vars(fn_src))
    delegated: set[str] = set()
    arithmetic_uses: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    delegated.add(arg.id)
            for kw in node.keywords:
                if isinstance(kw.value, ast.Name):
                    delegated.add(kw.value.id)
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Mult, ast.Sub, ast.Add, ast.Div)
        ):
            for operand in (node.left, node.right):
                if isinstance(operand, ast.Name):
                    arithmetic_uses.add(operand.id)

    flagged: List[str] = []
    for name, val in bound_args.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        if abs(val) <= 1:
            continue
        if name in div100 or name in delegated:
            continue
        if name in arithmetic_uses and name not in flagged:
            flagged.append(name)
    return flagged


def function_source_for_prompt(src: str, fn: str, show_existing_body: bool = False) -> str:
    """Return full function source on same-target retries, or stubbed signature initially."""
    fnode = find_func(src, fn) if fn else None
    if fnode is None:
        return src
    if show_existing_body:
        return "\n".join(src.splitlines()[fnode.lineno - 1 : fnode.end_lineno])
    return stub_function(src, fn)

def enclosing_class_context(src: str, fn: str) -> str:
    """Return the enclosing class header and constructor, excluding the target method."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    target = find_func(src, fn)
    if target is None:
        return ""

    lines = src.splitlines()

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        methods = [
            child for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

        if not any(
            child.name == target.name and child.lineno == target.lineno
            for child in methods
        ):
            continue

        first_body_line = min(child.lineno for child in node.body)
        sections = [
            "\n".join(lines[node.lineno - 1:first_body_line - 1])
        ]

        for child in methods:
            if child.name == "__init__":
                sections.append(
                    "\n".join(lines[child.lineno - 1:child.end_lineno])
                )
                break

        return "\n\n".join(section for section in sections if section)

    return ""



def failure_evidence(failure: str, limit: int = 1800) -> str:
    """Assertion, expected/actual and summary lines of a pytest failure, bounded.

    A short report is returned unchanged. A long one keeps only the lines that carry
    evidence (headings, `>` lines, `E` lines, file:line markers, FAILED summaries) and,
    if that is still too long, its beginning and end, never just its tail.
    """
    if len(failure) <= limit:
        return failure
    keep = [
        line.rstrip()
        for line in failure.splitlines()
        if line.lstrip().startswith((">", "E ", "FAILED", "ERROR"))
        or re.match(r"\s*_{3,} .+ _{3,}\s*$", line)
        or re.match(r"[\w./-]+\.py:\d+: ", line)
    ]
    text = "\n".join(keep) if keep else failure
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + "\n# ... (omitted)\n" + text[-(limit - head):]


def rewrite_limit_reached(
    target_attempts: int, total_attempts: int, per_target: int = 3, total: int = 5
) -> bool:
    """True when either the per-target or the global rewrite budget is spent."""
    return target_attempts >= per_target or total_attempts >= total


def update_pytest_failure_state(
    exit_code: int,
    output: str,
    previous_signature: Optional[Tuple[int, str]],
    previous_count: int,
) -> Tuple[Optional[Tuple[int, str]], int]:
    """Track consecutive pytest failures and reset the state after success."""
    if exit_code == 0:
        return None, 0
    signature = (int(exit_code), str(output).strip()[:500])
    count = previous_count + 1 if signature == previous_signature else 1
    return signature, count


def repeated_failure_rewrite_due(
    failure_count: int, task_type: str, rewrite_requested: bool
) -> bool:
    """Keep rewrite recovery eligible after its threshold until requested."""
    return failure_count >= 2 and task_type == "repair" and not rewrite_requested


def failing_test_context(src: str, node: ast.AST) -> str:
    """Test source with its decorators and the same-file fixtures it uses."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None

    def span(fn):
        return min([fn.lineno] + [d.lineno for d in fn.decorator_list]), fn.end_lineno

    fixtures = {}
    if tree is not None:
        for top in tree.body:
            if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                "fixture" in ast.unparse(d) for d in top.decorator_list
            ):
                fixtures[top.name] = top

    needed = []
    pending = [a.arg for a in node.args.args + node.args.kwonlyargs]
    while pending:
        fx = fixtures.get(pending.pop())
        if fx is None or fx is node or fx in needed:
            continue
        needed.append(fx)
        pending.extend(a.arg for a in fx.args.args + fx.args.kwonlyargs)
    needed.sort(key=lambda fx: fx.lineno)

    parts = []
    for fn in [*needed, node]:
        start, end = span(fn)
        parts.append("\n".join(lines[start - 1:end]))
    return "\n\n".join(parts)


def failing_test_source(cwd: str, failure: str) -> str:
    m = re.search(r"_{3,} ((?:\w+\.)*test_\w+)(?:\[[^\]\n]*\])? _{3,}", failure)
    if not m:
        return ""
    for p in project_python_files(cwd):
        if not is_test_file(p, Path(cwd)):
            continue
        try:
            src = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        node = find_func(src, m.group(1))
        if node:
            return failing_test_context(src, node)
    return ""


def _recover_unindented_function_body(code: str) -> str:
    """Indent flat column-0 body lines when a model omits indentation after a single def header."""
    lines = code.splitlines()
    if len(lines) < 2:
        return code
    first = lines[0].lstrip()
    if not (first.startswith(("def ", "async def ")) and first.rstrip().endswith(":")):
        return code
    body_lines = [ln for ln in lines[1:] if ln.strip()]
    if not body_lines or any(ln.startswith((" ", "\t")) for ln in body_lines):
        return code
    if any(ln.startswith(("def ", "async def ", "class ", "@")) for ln in body_lines):
        return code
    reindented = [lines[0]] + [f"    {ln}" if ln.strip() else "" for ln in lines[1:]]
    return "\n".join(reindented)


def apply_function_rewrite(
    src: str, fn: str, code: str
) -> Tuple[Optional[str], Optional[str]]:
    """Replace one existing top-level function or class method."""
    try:
        old_tree = ast.parse(src)
    except SyntaxError as exc:
        return None, f"Syntax error: {exc}"

    normalized_code = textwrap.dedent(code).strip('\n')
    try:
        new_tree = ast.parse(normalized_code)
    except IndentationError as exc:
        if "expected an indented block" in str(exc):
            recovered = _recover_unindented_function_body(normalized_code)
            try:
                new_tree = ast.parse(recovered)
                normalized_code = recovered
            except SyntaxError as inner_exc:
                return None, f"Syntax error: {inner_exc}"
        else:
            return None, f"Syntax error: {exc}"
    except SyntaxError as exc:
        return None, f"Syntax error: {exc}"

    short = fn.rsplit(".", 1)[-1]
    old_symbol, candidates = resolve_symbol(src, fn)
    if old_symbol is None:
        if candidates:
            return None, (
                f"`{fn}` is ambiguous; use one of: {format_candidates(candidates)}."
            )
        return None, f"Function or method `{fn}` not found."
    old_fn = old_symbol.node

    new_fn = next(
        (
            node for node in ast.walk(new_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == short
        ),
        None,
    )
    if new_fn is None:
        return None, f"Your reply must define `{short}`."

    if type(old_fn) is not type(new_fn):
        return None, f"Keep the original function type for `{fn}`."

    if ast.dump(old_fn.args) != ast.dump(new_fn.args):
        return None, f"Keep the exact signature of `{fn}`."

    old_lines = src.splitlines()
    new_lines = normalized_code.splitlines()

    old_start = old_fn.lineno - 1
    old_end = old_fn.end_lineno
    replacement = new_lines[new_fn.lineno - 1:new_fn.end_lineno]

    # Preserve the original indentation level of the function or method.
    old_indent = old_lines[old_start][:len(old_lines[old_start]) -
                                      len(old_lines[old_start].lstrip())]
    new_indent = replacement[0][:len(replacement[0]) -
                                 len(replacement[0].lstrip())]

    normalized = []
    for line in replacement:
        if line.strip():
            if not line.startswith(new_indent):
                return None, "Inconsistent indentation in rewritten function."
            normalized.append(old_indent + line[len(new_indent):])
        else:
            normalized.append(line)

    updated_lines = old_lines[:old_start] + normalized + old_lines[old_end:]
    out = "\n".join(updated_lines)
    if src.endswith("\n"):
        out += "\n"

    try:
        updated_tree = ast.parse(out)
    except SyntaxError as exc:
        return None, f"Rewritten source has invalid syntax: {exc}"

    updated_fn = next(
        (
            node for node in ast.walk(updated_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == short
            and node.lineno == old_fn.lineno
        ),
        None,
    )
    if updated_fn is None:
        return None, f"Rewritten function `{fn}` could not be located."

    if ast.dump(updated_tree) == ast.dump(old_tree):
        return None, "Your function logic is unchanged."

    return out, None


def dropped_imported_helper_error(old_src: str, new_src: str, fn: str) -> Optional[str]:
    """Return error text if `fn` in `new_src` deletes calls to module-imported helpers used in `old_src`."""
    if not fn:
        return None
    old_fn = find_func(old_src, fn)
    new_fn = find_func(new_src, fn)
    if old_fn is None or new_fn is None:
        return None
    try:
        old_tree = ast.parse(old_src)
    except SyntaxError:
        return None
    imported_names: Set[str] = set()
    for top in old_tree.body:
        if isinstance(top, ast.ImportFrom) and top.level == 0 and top.module:
            for alias in top.names:
                if alias.name != "*":
                    imported_names.add(alias.asname or alias.name)
    if not imported_names:
        return None
    old_calls = {
        n.func.id for n in ast.walk(old_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in imported_names
    }
    new_calls = {
        n.func.id for n in ast.walk(new_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in imported_names
    }
    # Reject only a rewrite that stops calling every imported helper (hardcoding or
    # reimplementing); swapping to another imported helper is a legitimate fix.
    dropped = sorted(old_calls) if old_calls and not new_calls else []
    if dropped:
        return (
            f"Your rewrite removed the call to imported helper(s): {', '.join(dropped)}. "
            "Keep calling the imported helper with properly normalized arguments instead of reimplementing or hardcoding it."
        )
    return None


def module_imports(src: str) -> str:
    return "\n".join(
        l for l in src.splitlines()
        if l.startswith(("import ", "from "))
    )


def local_callee_context(src: str, fn: str, cwd: str, budget: int = 1200) -> str:
    """Return source definitions of unambiguous workspace-imported functions called by `fn`."""
    if not fn or not cwd:
        return ""
    fnode = find_func(src, fn)
    if fnode is None:
        return ""

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    root = Path(cwd).resolve()
    from_imports: Dict[str, Tuple[str, str]] = {}
    module_aliases: Dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                from_imports[local_name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local_alias = alias.asname or alias.name.split(".")[0]
                if "." not in alias.name or alias.asname:
                    module_aliases[local_alias] = alias.name

    targets: List[Tuple[str, str]] = []
    for node in ast.walk(fnode):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id in from_imports:
            pair = from_imports[node.func.id]
            if pair not in targets:
                targets.append(pair)
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in module_aliases
        ):
            pair = (module_aliases[node.func.value.id], node.func.attr)
            if pair not in targets:
                targets.append(pair)

    sections: List[str] = []
    used = 0
    for mod_name, sym_name in targets:
        matches = _resolve_workspace_module(mod_name, root)
        if len(matches) != 1:
            continue
        rel_mod = matches[0]
        try:
            mod_src = (root / rel_mod).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        sym, ambiguous = resolve_symbol(mod_src, sym_name)
        if sym is None or ambiguous:
            continue
        mod_lines = mod_src.splitlines()
        snippet = "\n".join(mod_lines[sym.node.lineno - 1 : sym.node.end_lineno])
        block = f"# From {rel_mod}:\n{snippet}"

        # Surface 2-hop upstream dict constant keys without exposing unimported function defs
        try:
            mod_tree = ast.parse(mod_src)
            hop2_imports: Dict[str, str] = {}
            for mnode in mod_tree.body:
                if isinstance(mnode, ast.ImportFrom) and mnode.level == 0 and mnode.module:
                    for alias in mnode.names:
                        if alias.name != "*":
                            hop2_imports[alias.asname or alias.name] = mnode.module
            hop2_mods: List[str] = []
            hop2_calls: List[str] = []
            for cnode in ast.walk(sym.node):
                if isinstance(cnode, ast.Call) and isinstance(cnode.func, ast.Name):
                    cid = cnode.func.id
                    if cid in hop2_imports and cid not in from_imports:
                        if cid not in hop2_calls:
                            hop2_calls.append(cid)
                        if hop2_imports[cid] not in hop2_mods:
                            hop2_mods.append(hop2_imports[cid])
            for h2_mod in hop2_mods:
                h2_matches = _resolve_workspace_module(h2_mod, root)
                if len(h2_matches) != 1:
                    continue
                h2_rel = h2_matches[0]
                h2_tree = ast.parse((root / h2_rel).read_text(encoding="utf-8"))
                keys: List[str] = []
                for top in h2_tree.body:
                    if isinstance(top, (ast.Assign, ast.AnnAssign)) and isinstance(getattr(top, "value", None), ast.Dict):
                        for k in top.value.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, (str, int, float)):
                                keys.append(repr(k.value))
                if keys:
                    forbid = f" (do NOT call {', '.join(hop2_calls)} here)" if hop2_calls else ""
                    block += (
                        f"\n# Upstream constraint in {h2_rel}{forbid}: "
                        f"expected lookup keys = [{', '.join(keys)}]"
                    )
        except (OSError, UnicodeDecodeError, SyntaxError):
            pass

        if used + len(block) > budget and sections:
            break
        if len(block) > budget and not sections:
            continue
        sections.append(block)
        used += len(block)

    return "\n\n".join(sections)


def _build_repo_context(cwd: str, failure: str, target: str = "") -> str:
    """Return bounded cross-module architectural context when multiple implementation modules exist."""
    if not _repo_graph_enabled():
        return ""
    if not cwd or not failure:
        return ""
    try:
        from tools.repo_graph import build_module_dependency_graph, format_repo_context, _is_test_module

        graph = build_module_dependency_graph(cwd)
        impl_mods = [m for m in graph.modules if not _is_test_module(m)]
        if len(impl_mods) < 2:
            return ""
        return format_repo_context(cwd, failure, graph=graph, max_modules=4, max_edges=8, budget=1200, target=target)
    except Exception:
        return ""


def _case_fix_template_enabled() -> bool:
    """Case-normalization fix template (default on; ENABLE_CASE_FIX_TEMPLATE=0 ablates it)."""
    return os.environ.get("ENABLE_CASE_FIX_TEMPLATE", "1").strip().lower() not in {"0", "false", "no", "off"}



def _mul_by_100_vars(fn_src: str) -> List[str]:
    """Return variable names multiplied by 100 inside arithmetic expressions."""
    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return []
    found: List[str] = []

    def _collect_names(node: ast.AST) -> List[str]:
        return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]

    def _has_100(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Constant) and n.value in (100, 100.0)
            for n in ast.walk(node)
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and _has_100(node):
            for name in _collect_names(node):
                if name not in found:
                    found.append(name)
    return found


def _subtracted_additive_terms(fn_src: str, failure: str) -> List[str]:
    """Detect subtracted additive rate/tax/fee/surcharge/tip terms when actual < expected."""
    m_cmp = re.search(r"E\s+assert\s+(-?\d+(?:\.\d+)?)\s*==\s*(-?\d+(?:\.\d+)?)", failure)
    if not m_cmp:
        return []
    try:
        actual_val = float(m_cmp.group(1))
        expected_val = float(m_cmp.group(2))
    except ValueError:
        return []
    if actual_val >= expected_val:
        return []

    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return []

    additive_tokens = ("tax", "fee", "surcharge", "tip", "markup", "interest")
    terms: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            rhs_src = ast.get_source_segment(fn_src, node.right) or ""
            rhs_lower = rhs_src.lower()
            if any(tok in rhs_lower for tok in additive_tokens) and rhs_src not in terms:
                terms.append(rhs_src)
    return terms


def _subtracted_additive_terms_and_surplus(fn_src: str, failure: str) -> tuple[List[str], List[str]]:
    """Detect sign-inverted additive/subtractive terms from AST and `E assert actual == expected`."""
    m_cmp = re.search(r"E\s+assert\s+(-?\d+(?:\.\d+)?)\s*==\s*(-?\d+(?:\.\d+)?)", failure)
    if not m_cmp:
        return [], []
    try:
        actual_val = float(m_cmp.group(1))
        expected_val = float(m_cmp.group(2))
    except ValueError:
        return [], []
    if actual_val == expected_val:
        return [], []

    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return [], []

    additive_tokens = ("tax", "fee", "surcharge", "tip", "markup", "interest")
    subtractive_tokens = ("discount", "deduction", "credit", "rebate", "refund")
    sub_terms: List[str] = []
    add_terms: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and actual_val < expected_val:
            rhs_src = ast.get_source_segment(fn_src, node.right) or ""
            if any(tok in rhs_src.lower() for tok in additive_tokens) and rhs_src not in sub_terms:
                sub_terms.append(rhs_src)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and actual_val > expected_val:
            rhs_src = ast.get_source_segment(fn_src, node.right) or ""
            if any(tok in rhs_src.lower() for tok in subtractive_tokens) and rhs_src not in add_terms:
                add_terms.append(rhs_src)
    return sub_terms, add_terms


def _detect_decimal_div_100(fn_src: str, bound_args: Dict[str, Any], div_vars: List[str]) -> str:
    decimal_div_vars = [
        v for v in div_vars
        if isinstance(bound_args.get(v), (int, float))
        and 0 < abs(bound_args[v]) < 1
    ]
    if not decimal_div_vars:
        return ""
    bindings_str = ", ".join(f"{k}={v!r}" for k, v in bound_args.items())
    bad_str = ", ".join(f"`{v}={bound_args[v]!r}`" for v in decimal_div_vars)
    pct_args = [
        f"`{k}={v!r}`"
        for k, v in bound_args.items()
        if k not in decimal_div_vars
        and ("pct" in k or "percent" in k or k in div_vars)
        and isinstance(v, (int, float))
        and abs(v) >= 1
    ]
    pct_note = (
        f"Keep dividing percentage parameter(s) {', '.join(pct_args)} (>= 1) by 100 (or call imported helper functions). "
        if pct_args else ""
    )
    return (
        "CRITICAL ARITHMETIC FIX:\n"
        f"- Bound call inputs: ({bindings_str})\n"
        f"- Bug: Your code divides {bad_str} by 100, but {bad_str} is already a decimal fraction (< 1), not a 0-100 percentage.\n"
        f"- Required change: Replace `{decimal_div_vars[0]} / 100` with `{decimal_div_vars[0]}` directly. {pct_note}\n\n"
    )


def _detect_decimal_mul_100(fn_src: str, bound_args: Dict[str, Any]) -> str:
    mul_vars = _mul_by_100_vars(fn_src)
    decimal_mul_vars = [
        v for v in mul_vars
        if isinstance(bound_args.get(v), (int, float))
        and 0 < abs(bound_args[v]) < 1
        and ("rate" in v.lower() or "tax" in v.lower() or "fee" in v.lower() or "ratio" in v.lower())
    ]
    if not decimal_mul_vars:
        decimal_mul_vars = [
            v for v in mul_vars
            if isinstance(bound_args.get(v), (int, float))
            and 0 < abs(bound_args[v]) < 1
        ]
    if not decimal_mul_vars:
        return ""
    bindings_str = ", ".join(f"{k}={v!r}" for k, v in bound_args.items())
    bad_str = ", ".join(f"`{v}={bound_args[v]!r}`" for v in decimal_mul_vars)
    return (
        "CRITICAL ARITHMETIC FIX:\n"
        f"- Bound call inputs: ({bindings_str})\n"
        f"- Bug: Your code multiplies {bad_str} by 100, but {bad_str} is already a decimal fraction (< 1), scaling the result by 100x.\n"
        f"- Required change: Remove `* 100` and use `{decimal_mul_vars[0]}` directly with standard float arithmetic (do not use `Decimal`).\n\n"
    )


def _detect_undivided_pct(fn_src: str, bound_args: Dict[str, Any], callee_context: str = "") -> str:
    undivided_pct_vars = undivided_percentage_vars(fn_src, bound_args)
    percentage_named = [
        v for v in undivided_pct_vars
        if "pct" in v.lower() or "percent" in v.lower()
    ]
    if not percentage_named:
        return ""
    bindings_str = ", ".join(f"{k}={v!r}" for k, v in bound_args.items())
    bad_pct = ", ".join(f"`{k}={bound_args[k]!r}`" for k in percentage_named)
    callee_hint = ""
    if callee_context:
        m_callee = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", callee_context)
        if m_callee:
            callee_hint = f" or call `{m_callee.group(1)}(...)`"
    return (
        "CRITICAL ARITHMETIC FIX:\n"
        f"- Bound call inputs: ({bindings_str})\n"
        f"- Bug: {bad_pct} is a 0-100 percentage, not a decimal fraction, so multiplying by `{percentage_named[0]}` directly scales by {bound_args[percentage_named[0]]!r}x.\n"
        f"- Required change: Divide `{percentage_named[0]}` by 100 (`{percentage_named[0]} / 100`){callee_hint}, while keeping decimal rates (< 1) undivided.\n\n"
    )


def _detect_sign_inversion(fn_src: str, bound_args: Dict[str, Any], failure: str) -> str:
    sub_terms, add_terms = _subtracted_additive_terms_and_surplus(fn_src, failure)
    bindings_str = ", ".join(f"{k}={v!r}" for k, v in bound_args.items())
    if sub_terms:
        term = sub_terms[0]
        return (
            "CRITICAL ARITHMETIC FIX:\n"
            f"- Bound call inputs: ({bindings_str})\n"
            f"- Bug: Your code subtracts `{term}` instead of adding it, producing a total lower than expected.\n"
            f"- Required change: Replace `- {term}` with `+ {term}` using standard float arithmetic.\n\n"
        )
    if add_terms:
        term = add_terms[0]
        return (
            "CRITICAL ARITHMETIC FIX:\n"
            f"- Bound call inputs: ({bindings_str})\n"
            f"- Bug: Your code adds `{term}` instead of subtracting it, producing a total higher than expected.\n"
            f"- Required change: Replace `+ {term}` with `- {term}` using standard float arithmetic.\n\n"
        )
    return ""


def _detect_div_100_note(div_vars: List[str]) -> str:
    if not div_vars:
        return ""
    vlist = ", ".join(f"`{v}`" for v in div_vars)
    return (
        f"Note: Your code divides {vlist} by 100. "
        "If a rate argument is already a decimal fraction (such as 0.05 for 5%), "
        "use it directly without dividing by 100.\n\n"
    )


def build_numeric_diagnosis(
    fn_src: str,
    fn_name: str,
    failure: str,
    callee_context: str = "",
) -> str:
    """Build numeric/arithmetic guidance using modular AST + assertion detectors."""
    short = fn_name.rsplit(".", 1)[-1]
    if "..." in fn_src or not re.search(r"E\s+assert\s+[^\n]+", failure):
        return ""

    bound_args = bind_assertion_call_args(fn_src, short, failure)
    div_vars = _div_by_100_vars(fn_src)

    checks = (
        lambda: _detect_decimal_div_100(fn_src, bound_args, div_vars),
        lambda: _detect_decimal_mul_100(fn_src, bound_args),
        lambda: _detect_undivided_pct(fn_src, bound_args, callee_context),
        lambda: _detect_sign_inversion(fn_src, bound_args, failure),
        lambda: _detect_div_100_note(div_vars),
    )
    for check in checks:
        result = check()
        if result:
            return result
    return ""


def build_percentage_diagnosis(
    fn_src: str,
    fn_name: str,
    failure: str,
    callee_context: str = "",
) -> str:
    """Backwards-compatible alias for `build_numeric_diagnosis`."""
    return build_numeric_diagnosis(fn_src, fn_name, failure, callee_context=callee_context)


def _extract_assertion_sequence(failure: str, method_short: str) -> List[str]:
    """Extract sequential assert statements mentioning `method_short` from pytest failure output."""
    calls: List[str] = []
    for raw_line in failure.splitlines():
        stripped = raw_line.lstrip("> ").strip()
        if stripped.startswith("assert ") and f"{method_short}(" in stripped:
            if stripped not in calls:
                calls.append(stripped)
    return calls


def find_stale_cursor(fn_src: str, fn_name: str = ""):
    """Return (ts_attr, ts_arg) if `<arg> - self.<attr>` is read but self.<attr> is never assigned."""
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(fn_src))
    except SyntaxError:
        return None
    short = fn_name.rsplit(".", 1)[-1] if fn_name else ""
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    fnode = next((n for n in funcs if short and n.name == short), None) or next(
        (n for n in funcs if n.name != "__init__"), None
    )
    if fnode is None:
        return None
    params = {a.arg for a in fnode.args.args}
    written, pairs = set(), []
    for n in ast.walk(fnode):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    written.add(t.attr)
        if (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub)
                and isinstance(n.left, ast.Name) and n.left.id in params
                and isinstance(n.right, ast.Attribute)
                and isinstance(n.right.value, ast.Name) and n.right.value.id == "self"):
            pairs.append((n.right.attr, n.left.id))
    stale = [(a, p) for a, p in pairs if a not in written]
    return stale[0] if stale else None


def apply_stale_cursor_fix(source: str, fn_name: str, ts_attr: str, ts_arg: str) -> Optional[str]:
    """Insert `self.<ts_attr> = max(self.<ts_attr>, <ts_arg>)` right after the elapsed computation."""
    new_stmt = f"self.{ts_attr} = max(self.{ts_attr}, {ts_arg})"
    if new_stmt in source:
        return None
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            for stmt in node.body:
                seg = "".join(lines[stmt.lineno - 1 : stmt.end_lineno])
                if f"{ts_arg} - self.{ts_attr}" in seg:
                    first = lines[stmt.lineno - 1]
                    indent = first[: len(first) - len(first.lstrip(" \t"))]
                    lines.insert(stmt.end_lineno, f"{indent}{new_stmt}\n")
                    out = "".join(lines)
                    ast.parse(out)
                    return out
    return None


def try_deterministic_stale_cursor(cwd: str, target: str, fn: str, src: str):
    """Apply the stale-cursor fix, run pytest, restore the file on failure. Returns (ok, out) or None."""
    found = find_stale_cursor(_extract_func_source(src, fn), fn)
    if not found:
        return None
    ts_attr, ts_arg = found
    fixed = apply_stale_cursor_fix(src, fn.rsplit(".", 1)[-1], ts_attr, ts_arg)
    if not fixed:
        return None
    path = Path(cwd) / target
    path.write_text(fixed, encoding="utf-8")
    ok, out = run_pytest(cwd)
    if not ok:
        path.write_text(src, encoding="utf-8")
    return ok, out


def apply_deterministic_retry_result(
    res: Optional[Tuple[bool, str]],
    last_failure: Optional[str],
    last_failure_sig: Optional[Tuple[int, str]],
    same_failure_count: int,
    target_fp: Optional[Path] = None,
    restore_src: Optional[str] = None,
) -> Tuple[bool, Optional[str], Optional[Tuple[int, str]], int]:
    """Apply deterministic retry outcome without mutating model failure state on None or failed retry."""
    if res and res[0]:
        new_sig, new_count = update_pytest_failure_state(
            0, res[1], last_failure_sig, same_failure_count
        )
        return True, last_failure, new_sig, new_count
    if target_fp is not None and restore_src is not None:
        target_fp.write_text(restore_src, encoding="utf-8")
    return False, last_failure, last_failure_sig, same_failure_count


def build_stateful_diagnosis(
    fn_src: str,
    fn_name: str,
    failure: str,
    cwd: str = "",
    target_file: str = "",
) -> str:
    """Build state-transition guidance when a stateful method omits a required state update across sequential calls."""
    short = fn_name.rsplit(".", 1)[-1]
    if "..." in fn_src or not failure:
        return ""
    stateful_names = {
        "consume", "acquire", "release", "withdraw", "deposit",
        "enqueue", "dequeue", "put", "get", "increment", "decrement",
        "spend", "reserve", "allocate",
    }
    if short not in stateful_names and "self." not in fn_src:
        return ""

    import textwrap
    dedented = textwrap.dedent(fn_src)
    try:
        tree = ast.parse(dedented)
    except SyntaxError:
        return ""

    fnode = next(
        (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == short),
        None,
    )
    if fnode is None:
        return ""

    params = [a.arg for a in fnode.args.args if a.arg not in ("self", "cls")]
    if not params:
        return ""

    # Track self.<attr> reads, writes, and explicit resource deductions
    read_attrs: Set[str] = set()
    written_attrs: Set[str] = set()
    resource_deductions: Set[tuple[str, str]] = set()
    ts_cursor_pairs: List[tuple[str, str]] = []
    guarded_resources: List[tuple[str, str]] = []

    for node in ast.walk(fnode):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            if isinstance(node.ctx, ast.Load):
                read_attrs.add(node.attr)
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                written_attrs.add(node.attr)
        # Detect `self.<res_attr> -= <amt_param>`
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.target, ast.Attribute)
            and isinstance(node.target.value, ast.Name)
            and node.target.value.id == "self"
            and isinstance(node.value, ast.Name)
        ):
            resource_deductions.add((node.target.attr, node.value.id))
        # Detect `self.<res_attr> = self.<res_attr> - <amt_param>`
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "self"
            and isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Sub)
            and isinstance(node.value.left, ast.Attribute)
            and isinstance(node.value.left.value, ast.Name)
            and node.value.left.value.id == "self"
            and node.value.left.attr == node.targets[0].attr
            and isinstance(node.value.right, ast.Name)
        ):
            resource_deductions.add((node.targets[0].attr, node.value.right.id))
        # Detect `<ts_param> - self.<ts_attr>`
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if (
                isinstance(node.left, ast.Name)
                and node.left.id in params
                and isinstance(node.right, ast.Attribute)
                and isinstance(node.right.value, ast.Name)
                and node.right.value.id == "self"
            ):
                pair = (node.left.id, node.right.attr)
                if pair not in ts_cursor_pairs:
                    ts_cursor_pairs.append(pair)
        # Detect `self.<res_attr> >= <amt_param>`
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.GtE, ast.Gt)):
            if (
                isinstance(node.left, ast.Attribute)
                and isinstance(node.left.value, ast.Name)
                and node.left.value.id == "self"
                and len(node.comparators) == 1
                and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id in params
            ):
                rpair = (node.left.attr, node.comparators[0].id)
                if rpair not in guarded_resources:
                    guarded_resources.append(rpair)

    seq = _extract_assertion_sequence(failure, short)
    # Case 3: Cross-module collaborator persistence ignores passed timestamp/state argument
    if cwd and target_file:
        cross_diag = _diagnose_cross_module_callee_persistence(
            fnode, short, cwd, target_file
        )
        if cross_diag:
            return cross_diag

    if len(seq) < 2 and not ts_cursor_pairs:
        return ""

    # Extract existing replenishment + conditional deduction statements in `fnode` so the model preserves both
    preserved_lines: List[str] = []
    src_lines = dedented.splitlines()
    for stmt in fnode.body:
        seg = "\n".join(src_lines[stmt.lineno - 1 : getattr(stmt, "end_lineno", stmt.lineno)]).rstrip()
        if seg and ("self." in seg or "elapsed" in seg):
            preserved_lines.append(seg)

    preserve_block = ""
    if preserved_lines:
        formatted_preserved = "\n".join(f"    {line}" for line in preserved_lines)
        preserve_block = (
            "- Existing replenishment AND conditional deduction logic (MUST ALL remain intact; do NOT delete replenishment or collapse the `if` deduction into `return self.<attr> >= <amount>`):\n"
            f"{formatted_preserved}\n"
        )

    live_trace_block = ""
    if cwd and target_file:
        raw_seq_trace = trace_failing_call(cwd, target_file, fn_name, dedented, failure)
        if raw_seq_trace:
            live_trace_block = f"- Live execution trace across sequential calls:\n{raw_seq_trace}\n"

    seq_block = ""
    if seq:
        numbered = "\n".join(f"  {idx}. {line}" for idx, line in enumerate(seq, start=1))
        seq_block = f"- Observed sequential calls in failing test:\n{numbered}\n"

    # Case 1: Timestamp/cursor attribute read in `now - self.last_ts` but never updated on success
    stale_cursors = [(ts_arg, attr) for ts_arg, attr in ts_cursor_pairs if attr not in written_attrs]
    if stale_cursors:
        ts_arg, ts_attr = stale_cursors[0]
        if guarded_resources:
            res_attr, amt_arg = guarded_resources[0]
            steps_block = (
                "- Required ordered state transitions (keep ALL four steps — NEVER replace steps 3-4 with `return self.{res_attr} >= {amt_arg}`):\n"
                f"  1. Compute elapsed time and replenish `self.{res_attr}` capped at capacity (preserve the existing lines verbatim).\n"
                f"  2. Advance `self.{ts_attr} = max(self.{ts_attr}, {ts_arg})`.\n"
                f"  3. Keep `if self.{res_attr} >= {amt_arg}:` with `self.{res_attr} -= {amt_arg}` before `return True` (otherwise `self.{res_attr}` never decreases!).\n"
                "  4. Otherwise return `False` (do NOT add a cooldown guard that rejects the initial call).\n\n"
            )
        else:
            steps_block = (
                f"- Required change: Preserve the existing state-update lines verbatim and add `self.{ts_attr} = max(self.{ts_attr}, {ts_arg})` "
                "(do NOT remove existing replenishment logic or add a cooldown guard).\n\n"
            )
        return (
            "CRITICAL STATEFUL INVARIANT (PRESERVE EXISTING REPLENISHMENT + ADD MISSING UPDATE):\n"
            f"{seq_block}"
            f"{live_trace_block}"
            f"{preserve_block}"
            f"- Bug: `self.{ts_attr}` is read in `{ts_arg} - self.{ts_attr}` to compute elapsed time, "
            f"but `self.{ts_attr}` is never updated. Subsequent calls reuse the stale timestamp and over-refill state.\n"
            f"{steps_block}"
        )

    # Case 2: Resource checked (`self.tokens >= amount`) but never deducted (`self.tokens -= amount`)
    missing_deductions = [
        (res_attr, amt_arg)
        for res_attr, amt_arg in guarded_resources
        if (res_attr, amt_arg) not in resource_deductions
    ]
    if missing_deductions:
        res_attr, amt_arg = missing_deductions[0]
        return (
            "CRITICAL STATEFUL INVARIANT (PRESERVE EXISTING REPLENISHMENT + ADD MISSING DEDUCTION):\n"
            f"{seq_block}"
            f"{live_trace_block}"
            f"{preserve_block}"
            f"- Bug: `self.{res_attr}` is checked against `{amt_arg}`, but `self.{res_attr}` is never decremented when `{short}` succeeds.\n"
            f"- Required ordered state transitions: Preserve the existing replenishment lines verbatim, "
            f"and inside `if self.{res_attr} >= {amt_arg}:` deduct `self.{res_attr} -= {amt_arg}` before returning `True`.\n\n"
        )

    return ""


def _diagnose_cross_module_callee_persistence(
    fnode: ast.FunctionDef | ast.AsyncFunctionDef,
    caller_short: str,
    cwd: str,
    target_file: str,
) -> str:
    """Detect when a caller passes a timestamp/state keyword to a collaborator method that ignores it."""
    callee_calls: List[Tuple[str, Set[str]]] = []
    for node in ast.walk(fnode):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "self"
        ):
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            if kw_names:
                callee_calls.append((node.func.attr, kw_names))

    if not callee_calls:
        return ""

    root = Path(cwd)
    for py_path in project_python_files(cwd):
        if is_test_file(py_path) or py_path.name == "__init__.py":
            continue
        rel_mod = str(py_path.relative_to(root))
        if rel_mod == target_file:
            continue
        try:
            mod_src = py_path.read_text(encoding="utf-8")
            mod_tree = ast.parse(mod_src)
        except Exception:
            continue

        for cls_node in ast.walk(mod_tree):
            if not isinstance(cls_node, ast.ClassDef):
                continue
            methods = {
                m.name: m
                for m in cls_node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for callee_name, passed_kws in callee_calls:
                mnode = methods.get(callee_name)
                if mnode is None:
                    continue
                m_params = [a.arg for a in mnode.args.args if a.arg not in ("self", "cls")]
                if len(m_params) < 2:
                    continue
                used_names = {
                    n.id
                    for n in ast.walk(mnode)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
                ignored_kws = [
                    kw for kw in sorted(passed_kws) if kw in m_params and kw not in used_names
                ]
                if not ignored_kws:
                    continue

                ignored_param = ignored_kws[0]
                record_param = m_params[1]
                # Inspect sibling methods on the same collaborator class for `<ignored_param> - <rec>.<attr>`
                stale_rec_attr = ""
                sibling_reader = ""
                for sib_name, sib_node in methods.items():
                    if sib_name == callee_name:
                        continue
                    for sub in ast.walk(sib_node):
                        if (
                            isinstance(sub, ast.BinOp)
                            and isinstance(sub.op, ast.Sub)
                            and isinstance(sub.left, ast.Name)
                            and sub.left.id == ignored_param
                            and isinstance(sub.right, ast.Attribute)
                        ):
                            stale_rec_attr = sub.right.attr
                            sibling_reader = sib_name
                            break
                    if stale_rec_attr:
                        break

                if stale_rec_attr:
                    return (
                        "CRITICAL CROSS-MODULE STATE PERSISTENCE INVARIANT:\n"
                        f"- Root cause across `{target_file}` and `{rel_mod}`:\n"
                        f"  1. `{caller_short}` passes `{ignored_param}=...` into `{rel_mod}::{cls_node.name}.{callee_name}(..., {ignored_param}=...)`, "
                        f"but `{cls_node.name}.{callee_name}` ignores `{ignored_param}` and leaves `{record_param}.{stale_rec_attr}` stale.\n"
                        f"  2. `{rel_mod}::{cls_node.name}.{sibling_reader}` checks `({ignored_param} - rec.{stale_rec_attr})` for idle/TTL eviction, "
                        f"so records are evicted prematurely (or retained past TTL depending on boundary comparison).\n"
                        f"- Required fix separation:\n"
                        f"  - In `{rel_mod}::{cls_node.name}.{callee_name}`: when `{ignored_param} is not None`, update `{record_param}.{stale_rec_attr} = float({ignored_param})` before storing `{record_param}` (and verify strict `>` vs `>=` boundary semantics in `{sibling_reader}`).\n"
                        f"  - Keep `{stale_rec_attr}` as the activity/persistence timestamp governing idle-TTL eviction in `{sibling_reader}` (do NOT switch idle-TTL eviction to `last_ts`).\n"
                        f"  - Keep `last_ts` as a monotonic refill cursor (`max(float(now), last_ts)`): clamp negative elapsed time to `0.0` without rolling `last_ts` backward, and advance `last_ts` immediately after refill (even when a request is rejected for insufficient tokens).\n\n"
                    )
    return ""


STATE_MODEL_HINT_MARKER = "M8_STATE_MODEL_HINT_V1"


def _state_model_template_enabled() -> bool:
    """Return True only when the optional M8 state-model hint is enabled."""
    return os.environ.get("ENABLE_STATE_MODEL_TEMPLATE", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }


def build_state_model_template() -> str:
    """Return a compact, hint-assisted state-transition checklist when enabled."""
    if not _state_model_template_enabled():
        return ""
    return (
        "STATE MODEL REVIEW (hint-assisted):\n"
        f"{STATE_MODEL_HINT_MARKER}\n"
        "- Role separation: `updated_at` is the storage activity/persistence timestamp governing idle-TTL eviction (do NOT replace `updated_at` with `last_ts` in idle-TTL checks).\n"
        "- Monotonic refill cursor (`last_ts`): `last_ts` tracks the latest applied refill calculation and MUST NEVER decrease (`max(float(now), last_ts)`).\n"
        "- Backward/out-of-order timestamps (`now < last_ts`): clamp `elapsed` to `0.0` and preserve the existing `last_ts` — clamping elapsed time never authorizes rolling `last_ts` backward.\n"
        "- Operation order: compute clamped `elapsed`, apply refill capped at capacity, advance `last_ts = max(float(now), last_ts)` BEFORE checking insufficient balance (so rejected requests cannot double-count the same refill interval), then deduct if sufficient and persist.\n"
        "- Denied vs. accepted persistence: a rejected request (`tokens < cost`) advances `last_ts` (refill cursor) and persists the refilled tokens, but MUST NOT refresh `updated_at` (do not pass `now=now` to `save(...)` on the denied branch; only accepted requests refresh idle-activity `updated_at`).\n"
        "- Infer the exact idle-TTL boundary operator (`>` vs `>=`) from the tests; do not assume it.\n\n"
    )


def _log_state_model_hint_presence(messages: List[Dict[str, Any]]) -> bool:
    """Log the M8 marker only when it survives into the messages sent to the model."""
    if any(
        STATE_MODEL_HINT_MARKER in str(message.get("content", ""))
        for message in messages
    ):
        console.print(
            f"[dim]{STATE_MODEL_HINT_MARKER} present in outgoing request[/dim]"
        )
        return True
    return False


def build_function_prompt(target: str, fn: str, fn_src: str, test_src: str, failure: str, note: str = "", imports: str = "", class_context: str = "", goal: str = "", callee_context: str = "", trace: str = "", repo_context: str = "", diagnostic_fn_src: str = "", cwd: str = "") -> str:
    short = fn.rsplit(".", 1)[-1]
    msg = f"{note}\n\n" if note else ""
    # Surface bounded repo_context (e.g. upstream constants) while
    # relying on STRICT REPAIR RULES below to block unimported symbol calls.
    if repo_context:
        msg += (
            "Repository dependency & call context (read-only architectural overview):\n"
            f"```\n{repo_context}\n```\n\n"
        )
    arithmetic_src = diagnostic_fn_src or fn_src
    msg += build_numeric_diagnosis(
        arithmetic_src, short, failure, callee_context
    )
    msg += build_stateful_diagnosis(
        arithmetic_src, short, failure, cwd=cwd, target_file=target
    )
    msg += build_state_model_template()
    contracts_src = (Path(cwd) / target).read_text(encoding="utf-8") if (cwd and target and (Path(cwd) / target).exists()) else fn_src
    contracts_block = format_object_contracts(contracts_src, workspace_dir=cwd, fn_name=fn)
    if contracts_block:
        msg += f"{contracts_block}\n\n"
    if goal:
        msg += (
            "Original repair requirement (must be followed):\n"
            f"{goal}\n\n"
        )
    if test_src:
        msg += f"Failing test (do not change):\n```python\n{test_src}\n```\n\n"
    msg += f"Pytest says:\n{failure_evidence(failure)}\n\n"
    m_key = re.search(r"KeyError:\s*['\"]([^'\"]+)['\"]", failure)
    if m_key and callee_context and _case_fix_template_enabled():
        expected_keys = re.findall(r"expected lookup keys = \[([^\]]+)\]", callee_context)
        if expected_keys:
            raw_keys = re.findall(r"['\"]([^'\"]+)['\"]", expected_keys[0])
            if raw_keys and all(k.isupper() for k in raw_keys if k.isalpha()) and ".lower()" in fn_src:
                msg += (
                    "CRITICAL CASE-NORMALIZATION FIX:\n"
                    f"- Failure: `{m_key.group(0)}` because `{short}` normalizes input with `.lower()` while the downstream lookup requires UPPERCASE keys ({expected_keys[0]}).\n"
                    "- Required change: Replace `.lower()` with `.upper()` and keep calling the imported helper.\n\n"
                )
            elif raw_keys and all(k.islower() for k in raw_keys if k.isalpha()) and ".upper()" in fn_src:
                msg += (
                    "CRITICAL CASE-NORMALIZATION FIX:\n"
                    f"- Failure: `{m_key.group(0)}` because `{short}` normalizes input with `.upper()` while the downstream lookup requires lowercase keys ({expected_keys[0]}).\n"
                    "- Required change: Replace `.upper()` with `.lower()` and keep calling the imported helper.\n\n"
                )
    if imports:
        msg += f"Available imports in {target}:\n```python\n{imports}\n```\n\n"
    if class_context:
        msg += (
            f"Enclosing class context (existing attributes and constructor; do not change):\n"
            f"```python\n{class_context}\n```\n\n"
        )
    if callee_context:
        msg += (
            f"Imported local callee definitions (read-only context; do not modify here):\n"
            f"```python\n{callee_context}\n```\n\n"
        )
    body_note = (
        "previous attempt failed; inspect the math/logic and replace it"
        if "..." not in fn_src
        else "body removed, it was wrong"
    )
    msg += f"Current `{short}` in {target} ({body_note}):\n```python\n{fn_src}\n```\n\n"
    m = re.search(r">\s+assert (.+)", failure)
    if m:
        msg += f"The test asserts: {m.group(1)}. "
    if trace:
        msg += (
            "\n\nEvaluating the current implementation with the failing call's inputs gives:\n"
            f"```\n{trace}\n```\n"
            "Compare each value with what the test expects and change the step where it goes wrong.\n\n"
        )
    m_eval = re.search(r"E\s+assert\s+([^\n]+)", failure)
    if m_eval:
        msg += f"Latest assertion failure: {m_eval.group(1).strip()}.\n\n"

    msg += (
        f"STRICT REPAIR RULES for `{short}` in `{target}`:\n"
        f"1. Scope lock: You are rewriting ONLY `{short}` inside `{target}`. Do NOT call functions or reference constants "
        f"from other modules unless they appear in `Available imports in {target}` above (you cannot add imports here).\n"
        f"2. Generalize (no hardcoding): Compute results dynamically for all valid inputs. NEVER special-case literal input "
        f"values, magic test inputs, or expected assertion outputs.\n"
        f"3. Output format: Write the complete `{short}` with a correct body so the test passes. Keep the same name and signature. "
        f"Reply with just that one function in a ```python block, starting at column zero "
        f"with def or async def and four-space indentation. No class wrapper, imports, tests, or explanation."
    )
    return msg


def edit_error_text(result: Any) -> str:
    """Bounded single-line error string from a tool result."""
    text = result.get("error", result) if isinstance(result, dict) else result
    return re.sub(r"\s+", " ", str(text)).strip()[:500]


def describe_edit_rejection(fn_name: str, error: str) -> str:
    """Corrective guidance for the rewrite fallback, built from the real tool error."""
    return (
        f"The previous {fn_name or 'edit'} call was rejected.\n"
        f"Tool error: {error or 'no error text was returned'}\n"
        "Return a corrected implementation function in a single ```python block. "
        "Do not return JSON, tool calls, placeholders, or test-file changes."
    )


def _repo_graph_enabled() -> bool:
    """Return True when repo graph context injection is enabled (default on; set ENABLE_REPO_GRAPH=0 to disable)."""
    val = os.environ.get("ENABLE_REPO_GRAPH", "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


def _trace_prompt_enabled() -> bool:
    """Return True only when ENABLE_TRACE_PROMPT is explicitly enabled (opt-in; default off for 3B stability)."""
    return os.environ.get("ENABLE_TRACE_PROMPT", "").strip().lower() in {"1", "true", "yes", "on"}


def trace_failing_call(cwd: str, target: str, fn: str, src: str, failure: str) -> str:
    """Compact behavioral diagnosis of the failing call (summarized from raw sys.settrace output)."""
    if not (cwd and target and fn):
        return ""
    from tools.trace_eval import summarize_trace, trace_call, trace_pytest_node

    raw = ""
    if "." not in fn:
        node = find_func(src, fn)
        if node is not None:
            params = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
            bound = bind_assertion_call_args(src, fn, failure)
            if params and all(p in bound for p in params):
                raw = trace_call(cwd, target, fn, {p: bound[p] for p in params})

    if not raw:
        raw = trace_pytest_node(cwd, failure, target_module=target)
    return summarize_trace(raw, failure=failure)


def describe_rewrite_rejection(
    rewrite_error: Optional[str],
    rewrite_src: Optional[str],
    rewrite_fn: Optional[str],
    trace: str = "",
) -> str:
    """Build corrective guidance when a function/file rewrite candidate is rejected."""
    detail = ""
    if (
        rewrite_error == "Your function logic is unchanged."
        and rewrite_src
        and rewrite_fn
    ):
        fnode = find_func(rewrite_src, rewrite_fn)
        if fnode is not None:
            current_body = "\n".join(
                rewrite_src.splitlines()[fnode.lineno - 1 : fnode.end_lineno]
            )
            detail = (
                f"\nCurrent failing implementation (do NOT repeat this unchanged):\n"
                f"```python\n{current_body}\n```\n"
            )
            if trace:
                detail += (
                    "Evaluating it with the failing call's inputs gives:\n"
                    f"```\n{trace}\n```\n"
                )
            detail += (
                "Change the arithmetic or logic so it satisfies the failing assertion; "
                "compare each value above with what the test expects.\n"
            )
    if (
        rewrite_error
        and rewrite_error.startswith(("Do not drop required", "Do not remove collaborator call"))
        and rewrite_src
    ):
        try:
            tree = ast.parse(rewrite_src)
        except SyntaxError:
            tree = None
        if tree is not None:
            scope = find_func(rewrite_src, rewrite_fn) if rewrite_fn else tree
            scope = scope if scope is not None else tree
            preserved_calls: list[str] = []
            for node in ast.walk(scope):
                if isinstance(node, ast.Call):
                    callee = ast.unparse(node.func)
                    if f"{callee}(" in rewrite_error:
                        call_src = ast.get_source_segment(rewrite_src, node) or ast.unparse(node)
                        if call_src not in preserved_calls:
                            preserved_calls.append(call_src)
            if preserved_calls:
                detail += (
                    "\nPreserve these original collaborator call signatures (including all arguments):\n"
                    + "\n".join(f"- `{c}`" for c in preserved_calls)
                    + "\n"
                )
    return (
        "Rewrite rejected; original file was not changed. "
        f"Reason: {rewrite_error or 'No candidate produced.'} "
        f"{detail}"
        "Return one complete corrected function in a Python code block. "
        "Start def at column zero and use normal four-space body indentation."
    )


def build_rewrite_prompt(target: str, src: str, failure: str = "", tests: str = "", note: str = "", goal: str = "") -> str:
    msg = f"{note}\n\n" if note else ""
    if goal:
        msg += (
            "Original repair requirement (must be followed):\n"
            f"{goal}\n\n"
        )
    msg += f"Tests (do not change):\n```python\n{tests}\n```\n\n" if tests else ""
    msg += f"Current contents of {target}:\n```python\n{src}\n```\n"
    if failure:
        msg += f"\nLatest pytest failure:\n{failure}\n"
    msg += (
        f"\nFix the bug in {target} so the tests pass. Keep all existing function names and imports. "
        f"Reply with ONLY the complete corrected {target} in one ```python block. No tests, no explanation."
    )
    return msg


def extract_inline_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Extract tool calls from Python literals, JSON, or named tool-call syntax."""
    if not content:
        return []

    allowed_tools = {
        "read_file", "patch_file", "write_file", "run_command",
        "list_dir", "tree_view", "search_text", "detect_test_command",
        "repository_summary", "index_python_file",
    }
    calls: List[Dict[str, Any]] = []

    def normalize(name: Any, args: Any) -> Optional[Dict[str, Any]]:
        if name not in allowed_tools:
            return None
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                try:
                    args = ast.literal_eval(args)
                except (ValueError, SyntaxError):
                    return None
        if not isinstance(args, dict):
            return None
        return {"name": name, "arguments": args}

    # First handle fenced Python-style literals, including triple-quoted content.
    for match in re.finditer(r"```(?:python|json)?\s*(.*?)```", content, re.S | re.I):
        block = match.group(1).strip()
        try:
            node = ast.parse(block, mode="eval").body
        except SyntaxError:
            continue

        try:
            if isinstance(node, ast.Dict):
                obj = ast.literal_eval(node)
                if isinstance(obj, dict):
                    call = normalize(
                        obj.get("name"),
                        obj.get("arguments", obj.get("parameters")),
                    )
                    if call:
                        calls.append(call)

            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in allowed_tools and len(node.args) == 1:
                    args = ast.literal_eval(node.args[0])
                    call = normalize(node.func.id, args)
                    if call:
                        calls.append(call)
        except (ValueError, SyntaxError, TypeError):
            continue

    if calls:
        return calls

    # Preserve support for existing JSON and inline tool-call formats.
    decoder = json.JSONDecoder()

    for match in re.finditer(
        r"\b(" + "|".join(sorted(allowed_tools)) + r")\s*\(\s*\{",
        content,
    ):
        try:
            args, _ = decoder.raw_decode(content, content.find("{", match.start()))
            if isinstance(args, dict):
                calls.append({"name": match.group(1), "arguments": args})
        except json.JSONDecodeError:
            pass

    if calls:
        return calls

    idx = 0
    while idx < len(content):
        brace = content.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(content, brace)
            if isinstance(obj, dict) and "name" in obj:
                call = normalize(
                    obj["name"],
                    obj.get("arguments", obj.get("parameters")),
                )
                if call:
                    calls.append(call)
            idx = end_idx
        except json.JSONDecodeError:
            idx = brace + 1

    return calls

def show_git_diff_and_checkpoint(working_dir: str) -> List[str]:
    """Displays changed files and colorized diff for the active workspace."""
    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=working_dir,
        capture_output=True,
        text=True,
    )
    if status_proc.returncode != 0:
        return []

    changed_files = [line.strip() for line in status_proc.stdout.splitlines() if line.strip()]
    if not changed_files:
        return []

    table = Table(title="Modified / Untracked Files (QA Checkpoint)")
    table.add_column("Status & File", style="cyan")
    for item in changed_files:
        table.add_row(item)
    console.print(table)

    diff_proc = subprocess.run(
        ["git", "diff"],
        cwd=working_dir,
        capture_output=True,
        text=True,
    )
    if diff_proc.stdout.strip():
        console.print(Panel(Syntax(diff_proc.stdout, "diff", theme="monokai"), title="Git Diff"))

    return changed_files


def run_coding_agent() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]AutoGPT Autonomous GitHub Coding Agent[/bold cyan]\n"
            "[dim]Dynamic Tool Execution • Test-Driven Verification • PR Orchestration[/dim]"
        )
    )

    user_goal = Prompt.ask("[bold green]Enter Coding Task / Target Repo[/bold green]")

    orig_cwd = os.getcwd()
    while True:
        target_input = Prompt.ask(
            "[bold green]Enter the workspace directory for this task (required; no default)[/bold green]"
        ).strip()

        if not target_input:
            console.print("[yellow]A workspace directory is required. The current directory will not be assumed.[/yellow]")
            continue

        candidate = Path(target_input).expanduser()
        if not candidate.is_absolute():
            candidate = Path(orig_cwd) / candidate

        if not candidate.is_dir():
            console.print(f"[red]Not a directory: {candidate}[/red]")
            continue

        target_working_dir = str(candidate.resolve())
        break

    os.chdir(target_working_dir)
    console.print(f"[dim]Switched active workspace to: {Path.cwd()}[/dim]")

    resolved_agent_model = (os.getenv("MODEL") or CODER_MODEL).strip()
    provider_cfg = resolve_provider_config(
        resolved_agent_model,
        default_base_url=LLM_BASE_URL,
        default_api_key=LLM_API_KEY,
    )
    episode_tracker = EpisodeTracker(
        provider=provider_cfg["provider"],
        model=provider_cfg["model"],
        endpoint=provider_cfg["endpoint"],
    )
    default_retries = "0" if provider_cfg["provider"] == "ollama" else "1"
    client = OpenAI(
        base_url=provider_cfg["endpoint"],
        api_key=provider_cfg["api_key"] or "missing-api-key",
        timeout=float(os.getenv("LLM_TIMEOUT", "180.0")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", default_retries)),
    )

    recent_memories = []  # Disabled memory injection: recent_memories = load_recent_memories(limit=5)
    memory_context = "\n".join(f"- {m.get('entry', '')}" for m in recent_memories) if recent_memories else "None"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task: {user_goal}\n"
                f"Working Directory: {Path.cwd()}\n"
                f"Recent Memory Context:\n{memory_context}"
            ),
        },
    ]

    required_files = extract_mentioned_files(user_goal)
    files_read: Set[str] = set()
    files_modified = False
    files_modified_set: Set[str] = set()
    needs_test_verification = False
    from tools.file_tools import set_readonly_tests

    task_type = classify_goal(user_goal)
    set_readonly_tests(task_type == "repair")
    repair_state: Dict[str, str] = {}
    baseline_sources: Dict[str, str] = {}
    if task_type == "repair":
        requires_test_pass = True
        det_info = detect_test_command(target_working_dir)
        test_cmd = det_info.get("command", "python -m pytest")
        console.print(f"[bold cyan]✓ Repair workflow: detected `{test_cmd}`, running initial test suite...[/bold cyan]")
        init_res = dispatch_tool("run_command", {"command": test_cmd, "cwd": target_working_dir})
        init_exit = int(init_res.get("exit_code", 1)) if isinstance(init_res, dict) else 1
        init_out = (
            f"{init_res.get('stdout', '')}\n{init_res.get('stderr', '')}".strip()
            if isinstance(init_res, dict)
            else str(init_res)
        )
        goal_files = re.findall(r"([\w./-]+\.py)", user_goal)
        tb_paths = [
            p for p in goal_files
            if (Path(target_working_dir) / p).exists()
            and "site-packages" not in p
        ]

        if is_valid_pytest_pass(init_res if isinstance(init_res, dict) else {}):
            tests_verified = True
            last_pytest_exit_code = 0
            console.print("[bold green]✓ Initial test suite already passing![/bold green]")
        else:
            last_pytest_exit_code = init_exit
            goal_files = re.findall(r"([\w./-]+\.py)", user_goal)
            failed_test_paths = re.findall(r"FAILED\s+([\w./-]+\.py)::", init_out)
            raw_tb_paths = re.findall(r"([\w./-]+\.py):\d+", init_out)
            seed_tb_paths = [
                p
                for p in (raw_tb_paths + failed_test_paths + goal_files)
                if (Path(target_working_dir) / p).exists() and "site-packages" not in p
            ]
            tb_paths = expand_local_imports(seed_tb_paths, target_working_dir)
            if not tb_paths:
                tb_paths = [
                    f for f in goal_files
                    if (Path(target_working_dir) / f).exists()
                ]
            console.print(f"[cyan]Repair bootstrap files:[/cyan] {tb_paths}")
            non_test_files = [p for p in tb_paths if not is_test_file(Path(p))]
            test_files = [p for p in tb_paths if is_test_file(Path(p))]
            for p in non_test_files:
                fp = Path(target_working_dir) / p
                if fp.exists():
                    baseline_sources[p] = fp.read_text(encoding="utf-8")

            excerpt_names = failure_names(init_out)
            excerpt_chars = int(os.getenv("REPAIR_EXCERPT_CHARS", "2000"))
            implementation_sections: List[str] = []
            for rel_f in non_test_files[:3]:
                full_f = Path(target_working_dir) / rel_f
                files_read.add(rel_f)
                files_read.add(str(full_f))
                source = full_f.read_text(encoding="utf-8")
                file_excerpt_names = qualify_excerpt_names(
                    init_out, excerpt_names, source
                )
                implementation_sections.append(
                    f"--- {rel_f} ---\n"
                    f"{build_excerpt(source, file_excerpt_names, excerpt_chars)}"
                )

            test_sections: List[str] = []
            for rel_f in test_files[:2]:
                full_f = Path(target_working_dir) / rel_f
                files_read.add(rel_f)
                files_read.add(str(full_f))
                test_sections.append(
                    f"--- {rel_f} ---\n"
                    f"{full_f.read_text(encoding='utf-8')[:2000]}"
                )

            implementation_blob = "\n\n".join(implementation_sections)
            test_blob = "\n\n".join(test_sections)
            failing_tests = [
                t.replace("::", ".")
                for t in re.findall(r"FAILED\s+[\w./-]+::([\w:]+)", init_out)
            ]
            repair_state = {
                "framework": det_info.get("framework", "pytest"),
                "failing_file": non_test_files[0] if non_test_files else (tb_paths[0] if tb_paths else "unknown"),
                "failing_test": failing_tests[0] if failing_tests else "unknown",
                "goal": "fix bug and rerun tests",
            }
            plan_section = ""
            if os.getenv("ENABLE_REPAIR_PLAN", "0") == "1":
                repair_plan = build_repair_plan(
                    failure=init_out,
                    candidates=non_test_files,
                    cwd=target_working_dir,
                )
                rendered_plan = format_repair_plan_prompt(repair_plan)
                if rendered_plan:
                    plan_section = f"{rendered_plan}\n\n"
            initial_diagnostic_section = ""
            ranked_targets = rank_repair_targets(
                init_out, non_test_files, target_working_dir
            )
            if not ranked_targets:
                pt_file, pt_fn = pick_target(init_out, non_test_files, target_working_dir)
                if pt_file and pt_fn:
                    ranked_targets = [(pt_file, pt_fn)]
            if not ranked_targets:
                for rel_impl in non_test_files:
                    impl_p = Path(target_working_dir) / rel_impl
                    if not impl_p.is_file():
                        continue
                    try:
                        impl_tree = ast.parse(impl_p.read_text(encoding="utf-8"))
                    except SyntaxError:
                        continue
                    for node in ast.walk(impl_tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                            if f"{node.name}(" in init_out:
                                ranked_targets.append((rel_impl, node.name))
            diag_blocks: List[str] = []
            seen_diag_pairs: Set[tuple[str, str]] = set()
            for cand_file, cand_fn in ranked_targets:
                if not cand_file or not cand_fn or (cand_file, cand_fn) in seen_diag_pairs:
                    continue
                seen_diag_pairs.add((cand_file, cand_fn))
                cand_path = Path(target_working_dir) / cand_file
                if not cand_path.is_file():
                    continue
                cand_source = cand_path.read_text(encoding="utf-8")
                cand_func_src = _extract_func_source(cand_source, cand_fn)
                parts = []
                num_d = build_numeric_diagnosis(cand_func_src, cand_fn, init_out)
                if num_d:
                    parts.append(num_d.strip())
                state_d = build_stateful_diagnosis(
                    cand_func_src,
                    cand_fn,
                    init_out,
                    cwd=target_working_dir,
                    target_file=cand_file,
                )
                if state_d:
                    parts.append(state_d.strip())
                cand_diag = "\n\n".join(parts)
                if cand_diag:
                    diag_blocks.append(f"[{cand_file}::{cand_fn}]\n{cand_diag.strip()}")
            if diag_blocks:
                initial_diagnostic_section = (
                    "READ-ONLY INVARIANT DIAGNOSIS:\n"
                    + "\n\n".join(diag_blocks)
                    + "\n\n"
                )

            repo_context_section = ""
            if not plan_section:
                _repo_ctx = _build_repo_context(target_working_dir, init_out, target="")
                if _repo_ctx:
                    repo_context_section = (
                        "CROSS-MODULE CALL & DEPENDENCY CONTEXT:\n"
                        + _repo_ctx
                        + "\n\n"
                    )

            messages[-1]["content"] = (
                f"{user_goal}\n\n"
                f"Initial `{test_cmd}` failed (exit_code={init_exit}):\n{init_out}\n\n"
                f"IMPLEMENTATION FILES — ONLY THESE MAY BE MODIFIED:\n"
                f"{implementation_blob or '(No implementation files loaded; inspect the target with read_file.)'}\n\n"
                f"READ-ONLY TEST EVIDENCE — NEVER USE AS PATCH TARGETS:\n"
                f"{test_blob or '(No test source files loaded.)'}\n\n"
                f"{initial_diagnostic_section}"
                f"{build_state_model_template()}"
                f"{plan_section}"
                f"{repo_context_section}"
                "Repair rules:\n"
                "1. Modify only requested implementation files, and edit each function ONLY inside the exact file where it is defined.\n"
                "2. Copy patch_file target_block verbatim from that target implementation file, never from another module or test file.\n"
                "3. Generalize the fix across all inputs; never hardcode literal tier names or expected values from test assertions.\n"
                "4. Do not modify tests or unrelated files unless explicitly requested.\n"
                "5. Read and correct any failed patch using its returned tool result.\n"
                "6. Run the full pytest suite after a successful implementation edit.\n"
                "Call `patch_file` or `write_file` now to fix the bug."
            )
            console.print(
                f"[bold yellow]✓ Loaded repair context: "
                f"{len(implementation_sections)} implementation file(s), "
                f"{len(test_sections)} read-only test file(s)[/bold yellow]"
            )
    if task_type in ("architecture", "review"):
        arch_required = set(required_files) if required_files else {"agent.py", "config.py", "planner.py"}
        repo_info = dispatch_tool("repository_summary", {"root": target_working_dir})
        messages.append({
            "role": "system",
            "content": f"Repository file list (ground truth - do NOT invent any filenames outside this list): {repo_info.get('files', [])}",
        })
        existing_paths = [str(Path(target_working_dir) / rel) for rel in sorted(arch_required) if (Path(target_working_dir) / rel).exists()]
        for rel_path in sorted(arch_required):
            full_path = Path(target_working_dir) / rel_path
            if full_path.exists():
                files_read.add(rel_path)
                files_read.add(str(full_path))
        if existing_paths:
            digest = format_repo_digest(existing_paths)
            console.print(f"[bold cyan]✓ Indexed AST digest for {sorted(arch_required)} ({len(digest)} chars)[/bold cyan]")
            messages[0] = {
                "role": "system",
                "content": (
                    "You are a senior software architect. Summarize the repository architecture strictly from "
                    "the AST symbol digest provided below. Only cite files, classes, functions, and variables "
                    "listed in the digest. Never invent names."
                ),
            }
            messages.append({
                "role": "user",
                "content": f"Goal: {user_goal}\n\nAST Repository Digest:\n\n{digest}",
            })
    last_failure_sig: Optional[Tuple[int, str]] = None
    same_failure_count = 0
    required_files = extract_mentioned_files(user_goal)
    tests_verified = False
    noop_rejected = False
    edit_rejected = False
    last_edit_error = ""
    last_edit_fn = ""
    empty_fallback_no_tools = False
    last_pytest_exit_code: Optional[int] = None
    cmd_failure_counts: Dict[Tuple[str, int, str], int] = {}
    rewrite_requested = False
    rewrite_rejection_streak = 0
    rewrite_rejection_reasons: List[str] = []
    visited_rewrite_targets: Set[Tuple[str, str]] = set()
    rewrite_attempts = 0
    rewrite_total_attempts = 0
    rewrite_target: Optional[str] = None
    rewrite_fn: Optional[str] = None
    rewrite_src: Optional[str] = None
    last_failure = ""
    empty_streak = 0
    reasoning_loop_streak = 0
    non_mutating_streak = 0
    unchanged_read_counts: Dict[Tuple[str, str], int] = {}
    recent_reasoning_history: List[str] = []
    last_edit_path = ""
    rejected_patch_sigs: Set[Tuple[str, str, str, str]] = set()
    patch_noop_streak = 0
    patch_dispatch_counts: Dict[str, int] = {}
    max_patch_dispatches_per_path = 6
    fn_context_retried: set[tuple[str, str]] = set()
    rejection_streak = 0
    last_sig = None
    repeat_streak = 0
    no_tool_response_streak = 0
    read_only_task = any(k in user_goal.lower() for k in ("search_text", "detect_test_command", "repository_summary", "find all", "search ", "locate ", "explain", "summarize", "do not modify", "report failures only"))
    requires_test_pass = (not read_only_task) and ((not any(user_goal.lower().strip().startswith(p) for p in ("find ", "search ", "locate ", "where ", "list ", "explain ", "summarize "))) and (any(k in user_goal.lower() for k in ("fix", "patch", "pytest", "test", "bug"))))
    deterministic_tried = False
    deterministic_fix = False
    deterministic_fix_succeeded = False
    max_turns = 30

    try:
        for turn in range(1, max_turns + 1):
            console.print(f"\n[bold magenta]── Turn {turn}/{max_turns} Reasoning & Planning... ──[/bold magenta]")

            try:
                active_model = CODER_MODEL if task_type == "repair" else LLM_MODEL
                repair_tools = [
                    t for t in TOOL_DEFINITIONS
                    if t["function"]["name"] in ("patch_file", "write_file", "read_file", "run_command")
                ]
                compacted_messages = compact_message_history(messages)
                _log_state_model_hint_presence(compacted_messages)
                req_kwargs: Dict[str, Any] = {
                    "model": active_model,
                    "messages": compacted_messages,
                    "temperature": 0.35 if (rejection_streak > 0 or rewrite_rejection_streak > 0) else 0.15,
                    "max_tokens": int(os.getenv("REPAIR_MAX_TOKENS", "512")) if task_type == "repair" else 512,
                    "frequency_penalty": 0.2,
                    "extra_body": {"options": {"num_ctx": 8192}},
                }
                if not rewrite_requested and not empty_fallback_no_tools:
                    if task_type == "repair":
                        req_kwargs["tools"] = repair_tools
                    else:
                        req_kwargs["tools"] = TOOL_DEFINITIONS
                    req_kwargs["tool_choice"] = "auto"
                if provider_cfg["provider"] == "ollama":
                    req_kwargs = apply_seed_options(
                        req_kwargs, attempt=rejection_streak + rewrite_rejection_streak
                    )
                turn_res = call_glm_turn(
                    client,
                    req_kwargs,
                    provider=provider_cfg["provider"],
                    tracker=episode_tracker,
                )
                response = turn_res.response
                episode_tracker.save()
            except (APITimeoutError, APIConnectionError, APIError) as exc:
                episode_tracker.save()
                empty_streak += 1
                console.print(f"[bold yellow]⚠ {provider_cfg['provider']} runner error ({empty_streak}/3): {exc}[/bold yellow]")
                if empty_streak >= 3:
                    console.print(f"[bold red]✗ {provider_cfg['provider']} failed 3 consecutive times; aborting.[/bold red]")
                    break
                continue

            msg = response.choices[0].message

            if not (msg.content or "").strip() and not msg.tool_calls:
                empty_streak += 1
                console.print(f"[bold yellow]⚠ Empty model reply ({empty_streak}/3)[/bold yellow]")
                if empty_streak < 3:
                    if task_type == "repair" and not rewrite_requested and requires_test_pass and not files_modified:
                        empty_fallback_no_tools = True
                    if task_type == "repair":
                        empty_fallback_no_tools = False
                        recap = (
                            "Repair State:\n"
                            f"- Test framework: {repair_state.get('framework', 'pytest')}\n"
                            f"- Failing file: {repair_state.get('failing_file', 'unknown')}\n"
                            f"- Failing test: {repair_state.get('failing_test', 'unknown')}\n"
                            f"- Goal: {repair_state.get('goal', 'fix bug and rerun tests')}\n"
                            "Output ONLY the complete corrected Python file inside a single ```python code block (no prose, no tool calls)."
                        )
                        messages.append({"role": "system", "content": recap})
                    continue
                if empty_streak >= 3:
                    console.print("[bold red]✗ Model returned 3 empty replies; aborting.[/bold red]")
                    break
            elif (
                not rewrite_requested
                and (msg.content or "").strip()
                and detect_repetitive_reasoning_block((msg.content or "").strip())
            ):
                empty_streak = 0
                raw_thought = (msg.content or "").strip()
                reasoning_loop_streak += 1
                if reasoning_loop_streak >= 2:
                    console.print(
                        "[bold red]✗ Loop Guard: intra-turn degenerate reasoning loop detected; aborting.[/bold red]"
                    )
                    break
                console.print("[bold yellow]⚠ Loop Guard: intra-turn repetitive reasoning detected; requesting concise action.[/bold yellow]")
                messages.append({"role": "assistant", "content": raw_thought[:600]})
                messages.append({
                    "role": "system",
                    "content": (
                        "Loop Guard: Your previous thought degenerated into repeated text. "
                        "Stop repeating prose and emit ONLY a single concise `patch_file` tool call or conclude."
                    ),
                })
                continue
            else:
                empty_streak = 0
                raw_thought = (msg.content or "").strip()
                if not rewrite_requested and raw_thought and detect_reasoning_loop(recent_reasoning_history, raw_thought):
                    reasoning_loop_streak += 1
                    if reasoning_loop_streak >= 3:
                        console.print(
                            "[bold red]✗ Loop Guard: repeated reasoning 3 times without progress; aborting.[/bold red]"
                        )
                        break
                    console.print("[bold yellow]⚠ Loop Guard: repetitive reasoning detected; forcing concrete action or exit.[/bold yellow]")
                    messages.append({"role": "assistant", "content": raw_thought})
                    messages.append({
                        "role": "system",
                        "content": (
                            "Loop Guard: You are repeating an earlier diagnosis without changing code. "
                            "Do NOT re-read files or restate the same theory. Either emit ONE concrete `patch_file` "
                            "tool call testing a single new hypothesis or conclude without tool calls."
                        ),
                    })
                    recent_reasoning_history.append(" ".join(raw_thought.split()))
                    continue
                reasoning_loop_streak = 0
                if raw_thought:
                    recent_reasoning_history.append(" ".join(raw_thought.split()))

            # Process code-only rewrite responses before generic no-tool handling.
            if rewrite_requested and (msg.content or "").strip():
                candidate = None
                rewrite_error = None
                code = extract_code_block(msg.content or "")

                if rewrite_target is None or rewrite_src is None:
                    rewrite_error = "Rewrite state is incomplete."
                elif code is not None and rewrite_fn:
                    candidate, rewrite_error = apply_function_rewrite(
                        rewrite_src, rewrite_fn, code
                    )
                    if candidate is not None and rewrite_error is None:
                        rewrite_error = validate_rewrite(rewrite_src, candidate)
                    if candidate is not None and rewrite_error is None:
                        rewrite_error = validate_new_imports(
                            rewrite_src, candidate, target_working_dir
                        )
                    if candidate is not None and rewrite_error is None:
                        rewrite_error = module_level_code_error(candidate)
                elif code is not None:
                    candidate = code.rstrip() + "\n"
                    rewrite_error = validate_rewrite(rewrite_src, candidate)
                    if rewrite_error is None:
                        rewrite_error = validate_new_imports(
                            rewrite_src, candidate, target_working_dir
                        )
                    if rewrite_error is None:
                        rewrite_error = validate_patch_relevance(
                            rewrite_src, candidate, user_goal
                        )
                    if rewrite_error is None:
                        rewrite_error = module_level_code_error(candidate)
                else:
                    candidate = salvage_unified_diff(
                        rewrite_src, msg.content or ""
                    )
                    if candidate is None:
                        rewrite_error = (
                            "No valid Python code block or applicable diff was returned. "
                            "Return the corrected function in a ```python block."
                        )
                    else:
                        rewrite_error = validate_new_imports(
                            rewrite_src, candidate, target_working_dir
                        )
                        if rewrite_error is None:
                            rewrite_error = validate_patch_relevance(
                                rewrite_src, candidate, user_goal
                            )
                        if rewrite_error is None:
                            rewrite_error = module_level_code_error(candidate)

                if candidate is not None and rewrite_error is None:
                    try:
                        ast.parse(candidate)
                    except SyntaxError as exc:
                        rewrite_error = f"Invalid Python syntax: {exc}"

                if candidate is not None and rewrite_error is None:
                    from tools.name_check import undefined_name_error
                    rewrite_error = undefined_name_error(rewrite_src or "", candidate)
                if candidate is not None and rewrite_error is None:
                    rewrite_error = validate_domain_attributes(
                        candidate,
                        target_working_dir,
                        original_src=rewrite_src,
                        target_path=(Path(target_working_dir) / rewrite_target) if rewrite_target else None,
                    )
                if candidate is not None and rewrite_error is None:
                    rewrite_error = dropped_imported_helper_error(rewrite_src or "", candidate, rewrite_fn)
                if candidate is None or rewrite_error is not None:
                    messages.append({
                        "role": "assistant",
                        "content": msg.content or "",
                    })
                    pivot_cands = [
                        cand for cand in tb_paths
                        if not is_test_file(Path(cand)) and (Path(target_working_dir) / cand).exists()
                    ]
                    pivot = _find_undefined_symbol_target(
                        target_working_dir,
                        rewrite_target or "",
                        rewrite_fn or "",
                        rewrite_error or "",
                        last_failure or init_out,
                        pivot_cands,
                    )
                    reason_key = rewrite_error or "No candidate produced."
                    rewrite_rejection_reasons.append(reason_key)
                    if (
                        pivot is None
                        and rewrite_target
                        and (
                            should_rotate(rewrite_rejection_reasons)
                            or rewrite_rejection_streak >= 2
                        )
                    ):
                        visited_rewrite_targets.add((rewrite_target, rewrite_fn or ""))
                        rotated = _next_unvisited_target(
                            last_failure or init_out,
                            pivot_cands,
                            target_working_dir,
                            visited_rewrite_targets,
                        )
                        if rotated[0] and rotated != (rewrite_target, rewrite_fn or ""):
                            pivot = rotated
                    if pivot is not None:
                        alt_file, alt_fn = pivot
                        alt_src = (Path(target_working_dir) / alt_file).read_text(encoding="utf-8")
                        rewrite_target = alt_file
                        rewrite_fn = alt_fn
                        rewrite_src = alt_src
                        rewrite_rejection_streak = reset_rejections(rewrite_rejection_reasons)
                        console.print(
                            f"[bold cyan]→ Re-attributed failing target to {alt_file}::{alt_fn or '<module>'}[/bold cyan]"
                        )
                        alt_fn_src = function_source_for_prompt(
                            alt_src,
                            alt_fn or "",
                            show_existing_body=True,
                        )
                        messages.append({
                            "role": "user",
                            "content": build_function_prompt(
                                alt_file,
                                alt_fn,
                                alt_fn_src,
                                failing_test_source(target_working_dir, last_failure or init_out),
                                last_failure or init_out,
                                note=(
                                    f"Previous rewrite referenced `{alt_fn}` which is defined in `{alt_file}`. "
                                    f"Fix `{alt_fn}` directly in `{alt_file}`."
                                ),
                                imports=module_imports(alt_src),
                                class_context=enclosing_class_context(alt_src, alt_fn),
                                goal=user_goal,
                                callee_context=local_callee_context(alt_src, alt_fn, target_working_dir),
                                trace=(
                                    trace_failing_call(
                                        target_working_dir,
                                        alt_file,
                                        alt_fn or "",
                                        alt_src,
                                        last_failure or init_out,
                                    )
                                    if _trace_prompt_enabled()
                                    else ""
                                ),
                                repo_context=_build_repo_context(
                                    target_working_dir,
                                    last_failure or init_out,
                                    target=alt_file,
                                ),
                            ),
                        })
                        continue
                    rewrite_trace = (
                        trace_failing_call(
                            target_working_dir,
                            rewrite_target or "",
                            rewrite_fn or "",
                            rewrite_src or "",
                            last_failure or init_out,
                        )
                        if _trace_prompt_enabled()
                        else ""
                    )
                    messages.append({
                        "role": "system",
                        "content": describe_rewrite_rejection(
                            rewrite_error,
                            rewrite_src,
                            rewrite_fn,
                            trace=rewrite_trace,
                        ),
                    })
                    rewrite_rejection_streak += 1
                    console.print(
                        f"[bold yellow]⚠ Rewrite rejected ({rewrite_rejection_streak}/3): {rewrite_error}[/bold yellow]"
                    )
                    if rewrite_rejection_streak >= 3:
                        console.print("[bold red]✗ Three consecutive rewrite rejections; aborting fallback.[/bold red]")
                        break
                    continue

                rewrite_rejection_streak = reset_rejections(rewrite_rejection_reasons)
                target_path = Path(target_working_dir) / rewrite_target
                target_path.write_text(candidate, encoding="utf-8")

                files_modified = True
                files_modified_set.add(rewrite_target)
                requires_test_pass = True
                tests_verified = False
                needs_test_verification = True
                rewrite_requested = False

                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                })

                console.print(
                    f"[bold green]✓ Validated rewrite applied to {rewrite_target}[/bold green]"
                )

                ok, out = run_pytest(target_working_dir)
                last_failure = out
                last_pytest_exit_code = 0 if ok else 1
                last_failure_sig, same_failure_count = update_pytest_failure_state(
                    last_pytest_exit_code, out, last_failure_sig, same_failure_count
                )

                if ok:
                    tests_verified = True
                    last_pytest_exit_code = 0
                    needs_test_verification = False
                    console.print(
                        "[bold green]✓ Rewrite verification passed: pytest exited with 0![/bold green]"
                    )
                    break

                tests_verified = False
                unedited_siblings = [
                    str(p.relative_to(Path(target_working_dir)))
                    for p in project_python_files(target_working_dir)
                    if not is_test_file(p)
                    and p.name != "__init__.py"
                    and str(p.relative_to(Path(target_working_dir))) not in files_modified_set
                ]
                sibling_hint = (
                    f" Also inspect/fix unedited collaborator module(s): {unedited_siblings} if the remaining failure originates in shared storage/state."
                    if unedited_siblings
                    else ""
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Rewrite applied to {rewrite_target}, but pytest still fails.{sibling_hint}\n"
                            f"Remaining failure output:\n{out[-3000:]}"
                        ),
                    }
                )
                last_pytest_exit_code = 1
                needs_test_verification = True
                rewrite_attempts += 1
                rewrite_total_attempts += 1

                if rewrite_limit_reached(rewrite_attempts, rewrite_total_attempts):
                    console.print(
                        "[bold red]✗ Rewrite budget spent and pytest still fails; "
                        "stopping to avoid an endless repair loop.[/bold red]"
                    )
                    break

                # Re-evaluate failing target from fresh pytest output after partial repair.
                cands = [
                    cand for cand in tb_paths
                    if not is_test_file(Path(cand)) and (Path(target_working_dir) / cand).exists()
                ]
                if rewrite_target:
                    visited_rewrite_targets.add((rewrite_target, rewrite_fn or ""))
                next_target, next_fn = _next_unvisited_target(
                    out, cands, target_working_dir, visited_rewrite_targets
                )
                if next_target and (next_target != rewrite_target or next_fn != rewrite_fn):
                    console.print(
                        f"[bold cyan]→ Re-attributed failing target to {next_target}::{next_fn or '<module>'}[/bold cyan]"
                    )
                    rewrite_target = next_target
                    rewrite_fn = next_fn
                    rewrite_attempts = 0

                # Re-enter validated rewrite mode using the latest on-disk source.
                target_path = Path(target_working_dir) / rewrite_target
                rewrite_src = target_path.read_text(encoding="utf-8")
                rewrite_requested = True
                rewrite_rejection_streak = 0

                fn_src = function_source_for_prompt(
                    rewrite_src,
                    rewrite_fn or "",
                    show_existing_body=True,
                )

                prompt_text = (
                    build_function_prompt(
                        rewrite_target,
                        rewrite_fn,
                        fn_src,
                        failing_test_source(target_working_dir, out),
                        out,
                        note="The previous rewrite did not pass. Correct the current implementation; preserve its existing API and behavior.",
                        imports=module_imports(rewrite_src),
                        class_context=enclosing_class_context(rewrite_src, rewrite_fn),
                        goal=user_goal,
                        callee_context=local_callee_context(rewrite_src, rewrite_fn, target_working_dir),
                        trace=(
                            trace_failing_call(target_working_dir, rewrite_target, rewrite_fn, rewrite_src, out)
                            if _trace_prompt_enabled()
                            else ""
                        ),
                        repo_context=_build_repo_context(target_working_dir, out, target=rewrite_target),
                    )
                    if rewrite_fn
                    else build_rewrite_prompt(
                        rewrite_target,
                        rewrite_src,
                        out,
                        tests=failing_test_source(target_working_dir, out),
                        note="The previous rewrite did not pass. Correct the current implementation while preserving its API.",
                        goal=user_goal,
                    )
                )

                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Return ONLY Python code inside a single ```python block. "
                            "Do not use tools, diffs, JSON, or prose. "
                            "For a function rewrite, return only that function."
                        ),
                    },
                    {"role": "user", "content": prompt_text},
                ]

                console.print(
                    "[bold yellow]⚠ Rewrite applied, but pytest still fails. "
                    "Retrying with the latest source and validated rewrite mode.[/bold yellow]"
                )
                continue

            assistant_record: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_record["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_record)

            if msg.content:
                console.print(Panel(msg.content.strip(), title="Agent Thoughts", border_style="blue"))

            inline_calls = extract_inline_tool_calls(msg.content or "") if not msg.tool_calls else []

            if not msg.tool_calls and not inline_calls:
                no_tool_response_streak += 1
                if no_tool_response_streak >= 2:
                    console.print(
                        "[bold red]✗ Agent stopped: two consecutive replies contained no recognized tool call.[/bold red]"
                    )
                    break

                # Post-Patch Verification Guard:
                if task_type == "repair" or files_modified or requires_test_pass:
                    if not files_modified and not files_modified_set:
                        messages.append({
                            "role": "system",
                            "content": "You described a fix but did not execute it. Use write_file or patch_file.",
                        })
                        continue
                    if not (tests_verified and last_pytest_exit_code == 0):
                        console.print("[bold yellow]⚠ Post-Patch Verification Guard: running pytest before allowing completion...[/bold yellow]")
                        ok, out = run_pytest(target_working_dir)
                        last_failure = out
                        last_pytest_exit_code = 0 if ok else 1
                        last_failure_sig, same_failure_count = update_pytest_failure_state(
                            last_pytest_exit_code, out, last_failure_sig, same_failure_count
                        )
                        needs_test_verification = False
                        if ok:
                            tests_verified = True
                            last_pytest_exit_code = 0
                            console.print("[bold green]✓ Post-Patch Verification passed: pytest exited with 0![/bold green]")
                            if files_modified:
                                break
                            break
                        messages.append({
                            "role": "system",
                            "content": (
                                "You have not yet produced a verified fix. Continue using tools. Do not summarize.\n"
                                f"Latest pytest failure:\n{out}"
                            ),
                        })
                        continue
                break
            no_tool_response_streak = 0
            normalized_calls = []
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    normalized_calls.append((tc.id, tc.function.name, tc.function.arguments))
            else:
                for idx, ic in enumerate(inline_calls):
                    normalized_calls.append((f"inline_{turn}_{idx}", ic["name"], ic["arguments"]))

            sig = json.dumps([(n, a) for _, n, a in normalized_calls], sort_keys=True, default=str)
            if sig == last_sig:
                repeat_streak += 1
                # One extra identical run lets repeated-failure recovery reach its threshold.
                recovery_pending = (
                    repeat_streak == 2
                    and task_type == "repair"
                    and not rewrite_requested
                    and same_failure_count >= 2
                )
                if repeat_streak >= 2 and not recovery_pending:
                    console.print("[bold red]✗ Identical tool calls repeated 3 times; aborting.[/bold red]")
                    break
            else:
                repeat_streak = 0
            last_sig = sig

            turn_made_code_edit = False
            patch_noop_blocked = False
            for call_id, fn_name, raw_args in normalized_calls:
                if isinstance(raw_args, dict):
                    args = dict(raw_args)
                else:
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}

                if fn_name == "run_command" and "cwd" not in args:
                    args["cwd"] = target_working_dir

                if fn_name == "patch_file" and "content" in args and "target_block" not in args:
                    content = str(args["content"])
                    rel_target = str(args.get("path", ""))
                    target_fp = Path(target_working_dir) / rel_target
                    old_src = (
                        target_fp.read_text(encoding="utf-8")
                        if target_fp.is_file()
                        else ""
                    )
                    validation_error = validate_full_file_replacement(
                        old_src, content, user_goal
                    )
                    if validation_error:
                        result = {"error": validation_error}
                        edit_rejected = True
                        fn_name = "__rejected__"
                    else:
                        fn_name = "write_file"

                console.print(f"[bold cyan]Action:[/] [green]{fn_name}[/green]({json.dumps(args, indent=2)})")

                if fn_name == "__rejected__":
                    fn_name = "patch_file"
                else:
                    try:
                        blocked_edit = False
                        if not blocked_edit and fn_name in ("write_file", "patch_file"):
                            rel_target = str(args.get("path", ""))
                            if (
                                task_type == "repair"
                                and is_test_file(Path(rel_target), Path(target_working_dir))
                                and not any(w in user_goal.lower() for w in ("update test", "modify test", "add test", "fix test"))
                            ):
                                result = {"error": f"Blocked: do not modify test file '{rel_target}'. Fix the implementation file instead."}
                                blocked_edit = True
                            else:
                                target_fp = Path(target_working_dir) / rel_target
                                if fn_name == "write_file":
                                    new_src = str(args.get("content", ""))
                                    file_exists = target_fp.is_file()
                                    cur_src = (
                                        target_fp.read_text(encoding="utf-8")
                                        if file_exists
                                        else ""
                                    )

                                    if target_fp.suffix == ".py":
                                        validation_error = validate_full_file_replacement(
                                            cur_src, new_src, user_goal
                                        )
                                        if validation_error:
                                            result = {"error": validation_error}
                                            edit_rejected = True
                                            blocked_edit = True

                                    if not blocked_edit and file_exists:
                                        is_noop_edit = (
                                            same_python(cur_src, new_src)
                                            if target_fp.suffix == ".py"
                                            else canonical_source(cur_src) == canonical_source(new_src)
                                        )
                                        if is_noop_edit:
                                            diag_msg = build_noop_diagnosis(
                                                rel_target, cur_src, last_failure or init_out
                                            )
                                            result = {
                                                "error": f"No-op edit rejected: '{rel_target}' is unchanged."
                                            }
                                            messages.append({
                                                "role": "system",
                                                "content": diag_msg,
                                            })
                                            noop_rejected = True
                                            blocked_edit = True
                        if (noop_rejected or edit_rejected) and fn_name == "run_command":
                            reason = (
                                "Previous patch was rejected as a no-op."
                                if noop_rejected
                                else f"Previous {last_edit_fn or 'edit'} was rejected: {last_edit_error or 'see the tool result'}"
                            )
                            result = {
                                "error": f"{reason} Generate a valid implementation edit before rerunning pytest."
                            }
                            blocked_edit = True
                        if fn_name == "run_command" and "pytest" in str(args.get("command", "")).lower():
                            raw_cmd = str(args.get("command", "")).strip()
                            venv_py = Path(target_working_dir) / ".venv" / "bin" / "python"
                            py_exe = str(venv_py) if venv_py.exists() else "python"
                            if raw_cmd == "pytest":
                                args["command"] = f"{py_exe} -m pytest"
                            elif raw_cmd.startswith("pytest "):
                                args["command"] = raw_cmd.replace("pytest", f"{py_exe} -m pytest", 1)
                        bad_schema_key = is_regurgitated_schema(args)
                        if bad_schema_key is not None:
                            result = {
                                "error": (
                                    f"Tool schema detected in argument '{bad_schema_key}'. "
                                    "Provide concrete string values, not JSON schema definitions."
                                )
                            }
                            blocked_edit = True
                        patch_noop_this_call = False
                        if (
                            not blocked_edit
                            and fn_name == "patch_file"
                            and str(args.get("target_block", ""))
                            == str(args.get("replacement_block", ""))
                        ):
                            result = (
                                "Rejected no-op patch: target_block and replacement_block "
                                "are identical, so nothing would change. Do not repeat this "
                                "patch; formulate a materially different edit or conclude "
                                "if the intended change is already present."
                            )
                            blocked_edit = True
                            patch_noop_blocked = True
                            patch_noop_this_call = True
                            last_edit_fn = "patch_file"
                            last_edit_path = str(args.get("path", "")).strip()
                            last_edit_error = result

                        patch_attempt_sig = None
                        if not blocked_edit and fn_name == "patch_file":
                            patch_path = Path(target_working_dir) / str(args.get("path", ""))
                            try:
                                patch_source = patch_path.read_text(encoding="utf-8")
                            except (OSError, UnicodeError):
                                patch_source = "<unreadable-source>"
                            patch_attempt_sig = (
                                str(patch_path.resolve()),
                                str(args.get("target_block", "")),
                                str(args.get("replacement_block", "")),
                                hashlib.sha256(patch_source.encode("utf-8")).hexdigest(),
                            )
                            if patch_attempt_sig in rejected_patch_sigs:
                                failure_context = (last_failure or init_out or "")[-1500:]
                                result = (
                                    "Rejected repeated patch: the same patch was already rejected "
                                    "against unchanged source. Do not repeat it; formulate a "
                                    "different patch or inspect another relevant implementation path."
                                    "\n\nRecent test failure context:\n"
                                    f"{failure_context}"
                                )
                                blocked_edit = True
                                edit_rejected = True
                                last_edit_fn = "patch_file"
                                last_edit_path = str(args.get("path", "")).strip()
                                last_edit_error = edit_error_text(result)

                            patch_path_key = patch_attempt_sig[0]
                            if not blocked_edit:
                                dispatch_count = patch_dispatch_counts.get(patch_path_key, 0)
                                if dispatch_count >= max_patch_dispatches_per_path:
                                    failure_context = (last_failure or init_out or "")[-1500:]
                                    result = (
                                        f"Rejected patch: reached the limit of "
                                        f"{max_patch_dispatches_per_path} actual patch_file dispatches "
                                        f"for '{args.get('path', '')}'. Do not continue alternating "
                                        "patches in this file. Reassess the failure and inspect "
                                        "relevant unedited collaborator modules before proposing "
                                        "a materially different repair.\n\nRecent test failure context:\n"
                                        f"{failure_context}"
                                    )
                                    blocked_edit = True
                                    edit_rejected = True
                                    last_edit_fn = "patch_file"
                                    last_edit_path = str(args.get("path", "")).strip()
                                    last_edit_error = edit_error_text(result)

                        if not blocked_edit:
                            if fn_name == "patch_file" and patch_attempt_sig is not None:
                                patch_dispatch_counts[patch_attempt_sig[0]] = (
                                    patch_dispatch_counts.get(patch_attempt_sig[0], 0) + 1
                                )
                            result = dispatch_tool(fn_name, args)
                            if (
                                fn_name == "patch_file"
                                and patch_attempt_sig is not None
                                and not (
                                    isinstance(result, str)
                                    and result.startswith("Successfully patched")
                                )
                            ):
                                rejected_patch_sigs.add(patch_attempt_sig)
                        edit_succeeded = (
                            fn_name in ("write_file", "patch_file")
                            and isinstance(result, str)
                            and result.startswith(("Successfully wrote", "Successfully patched"))
                        )
                        if fn_name in ("write_file", "patch_file"):
                            if edit_succeeded:
                                requires_test_pass = True
                                tests_verified = False
                                needs_test_verification = True
                            elif not patch_noop_this_call:
                                edit_rejected = True
                                last_edit_fn = fn_name
                                last_edit_path = str(args.get("path", "")).strip()
                                last_edit_error = edit_error_text(result)
                    except Exception as e:
                        result = {"error": f"Dispatcher exception on {fn_name}: {e}"}

                valid_tools = sorted(t["function"]["name"] for t in TOOL_DEFINITIONS)
                if isinstance(result, dict) and str(result.get("error", "")).startswith("Unknown tool"):
                    result["error"] += f". Valid tools: {valid_tools}"

                if fn_name in ("patch_file", "write_file") and isinstance(result, str) and result.startswith("Successfully"):
                    noop_rejected = False
                    edit_rejected = False
                    last_edit_error = ""
                    last_edit_fn = ""
                    files_modified = True
                    turn_made_code_edit = True
                    mod_rel = str(args.get("path", "")).lstrip("./")
                    if mod_rel:
                        files_modified_set.add(mod_rel)

                if (
                    fn_name == "read_file"
                    and isinstance(result, str)
                    and not result.startswith("Error:")
                ):
                    read_target = str(args.get("path", "")).lstrip("./")
                    if read_target:
                        files_read.add(read_target)
                        files_read.add(Path(read_target).name)

                if (
                    fn_name == "run_command"
                    and "pytest" in str(args.get("command", "")).lower()
                    and isinstance(result, dict)
                ):
                    needs_test_verification = False
                    exit_code = int(result.get("exit_code", 1))
                    last_pytest_exit_code = exit_code

                    if is_valid_pytest_pass(result):
                        tests_verified = True
                        last_failure_sig, same_failure_count = update_pytest_failure_state(
                            0, "", last_failure_sig, same_failure_count
                        )
                        console.print(
                            "[bold green]✓ Verification passed: pytest exited with 0![/bold green]"
                        )
                    else:
                        tests_verified = False

                        combined_out = (
                            f"{result.get('stdout', '')}\n"
                            f"{result.get('stderr', '')}"
                        ).strip()
                        last_failure = combined_out
                        last_failure_sig, same_failure_count = update_pytest_failure_state(
                            exit_code, combined_out, last_failure_sig, same_failure_count
                        )

                        if (
                            files_modified
                            and not deterministic_tried
                            and os.getenv("ENABLE_STATEFUL_AUTOFIX", "0") == "1"
                        ):
                            cands = [
                                p for p in tb_paths
                                if not is_test_file(Path(p)) and (Path(target_working_dir) / p).exists()
                            ]
                            if cands:
                                target, fn = pick_target(combined_out or init_out, cands, target_working_dir)
                                if not target:
                                    target, fn = cands[0], ""
                                if fn:
                                    deterministic_tried = True
                                    target_fp = Path(target_working_dir) / target
                                    cur_edited_src = target_fp.read_text(encoding="utf-8")
                                    base_src = baseline_sources.get(target, cur_edited_src)
                                    res = try_deterministic_stale_cursor(
                                        target_working_dir, target, fn, base_src
                                    )
                                    det_ok, last_failure, last_failure_sig, same_failure_count = (
                                        apply_deterministic_retry_result(
                                            res,
                                            last_failure,
                                            last_failure_sig,
                                            same_failure_count,
                                            target_fp=target_fp,
                                            restore_src=cur_edited_src,
                                        )
                                    )
                                    if det_ok:
                                        deterministic_fix = True
                                        deterministic_fix_succeeded = True
                                        files_modified = True
                                        files_modified_set.add(target)
                                        tests_verified = True
                                        last_pytest_exit_code = 0
                                        needs_test_verification = False
                                        console.print(
                                            "[bold green]✓ Deterministic stale-cursor fix applied; pytest passed.[/bold green]"
                                        )
                                        break

                        stderr_head = "\n".join(
                            str(result.get("stderr", "") or "").splitlines()[:5]
                        )

                        cmd_key = (
                            str(args.get("command", "")),
                            exit_code,
                            stderr_head,
                        )

                        cmd_failure_counts[cmd_key] = (
                            cmd_failure_counts.get(cmd_key, 0) + 1
                        )

                        if exit_code in (3, 4):
                            result["command_error"] = (
                                f"Pytest reported an internal or usage error "
                                f"(exit_code={exit_code}). Inspect the test output."
                            )

                        if cmd_failure_counts[cmd_key] >= 2:
                            result["loop_detected"] = (
                                "Identical test command and failure repeated. "
                                "Do not rerun it unchanged."
                            )
                            messages.append({
                                "role": "system",
                                "content": (
                                    "The same test command and failure repeated. "
                                    "Do not rerun it unchanged."
                                ),
                            })

                    last_failure = (
                        result.get("stdout", "") or result.get("stderr", "")
                    )

                # Return every executed tool result to the model.
                tool_result_content = (
                    result
                    if isinstance(result, str)
                    else json.dumps(result, ensure_ascii=False, default=str)
                )
                if msg.tool_calls:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": tool_result_content,
                    })
                else:
                    # Inline tool calls have no OpenAI tool_call_id.
                    messages.append({
                        "role": "system",
                        "content": f"Tool result for {fn_name}: {tool_result_content}",
                    })

            if deterministic_fix_succeeded:
                break

            if turn_made_code_edit or not patch_noop_blocked:
                patch_noop_streak = 0
            else:
                patch_noop_streak += 1

            if (
                patch_noop_blocked
                and patch_noop_streak <= 1
                and not edit_rejected
                and not turn_made_code_edit
                and task_type == "repair"
                and not rewrite_requested
            ):
                messages.append({
                    "role": "system",
                    "content": (
                        "Your patch was rejected before dispatch because its target and "
                        "replacement blocks were identical. Do not repeat it. Either "
                        "propose a materially different implementation patch, inspect "
                        "another relevant implementation path, or conclude if no change "
                        "is needed."
                    ),
                })
                continue

            if task_type == "repair" and not rewrite_requested:
                non_mutating_streak = update_non_mutating_streak(
                    non_mutating_streak, turn_made_code_edit
                )
                if non_mutating_streak >= 5:
                    console.print(
                        "[bold red]✗ Stagnation Guard: 5 consecutive turns without code changes; aborting.[/bold red]"
                    )
                    break
                if non_mutating_streak == 3:
                    console.print(
                        "[bold yellow]⚠ Stagnation Guard: 3 consecutive non-mutating turns; forcing code edit or exit.[/bold yellow]"
                    )
                    messages.append({
                        "role": "system",
                        "content": (
                            "Stagnation Guard: 3 consecutive turns have run without modifying any source file. "
                            "Do NOT run more diagnostic probes or re-read files—either apply ONE concrete `patch_file` "
                            "edit testing your hypothesis now or conclude without tool calls."
                        ),
                    })

            if (
                (noop_rejected or edit_rejected)
                and task_type == "repair"
                and not rewrite_requested
                and files_modified
            ):
                unedited = [
                    str(p.relative_to(Path(target_working_dir)))
                    for p in project_python_files(target_working_dir)
                    if not is_test_file(p)
                    and p.name != "__init__.py"
                    and str(p.relative_to(Path(target_working_dir))) not in files_modified_set
                ]
                noop_rejected = False
                edit_rejected = False
                hint = (
                    f" Inspect unedited collaborator module(s) {unedited} with read_file if the remaining failure is in shared storage/state."
                    if unedited
                    else ""
                )
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            f"Previous edit was rejected ({last_edit_error or 'no-op edit'}). "
                            "Call read_file on the target file to inspect current lines before calling patch_file."
                            f"{hint}"
                        ),
                    }
                )
                continue

            _fn_ctx_key = (last_edit_path, last_edit_fn or "")
            if (
                edit_rejected
                and not noop_rejected
                and task_type == "repair"
                and not rewrite_requested
                and "Current `" in (last_edit_error or "")
                and _fn_ctx_key not in fn_context_retried
            ):
                fn_context_retried.add(_fn_ctx_key)
                edit_rejected = False
                continue

            if (
                (noop_rejected or edit_rejected)
                and task_type == "repair"
                and not rewrite_requested
            ):
                cands = [
                    p for p in tb_paths
                    if not is_test_file(Path(p)) and (Path(target_working_dir) / p).exists()
                ]
                if (
                    last_edit_path
                    and not is_test_file(Path(last_edit_path))
                    and (Path(target_working_dir) / last_edit_path).exists()
                    and last_edit_path not in cands
                ):
                    cands = [last_edit_path] + cands
                if cands:
                    target, fn = pick_target(last_failure or init_out, cands, target_working_dir)
                    if not target:
                        target, fn = cands[0], ""
                    src = (Path(target_working_dir) / target).read_text(encoding="utf-8")
                    if fn and not deterministic_tried and os.getenv("ENABLE_STATEFUL_AUTOFIX", "0") == "1":
                        deterministic_tried = True
                        res = try_deterministic_stale_cursor(target_working_dir, target, fn, src)
                        det_ok, last_failure, last_failure_sig, same_failure_count = (
                            apply_deterministic_retry_result(
                                res,
                                last_failure,
                                last_failure_sig,
                                same_failure_count,
                            )
                        )
                        if det_ok:
                            deterministic_fix = True
                            files_modified = True
                            files_modified_set.add(target)
                            tests_verified = True
                            last_pytest_exit_code = 0
                            needs_test_verification = False
                            console.print("[bold green]✓ Deterministic stale-cursor fix applied; pytest passed.[/bold green]")
                            break
                    fnode = find_func(src, fn) if fn else None
                    fn_src = (_extract_func_source(src, fn) if local_callee_context(src, fn, target_working_dir) else stub_function(src, fn)) if fnode else src
                    diag_msg = (
                        build_noop_diagnosis(target, src, last_failure or init_out)
                        if noop_rejected
                        else describe_edit_rejection(last_edit_fn, last_edit_error)
                    )
                    rewrite_target = target
                    rewrite_fn = fn
                    rewrite_src = src
                    rewrite_requested = True
                    visited_rewrite_targets.add((target, fn or ""))
                    noop_rejected = False
                    edit_rejected = False
                    console.print(
                        f"[bold yellow]⚠ Rejected edit: forcing AST rewrite of {fn or target}...[/bold yellow]"
                    )
                    base_prompt = (
                        build_function_prompt(
                            target,
                            fn,
                            fn_src,
                            failing_test_source(target_working_dir, last_failure or init_out),
                            last_failure or init_out,
                            imports=module_imports(src),
                            class_context=enclosing_class_context(src, fn),
                            goal=user_goal,
                            callee_context=local_callee_context(src, fn, target_working_dir),
                            trace=(
                                trace_failing_call(target_working_dir, target, fn, src, last_failure or init_out)
                                if _trace_prompt_enabled()
                                else ""
                            ),
                            repo_context=_build_repo_context(target_working_dir, last_failure or init_out, target=target),
                            diagnostic_fn_src=(_extract_func_source(src, fn) if fnode else ""),
                            cwd=target_working_dir,
                        )
                        if fn
                        else build_rewrite_prompt(target, src, last_failure or init_out, goal=user_goal)
                    )
                    messages = [
                        {
                            "role": "system",
                            "content": "Return ONLY Python code inside a single ```python block. Never output diff format, unified diff syntax, JSON, prose, or tool calls. The first characters of your response MUST be ```python",
                        },
                        {
                            "role": "user",
                            "content": f"{base_prompt}\n\n{diag_msg}",
                        },
                    ]
                    continue

            if files_modified and tests_verified:
                break

            if repeated_failure_rewrite_due(
                same_failure_count, task_type, rewrite_requested
            ):
                cands = [
                    cand for cand in tb_paths
                    if not is_test_file(Path(cand)) and (Path(target_working_dir) / cand).exists()
                ]
                target, fn = pick_target(last_failure or init_out, cands, target_working_dir)
                if target:
                    src = (Path(target_working_dir) / target).read_text(encoding="utf-8")
                    fnode = find_func(src, fn) if fn else None
                    fn_src = (_extract_func_source(src, fn) if local_callee_context(src, fn, target_working_dir) else stub_function(src, fn)) if fnode else src
                    rewrite_target = target
                    rewrite_fn = fn
                    rewrite_src = src
                    rewrite_requested = True
                    console.print(
                        f"[bold yellow]⚠ Repeated pytest failure (3x): forcing AST rewrite of {fn or target}...[/bold yellow]"
                    )
                    base_prompt = (
                        build_function_prompt(
                            target,
                            fn,
                            fn_src,
                            failing_test_source(target_working_dir, last_failure or init_out),
                            last_failure or init_out,
                            imports=module_imports(src),
                            class_context=enclosing_class_context(src, fn),
                            goal=user_goal,
                            callee_context=local_callee_context(src, fn, target_working_dir),
                            trace=(
                                trace_failing_call(target_working_dir, target, fn, src, last_failure or init_out)
                                if _trace_prompt_enabled()
                                else ""
                            ),
                            repo_context=_build_repo_context(target_working_dir, last_failure or init_out, target=target),
                            diagnostic_fn_src=(_extract_func_source(src, fn) if fnode else ""),
                            cwd=target_working_dir,
                        )
                        if fn
                        else build_rewrite_prompt(target, src, last_failure or init_out, goal=user_goal)
                    )
                    messages = [
                        {
                            "role": "system",
                            "content": "Return ONLY Python code inside a single ```python block. Never output diff format, unified diff syntax, JSON, prose, or tool calls. The first characters of your response MUST be ```python",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"{base_prompt}\n\n"
                                "Compare the actual vs expected values in the AssertionError carefully. "
                                "Infer units and conventions (for example percent versus fraction) from the "
                                "test's inputs and expected values, not from assumptions."
                            ),
                        },
                    ]
                    continue

            if same_failure_count >= 5:
                console.print("[bold red]✗ Identical pytest failure repeated 5 times; aborting loop.[/bold red]")
                break

        save_memory(
            f"Completed coding task: {user_goal}",
            metadata={"working_dir": target_working_dir, "tests_verified": tests_verified},
        )

        if tests_verified:
            changed = show_git_diff_and_checkpoint(target_working_dir)
            status_res = dispatch_tool("git_status", {"cwd": target_working_dir, "short": True})
            changed_entries = status_res.get("changed_files", []) if status_res.get("ok") else []
            try:
                want_pr = (
                    bool(changed_entries)
                    and sys.stdin.isatty()
                    and Confirm.ask(
                        "[bold yellow]Do you want to create a branch, commit, and open a GitHub PR?[/bold yellow]",
                        default=False,
                    )
                )
            except EOFError:
                want_pr = False

            if want_pr:
                diff_res = dispatch_tool("git_diff", {"cwd": target_working_dir})
                diff_preview = (diff_res.get("diff") or "")[:4000]
                if diff_preview:
                    console.print(Panel(diff_preview, title="Repair Diff Preview (tracked files only)", border_style="cyan"))

                default_branch = f"fix/autonomous-repair-{int(time.time())}"
                branch_name = Prompt.ask(
                    "[bold green]Branch name[/bold green]",
                    default=default_branch,
                ).strip() or default_branch
                branch_res = dispatch_tool(
                    "git_branch",
                    {"cwd": target_working_dir, "name": branch_name, "checkout": True},
                )
                if not branch_res.get("ok"):
                    console.print(f"[bold red]✗ Failed to create/checkout branch: {branch_res.get('error')}[/bold red]")
                else:
                    default_msg = f"fix: {user_goal[:60].strip()}"
                    commit_msg = Prompt.ask(
                        "[bold green]Commit message[/bold green]",
                        default=default_msg,
                    ).strip() or default_msg
                    commit_res = dispatch_tool(
                        "git_commit",
                        {"cwd": target_working_dir, "message": commit_msg, "stage_all": True},
                    )
                    if commit_res.get("ok"):
                        console.print(
                            f"[bold green]✓ Committed {commit_res.get('commit')} on branch {branch_name}[/bold green]"
                        )
                        if shutil.which("gh"):
                            run_command(f"git push -u origin {shlex.quote(branch_name)}", target_working_dir)
                            run_command(
                                f"gh pr create --title {shlex.quote(commit_msg)} --body {shlex.quote('Automated test-verified repair.')}",
                                target_working_dir,
                            )
                    else:
                        console.print(f"[bold red]✗ Commit failed: {commit_res.get('error')}[/bold red]")
        else:
            console.print("[bold yellow]Task loop completed without explicit passing test confirmation. PR prompt bypassed.[/bold yellow]")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    run_coding_agent()
