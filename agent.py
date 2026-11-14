import ast
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from config import CODER_MODEL, ENABLE_DEEP_REVIEW, FAST_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, REVIEW_MODEL
from llm import coder_llm, planner_llm, review_llm
from planner import plan_tasks
from memory.memory import load_recent_memories, save_memory
from tools.registry import TOOL_DEFINITIONS, dispatch_tool

console = Console()

SYSTEM_PROMPT = """You are an Autonomous GitHub Coding Agent. You execute changes directly via tool calls—NEVER output instructions or claim a file is fixed without calling a tool.

Execution Rules:
1. Read requested or failing files first using `read_file`.
2. Fix bugs by calling `patch_file` or `write_file`. If asked for a ```python code block, reply with ONLY the complete corrected code inside a single ```python block.
3. After modifying code, call `run_command` with {"command": "pytest"} to verify all tests pass (exit_code 0).
Unit Handling Rules:
- Percentage-style variables (e.g., discount_pct=10.0, discount_pct=15.0): 10.0 means 10%. Convert using x / 100 (10.0 -> 0.10, 15.0 -> 0.15).
- Fraction-style variables (e.g., tax_rate=0.05, tax_rate=0.07): already represent a decimal fraction (5%, 7%). Do NOT divide by 100 (0.05 -> 0.05, 0.07 -> 0.07).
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


def validate_rewrite(old: str, new: str) -> Optional[str]:
    try:
        new_names = top_level_names(new)
    except SyntaxError as e:
        return f"Your code has a syntax error: {e}"
    try:
        old_names = top_level_names(old)
    except SyntaxError:
        old_names = new_names
    if new.strip() == old.strip():
        return "Your output is identical to the current file. Change the buggy line."
    added = sorted(s.split(":", 1)[1] for s in (new_names - old_names))
    if added:
        return f"Do not add or redefine {added}. Only change the existing function bodies."
    removed = sorted(s.split(":", 1)[1] for s in (old_names - new_names))
    if removed:
        return f"You removed {removed}. Keep every existing function and import."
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


def revert_file(cwd: str, rel: str) -> None:
    subprocess.run(["git", "checkout", "--", rel], cwd=cwd, capture_output=True)


def run_pytest(cwd: str) -> Tuple[bool, str]:
    r = dispatch_tool("run_command", {"command": "pytest -x --tb=short", "cwd": cwd})
    ok = isinstance(r, dict) and r.get("exit_code") == 0
    out = r.get("stdout", "") if isinstance(r, dict) else str(r)
    return ok, out[-1500:]


def pick_target(failure: str, candidates: List[str], cwd: str) -> Tuple[str, str]:
    """(file, function) for the first function called on the failing assert or where line."""
    asserts = "\n".join(l for l in failure.splitlines() if l.lstrip().startswith(">"))
    skip = {"assert", "round", "len", "int", "float", "str", "sum", "abs"}
    names = [n for n in re.findall(r"(\w+)\(", asserts) if n not in skip]
    names += [n for n in re.findall(r"=\s*(\w+)\(", failure) if n not in skip]
    for name in names:
        for c in candidates:
            if re.search(rf"^def {name}\(", Path(cwd, c).read_text(encoding="utf-8"), re.M):
                return c, name
    return candidates[0], ""


def first_function(src: str) -> str:
    try:
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef):
                return n.name
    except SyntaxError:
        pass
    return ""


def find_func(src: str, name: str) -> Optional[ast.FunctionDef]:
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    return None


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


def failing_test_source(cwd: str, failure: str) -> str:
    m = re.search(r"_{3,} (test_\w+) _{3,}", failure)
    if not m:
        return ""
    for p in Path(cwd).glob("test_*.py"):
        src = p.read_text(encoding="utf-8")
        node = find_func(src, m.group(1))
        if node:
            return "\n".join(src.splitlines()[node.lineno - 1 : node.end_lineno])
    return ""


def apply_function_rewrite(src: str, fn: str, code: str) -> Tuple[Optional[str], Optional[str]]:
    """Splice a rewritten function into src. Returns (new_src, error)."""
    try:
        new_tree = ast.parse(code)
    except SyntaxError as e:
        return None, f"Syntax error: {e}"
    funcs = [n for n in new_tree.body if isinstance(n, ast.FunctionDef)]
    new_fn = next((f for f in funcs if f.name == fn), None)
    if not new_fn:
        return None, f"Your reply must define `{fn}`."
    old_fn = find_func(src, fn)
    if not old_fn:
        return None, f"Function `{fn}` not found in target module."
    if ast.dump(old_fn.args) != ast.dump(new_fn.args):
        return None, f"Keep the exact signature of `{fn}`."
    new_lines = code.splitlines()[new_fn.lineno - 1 : new_fn.end_lineno]
    lines = src.splitlines()
    out = "\n".join(lines[: old_fn.lineno - 1] + new_lines + lines[old_fn.end_lineno :]) + "\n"
    if out.strip() == src.strip() or ast.dump(ast.parse(out)) == ast.dump(ast.parse(src)):
        return None, "Your function logic is unchanged. Change the return expression."
    try:
        ast.parse(out)
    except SyntaxError as e:
        return None, f"Result does not parse: {e}"
    return out, None


def module_imports(src: str) -> str:
    return "\n".join(
        l for l in src.splitlines()
        if l.startswith(("import ", "from "))
    )


def build_function_prompt(target: str, fn: str, fn_src: str, test_src: str, failure: str, note: str = "", imports: str = "") -> str:
    msg = f"{note}\n\n" if note else ""
    if test_src:
        msg += f"Failing test (do not change):\n```python\n{test_src}\n```\n\n"
    msg += f"Pytest says:\n{failure[-600:]}\n\n"
    if imports:
        msg += f"Available imports in {target}:\n```python\n{imports}\n```\n\n"
    msg += f"Current `{fn}` in {target} (body removed, it was wrong):\n```python\n{fn_src}\n```\n\n"
    m = re.search(r">\s+assert (.+)", failure)
    if m:
        msg += f"The test asserts: {m.group(1)}. "
    msg += (
        f"Write the complete `{fn}` with a correct body so the test passes. Keep the same name and signature. "
        f"Reply with just that one function in a ```python block. No imports, no tests, no explanation."
    )
    return msg


def build_rewrite_prompt(target: str, src: str, failure: str = "", tests: str = "", note: str = "") -> str:
    msg = f"{note}\n\n" if note else ""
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
    """Extracts tool calls from fn_name({...}), <tool_call> JSON, or bare JSON objects."""
    if not content:
        return []
    calls: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    allowed_tools = {"read_file", "patch_file", "write_file", "run_command", "list_dir", "tree_view", "search_text", "detect_test_command", "repository_summary"}

    for m in re.finditer(r"\b(" + "|".join(allowed_tools) + r")\s*\(\s*\{", content):
        fn_name = m.group(1)
        brace_start = content.find("{", m.start())
        try:
            args_obj, _ = decoder.raw_decode(content, brace_start)
            if isinstance(args_obj, dict):
                calls.append({"name": fn_name, "arguments": args_obj})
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
            if isinstance(obj, dict) and "name" in obj and ("arguments" in obj or "parameters" in obj):
                a = obj.get("arguments", obj.get("parameters"))
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except json.JSONDecodeError:
                        a = {}
                calls.append({"name": obj["name"], "arguments": a if isinstance(a, dict) else {}})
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
    target_working_dir = Prompt.ask("[bold green]Enter working directory for this task[/bold green]", default=".").strip() or "."

    orig_cwd = os.getcwd()
    if Path(target_working_dir).is_dir():
        os.chdir(target_working_dir)
        console.print(f"[dim]Switched active workspace to: {Path.cwd()}[/dim]")

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=float(os.getenv("LLM_TIMEOUT", "180.0")), max_retries=1)

    recent_memories = load_recent_memories(limit=5)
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
    last_failure_sig: Optional[Tuple[int, str]] = None
    same_failure_count = 0
    required_files = extract_mentioned_files(user_goal)
    tests_verified = False
    rewrite_requested = False
    last_failure = ""
    empty_streak = 0
    rejection_streak = 0
    last_sig = None
    repeat_streak = 0
    read_only_task = any(k in user_goal.lower() for k in ("search_text", "detect_test_command", "repository_summary", "find all", "search ", "locate ", "explain", "summarize", "do not modify", "report failures only"))
    requires_test_pass = (not read_only_task) and ((not any(user_goal.lower().strip().startswith(p) for p in ("find ", "search ", "locate ", "where ", "list ", "explain ", "summarize "))) and (any(k in user_goal.lower() for k in ("fix", "patch", "pytest", "test", "bug"))))
    max_turns = 30

    try:
        for turn in range(1, max_turns + 1):
            console.print(f"\n[bold magenta]── Turn {turn}/{max_turns} Reasoning & Planning... ──[/bold magenta]")

            try:
                req_kwargs: Dict[str, Any] = {
                    "model": LLM_MODEL,
                    "messages": messages,
                    "temperature": 0.35 if rejection_streak > 0 else 0.15,
                    "max_tokens": 256 if rewrite_requested else 512,
                    "frequency_penalty": 0.2,
                }
                if not rewrite_requested:
                    req_kwargs["tools"] = TOOL_DEFINITIONS
                    req_kwargs["tool_choice"] = "auto"
                response = client.chat.completions.create(**req_kwargs)
            except (APITimeoutError, APIConnectionError, APIError) as exc:
                empty_streak += 1
                console.print(f"[bold yellow]⚠ Ollama runner error ({empty_streak}/3): {exc}[/bold yellow]")
                if empty_streak >= 3:
                    console.print("[bold red]✗ Ollama failed 3 consecutive times; aborting.[/bold red]")
                    break
                if not rewrite_requested and requires_test_pass and not files_modified:
                    cands = sorted(p.name for p in Path(target_working_dir).glob("*.py") if not p.name.startswith("test_"))
                    if cands:
                        if not last_failure:
                            _, last_failure = run_pytest(target_working_dir)
                        target, fn = pick_target(last_failure, cands, target_working_dir)
                        src = str(dispatch_tool("read_file", {"path": str(Path(target_working_dir) / target)}))
                        rewrite_requested = True
                        fnode = find_func(src, fn) if fn else None
                        fn_src = stub_function(src, fn) if fnode else src
                        console.print(f"[bold yellow]⚠ Edit Guard Fallback: requesting rewrite of {fn or target}...[/bold yellow]")
                        prompt_text = (
                            build_function_prompt(target, fn, fn_src, failing_test_source(target_working_dir, last_failure), last_failure, imports=module_imports(src))
                            if fn
                            else build_rewrite_prompt(target, src, last_failure)
                        )
                        messages = [
                            {"role": "system", "content": "Output ONLY valid Python source inside a single ```python block. No prose, no tool calls."},
                            {"role": "user", "content": prompt_text},
                        ]
                continue

            msg = response.choices[0].message

            if not (msg.content or "").strip() and not msg.tool_calls:
                empty_streak += 1
                console.print(f"[bold yellow]⚠ Empty model reply ({empty_streak}/3)[/bold yellow]")
                if empty_streak >= 3:
                    console.print("[bold red]✗ Model returned 3 empty replies; aborting.[/bold red]")
                    break
                if rewrite_requested:
                    continue
            else:
                empty_streak = 0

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
                missing_files = required_files - files_read
                if missing_files and turn < max_turns - 1:
                    console.print(f"[bold yellow]⚠ Read Guard Triggered: Auto-loading {sorted(missing_files)} into context...[/bold yellow]")
                    loaded_snippets = []
                    for mf in sorted(missing_files):
                        res = dispatch_tool("read_file", {"path": mf})
                        if isinstance(res, str) and not res.startswith("Error:"):
                            files_read.add(mf)
                            files_read.add(Path(mf).name)
                            loaded_snippets.append(f"=== {mf} ===\n{res}")
                    if loaded_snippets and not requires_test_pass:
                        messages.append({
                            "role": "user",
                            "content": (
                                "Here are the file contents you must inspect:\n\n"
                                + "\n\n".join(loaded_snippets)
                                + "\n\nNow apply the fix by emitting a `patch_file` or `write_file` tool call."
                            ),
                        })
                        continue
                    elif not loaded_snippets:
                        messages.append({
                            "role": "user",
                            "content": f"STOP: Call `read_file` on {sorted(missing_files)} before answering or editing.",
                        })
                        continue

                if requires_test_pass and not tests_verified and turn < max_turns - 1:
                    cands = sorted(p.name for p in Path(target_working_dir).glob("*.py") if not p.name.startswith("test_"))
                    if not cands:
                        console.print("[bold red]✗ No target Python file found.[/bold red]")
                        break
                    if not last_failure:
                        _, last_failure = run_pytest(target_working_dir)

                    target, fn = pick_target(last_failure, cands, target_working_dir)
                    path = str(Path(target_working_dir) / target)
                    src = str(dispatch_tool("read_file", {"path": path}))
                    fn = fn or first_function(src)
                    code = extract_code_block(msg.content or "") if rewrite_requested else None
                    note = ""

                    if code:
                        if fn:
                            new_src, err = apply_function_rewrite(src, fn, code)
                        else:
                            err = validate_rewrite(src, code)
                            new_src = code if not err else None
                        if not err and new_src:
                            err = validate_new_imports(src, new_src, target_working_dir)

                        if err or not new_src:
                            rejection_streak += 1
                            console.print(f"[bold yellow]⚠ Rejected rewrite of {fn or target} ({rejection_streak}/3): {err}[/bold yellow]")
                            if rejection_streak >= 3:
                                console.print("[bold red]✗ 3 rejected rewrites; aborting.[/bold red]")
                                break
                            note = (err or "Rewrite rejected.") + f"\nThis attempt is WRONG, do not repeat it:\n```python\n{code}\n```"
                        else:
                            res = dispatch_tool("write_file", {"path": path, "content": new_src})
                            if str(res).startswith("Successfully"):
                                rejection_streak = 0
                                files_modified = True
                                console.print(f"[bold green]✓ Applied rewrite of {fn or target} in {target}[/bold green]")
                                ok, last_failure = run_pytest(target_working_dir)
                                if ok:
                                    tests_verified = True
                                    console.print("[bold green]✓ Verification passed: pytest exited with 0![/bold green]")
                                    break
                                target, fn = pick_target(last_failure, cands, target_working_dir)
                                path = str(Path(target_working_dir) / target)
                                src = str(dispatch_tool("read_file", {"path": path}))
                                fn = fn or first_function(src)
                                note = "Previous fix applied; tests still fail."
                            else:
                                note = f"Write failed: {res}"

                    rewrite_requested = True
                    fnode = find_func(src, fn) if fn else None
                    fn_src = stub_function(src, fn) if fnode else src
                    console.print(f"[bold yellow]⚠ Edit Guard: requesting rewrite of {fn or target}...[/bold yellow]")
                    prompt_text = (
                        build_function_prompt(
                            target,
                            fn,
                            fn_src,
                            failing_test_source(target_working_dir, last_failure),
                            last_failure,
                            note,
                            imports=module_imports(src),
                        )
                        if fn
                        else build_rewrite_prompt(target, src, last_failure, "", note)
                    )
                    messages = [
                        {"role": "system", "content": "Output ONLY valid Python source inside a single ```python block. No prose, no tool calls."},
                        {"role": "user", "content": prompt_text},
                    ]
                    console.print(Panel(messages[-1]["content"], title=f"Edit Guard Prompt ({target}::{fn or 'module'})", border_style="yellow"))
                    continue

                console.print("[bold green]Agent completed execution pipeline.[/bold green]")
                break

            normalized_calls: List[Tuple[str, str, Any]] = []
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    normalized_calls.append((tc.id, tc.function.name, tc.function.arguments))
            else:
                for idx, ic in enumerate(inline_calls):
                    normalized_calls.append((f"inline_{turn}_{idx}", ic["name"], ic["arguments"]))

            sig = json.dumps([(n, a) for _, n, a in normalized_calls], sort_keys=True, default=str)
            if sig == last_sig:
                repeat_streak += 1
                if repeat_streak >= 2:
                    console.print("[bold red]✗ Identical tool calls repeated 3 times; aborting.[/bold red]")
                    break
            else:
                repeat_streak = 0
            last_sig = sig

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
                    placeholder = re.search(r"^\s*\.\.\.\s*$", content, re.M)
                    try:
                        ast.parse(content)
                        parses = True
                    except SyntaxError:
                        parses = False
                    if placeholder or not parses:
                        result = {"error": "patch_file content must be the complete, valid file with no '...' placeholders."}
                        fn_name = "__rejected__"
                    else:
                        fn_name = "write_file"

                console.print(f"[bold cyan]Action:[/] [green]{fn_name}[/green]({json.dumps(args, indent=2)})")

                if fn_name == "__rejected__":
                    fn_name = "patch_file"
                else:
                    try:
                        result = dispatch_tool(fn_name, args)
                    except Exception as e:
                        result = {"error": f"Dispatcher exception on {fn_name}: {e}"}

                valid_tools = sorted(t["function"]["name"] for t in TOOL_DEFINITIONS)
                if isinstance(result, dict) and str(result.get("error", "")).startswith("Unknown tool"):
                    result["error"] += f". Valid tools: {valid_tools}"

                if fn_name in ("patch_file", "write_file") and isinstance(result, str) and result.startswith("Successfully"):
                    files_modified = True
                    mod_rel = str(args.get("path", "")).lstrip("./")
                    if mod_rel:
                        files_modified_set.add(mod_rel)

                if fn_name == "read_file" and isinstance(result, str) and not result.startswith("Error:"):
                    read_target = str(args.get("path", "")).lstrip("./")
                    if read_target:
                        files_read.add(read_target)
                        files_read.add(Path(read_target).name)

                if fn_name == "run_command" and "pytest" in str(args.get("command", "")):
                    needs_test_verification = False
                    if isinstance(result, dict) and result.get("exit_code") == 0:
                        tests_verified = True
                        console.print("[bold green]✓ Verification passed: pytest exited with 0![/bold green]")
                    elif isinstance(result, dict):
                        if result.get("exit_code") == 2 and files_modified_set:
                            for f in sorted(files_modified_set):
                                revert_file(target_working_dir, f)
                            files_modified_set.clear()
                            result["note"] = "Collection error: your edits were reverted. Make smaller changes."
                            console.print("[bold yellow]⚠ Collection error (exit_code=2): reverted modified files via git checkout.[/bold yellow]")
                        last_failure = (result.get("stdout", "") or result.get("stderr", ""))[-1500:]

                result_str = json.dumps(result) if not isinstance(result, str) else result
                preview = result_str if len(result_str) < 600 else result_str[:600] + "\n... [truncated]"
                console.print(f"[dim]Result:[/dim] {preview}")

                if msg.tool_calls:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fn_name,
                        "content": result_str,
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"Tool `{fn_name}` output:\n{result_str}",
                    })

            if tests_verified:
                break
            if same_failure_count >= 5:
                console.print("[bold red]✗ Identical pytest failure repeated 5 times; aborting loop.[/bold red]")
                break

        save_memory(
            f"Completed coding task: {user_goal}",
            metadata={"working_dir": str(Path.cwd()), "tests_verified": tests_verified},
        )

        if tests_verified:
            changed = show_git_diff_and_checkpoint(str(Path.cwd()))
            if changed and Confirm.ask("[bold yellow]Do you want to create a branch, commit, and open a GitHub PR?[/bold yellow]", default=False):
                branch_name = Prompt.ask("Enter branch name", default="fix/autonomous-patch")
                pr_title = Prompt.ask("Enter PR title", default=f"Fix: {user_goal[:60]}")
                dispatch_tool("git_create_branch", {"branch_name": branch_name, "cwd": str(Path.cwd())})
                dispatch_tool("git_commit_and_push", {"message": pr_title, "branch_name": branch_name, "cwd": str(Path.cwd())})
                pr_res = dispatch_tool("github_create_pr", {"title": pr_title, "body": f"Automated fix for: {user_goal}", "head": branch_name})
                console.print(f"[bold green]PR Result:[/bold green] {pr_res}")
        else:
            console.print("[bold yellow]Task loop completed without explicit passing test confirmation. PR prompt bypassed.[/bold yellow]")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    run_coding_agent()
