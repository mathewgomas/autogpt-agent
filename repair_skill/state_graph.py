"""V4.12 3-Stage Repair State Graph: Fault Localizer -> Patch Generator -> Deterministic Verifier."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from repair_skill.contracts import FailureReport
from repair_skill.verify_patch import get_workspace_diff, verify_workspace_patch


@dataclass(frozen=True)
class LocalizedTarget:
    file_path: str
    symbol_name: str
    start_line: int
    end_line: int
    source_code: str
    test_excerpt: str = ""


@dataclass(frozen=True)
class CandidatePatch:
    target_file: str
    symbol_name: str
    replacement_code: str
    raw_response: str = ""


@dataclass(frozen=True)
class RejectionFeedback:
    attempt: int
    category: str
    detail: str
    test_output_excerpt: str = ""


@dataclass
class RepairGraphState:
    workspace: Path
    report: FailureReport
    model: str = "qwen2.5-coder:1.5b"
    seed: int = 1
    memory_hint: str = ""
    max_attempts: int = 3
    stage: str = "INIT"
    localized_targets: list[LocalizedTarget] = field(default_factory=list)
    rejections: list[RejectionFeedback] = field(default_factory=list)
    outcome: str = "FAIL"
    verified_patch: str = ""
    llm_calls: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    total_tokens: int = 0
    latency_ms_total: int = 0
    provider_error: str | None = None


def _is_test_relpath(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or "tests" in p.parts
    )


def _resolve_module_to_relpath(workspace: Path, module_name: str) -> str | None:
    parts = [part for part in module_name.split(".") if part]
    if not parts:
        return None
    file_candidate = workspace.joinpath(*parts).with_suffix(".py")
    if file_candidate.is_file():
        return file_candidate.relative_to(workspace).as_posix()
    pkg_init = workspace.joinpath(*parts, "__init__.py")
    if pkg_init.is_file():
        return pkg_init.relative_to(workspace).as_posix()
    return None


def _extract_symbol_slice(
    workspace: Path, rel_path: str, symbol_name: str, test_excerpt: str = ""
) -> LocalizedTarget | None:
    abs_path = workspace / rel_path
    if not abs_path.is_file():
        return None
    src = abs_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=rel_path)
    except SyntaxError:
        return None

    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol_name:
            start_line = getattr(node, "lineno", 1)
            if getattr(node, "decorator_list", None):
                start_line = min([start_line] + [d.lineno for d in node.decorator_list if hasattr(d, "lineno")])
            end_line = getattr(node, "end_lineno", start_line)
            snippet = "\n".join(lines[start_line - 1 : end_line])
            return LocalizedTarget(
                file_path=rel_path,
                symbol_name=symbol_name,
                start_line=start_line,
                end_line=end_line,
                source_code=snippet,
                test_excerpt=test_excerpt,
            )
    return None


def localize_fault(state: RepairGraphState) -> RepairGraphState:
    """Stage 1: Deterministically resolve failing test imports/calls to implementation symbol slices."""
    state.stage = "LOCALIZE"
    workspace = state.workspace
    report = state.report

    failing_test_nodes: dict[str, set[str]] = {}
    for node_id in report.failing_nodes:
        parts = node_id.split("::")
        rel_file = parts[0].strip()
        if not rel_file:
            continue
        failing_test_nodes.setdefault(rel_file, set())
        if len(parts) > 1 and parts[-1]:
            func_name = parts[-1].split("[", 1)[0].strip()
            failing_test_nodes[rel_file].add(func_name)

    for rel_file in report.failing_files:
        if rel_file.endswith(".py"):
            failing_test_nodes.setdefault(rel_file, set())

    discovered: list[LocalizedTarget] = []
    seen_keys: set[tuple[str, str]] = set()

    for rel_file, target_test_funcs in failing_test_nodes.items():
        abs_file = workspace / rel_file
        if not abs_file.is_file():
            continue
        src = abs_file.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel_file)
        except SyntaxError:
            continue

        if not _is_test_relpath(rel_file):
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    key = (rel_file, node.name)
                    if key not in seen_keys:
                        target = _extract_symbol_slice(workspace, rel_file, node.name)
                        if target:
                            seen_keys.add(key)
                            discovered.append(target)
            continue

        imported_symbols: dict[str, tuple[str, str]] = {}
        imported_modules: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                resolved_rel = _resolve_module_to_relpath(workspace, node.module)
                if resolved_rel and not _is_test_relpath(resolved_rel):
                    for alias in node.names:
                        local_name = alias.asname or alias.name
                        imported_symbols[local_name] = (resolved_rel, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    resolved_rel = _resolve_module_to_relpath(workspace, alias.name)
                    if resolved_rel and not _is_test_relpath(resolved_rel):
                        local_name = alias.asname or alias.name.split(".")[0]
                        imported_modules[local_name] = resolved_rel

        lines = src.splitlines()
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if target_test_funcs and node.name not in target_test_funcs:
                continue
            start_l = getattr(node, "lineno", 1)
            end_l = getattr(node, "end_lineno", start_l)
            test_slice = "\n".join(lines[start_l - 1 : end_l])

            called_names: list[str] = []
            called_attrs: list[tuple[str, str]] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        called_names.append(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                        called_attrs.append((sub.func.value.id, sub.func.attr))

            for cname in called_names:
                if cname in imported_symbols:
                    mod_rel, orig_sym = imported_symbols[cname]
                    key = (mod_rel, orig_sym)
                    if key not in seen_keys:
                        target = _extract_symbol_slice(workspace, mod_rel, orig_sym, test_excerpt=test_slice)
                        if target:
                            seen_keys.add(key)
                            discovered.append(target)

            for mod_alias, attr_sym in called_attrs:
                if mod_alias in imported_modules:
                    mod_rel = imported_modules[mod_alias]
                    key = (mod_rel, attr_sym)
                    if key not in seen_keys:
                        target = _extract_symbol_slice(workspace, mod_rel, attr_sym, test_excerpt=test_slice)
                        if target:
                            seen_keys.add(key)
                            discovered.append(target)

    state.localized_targets = discovered
    return state


def _default_chat_completion(
    *,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    temperature: float = 0.0,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    base_url = (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OLLAMA_BASE_URL")
        or "http://127.0.0.1:11434/v1"
    ).rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "ollama")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    usage = body.get("usage") or {}
    content = ""
    choices = body.get("choices") or []
    if choices:
        content = str((choices[0].get("message") or {}).get("content") or "")
    return {
        "content": content,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "latency_ms": elapsed_ms,
    }


def _parse_candidate_patch(raw_text: str, default_target: LocalizedTarget) -> CandidatePatch:
    code_match = re.search(r"```(?:python)?\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    extracted = code_match.group(1).strip() if code_match else raw_text.strip()
    return CandidatePatch(
        target_file=default_target.file_path,
        symbol_name=default_target.symbol_name,
        replacement_code=extracted,
        raw_response=raw_text,
    )


def generate_patch(
    state: RepairGraphState,
    *,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    llm_timeout_s: float = 120.0,
) -> CandidatePatch | None:
    """Stage 2: Generate a focused function replacement for the primary localized symbol."""
    state.stage = "GENERATE"
    if not state.localized_targets:
        return None

    target = state.localized_targets[0]
    parts = [
        f"Target file: {target.file_path}",
        f"Target symbol: {target.symbol_name} (lines {target.start_line}-{target.end_line})",
        "Current implementation:\n```python\n" + target.source_code + "\n```",
    ]
    if target.test_excerpt:
        parts.append("Failing test:\n```python\n" + target.test_excerpt + "\n```")
    parts.append("Pytest failure output:\n" + state.report.excerpt[-1500:])
    if state.memory_hint:
        parts.append(state.memory_hint.strip())
    if state.rejections:
        last_rej = state.rejections[-1]
        no_diff_warn = (
            " IMPORTANT: Your previous output was byte-for-byte identical to the buggy function. "
            "You MUST change the boundary condition, operator, or expression so the failing assertion passes."
            if last_rej.category == "no_diff"
            else ""
        )
        parts.append(
            f"Previous attempt #{last_rej.attempt} failed ({last_rej.category}): {last_rej.detail}{no_diff_warn}\n"
            f"{last_rej.test_output_excerpt[-800:]}"
        )
    parts.append(
        f"Return ONLY the complete corrected Python definition for `{target.symbol_name}` inside a single ```python code block. "
        "Preserve the function signature and fix the bug."
    )

    messages = [
        {
            "role": "system",
            "content": "You are a precise Python bug-repair specialist. Output only the fixed function inside a ```python block.",
        },
        {"role": "user", "content": "\n\n".join(parts)},
    ]

    caller = llm_fn or _default_chat_completion
    try:
        retry_temp = min(0.45, 0.22 * len(state.rejections))
        try:
            resp = caller(
                model=state.model,
                messages=messages,
                seed=state.seed + state.llm_calls,
                temperature=retry_temp,
                timeout_s=llm_timeout_s,
            )
        except TypeError:
            resp = caller(
                model=state.model,
                messages=messages,
                seed=state.seed + state.llm_calls,
                timeout_s=llm_timeout_s,
            )
    except Exception as exc:
        state.provider_error = f"{type(exc).__name__}: {exc}"
        return None

    state.llm_calls += 1
    state.prompt_tokens_total += int(resp.get("prompt_tokens") or 0)
    state.completion_tokens_total += int(resp.get("completion_tokens") or 0)
    state.total_tokens += int(resp.get("total_tokens") or 0)
    state.latency_ms_total += int(resp.get("latency_ms") or 0)

    return _parse_candidate_patch(str(resp.get("content") or ""), target)


def _apply_ast_symbol_replacement(workspace: Path, candidate: CandidatePatch) -> tuple[bool, str]:
    if _is_test_relpath(candidate.target_file):
        return False, "test_file_forbidden"

    abs_path = workspace / candidate.target_file
    if not abs_path.is_file():
        return False, "target_file_missing"

    try:
        cand_tree = ast.parse(candidate.replacement_code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg} (line {exc.lineno})"

    matching_defs = [
        n
        for n in cand_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.name == candidate.symbol_name
    ]
    if not matching_defs:
        return False, f"symbol_not_found_in_candidate: expected `{candidate.symbol_name}`"

    orig_src = abs_path.read_text(encoding="utf-8")
    orig_tree = ast.parse(orig_src, filename=candidate.target_file)
    orig_lines = orig_src.splitlines(keepends=True)

    target_node = None
    for node in orig_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == candidate.symbol_name:
            target_node = node
            break
    if target_node is None:
        return False, f"symbol_not_found_in_target: `{candidate.symbol_name}`"

    start_line = getattr(target_node, "lineno", 1)
    if getattr(target_node, "decorator_list", None):
        start_line = min([start_line] + [d.lineno for d in target_node.decorator_list if hasattr(d, "lineno")])
    end_line = getattr(target_node, "end_lineno", start_line)

    replacement_block = candidate.replacement_code.rstrip() + "\n"
    updated_src = "".join(orig_lines[: start_line - 1]) + replacement_block + "".join(orig_lines[end_line:])
    try:
        ast.parse(updated_src, filename=candidate.target_file)
    except SyntaxError as exc:
        return False, f"merged_syntax_error: {exc.msg}"

    abs_path.write_text(updated_src, encoding="utf-8")
    return True, "applied"


def _revert_workspace(workspace: Path) -> None:
    subprocess.run(["git", "checkout", "--", "."], cwd=str(workspace), check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def verify_patch(state: RepairGraphState, candidate: CandidatePatch, attempt: int) -> bool:
    """Stage 3: Apply candidate AST replacement, verify non-empty diff, and run pytest gate."""
    state.stage = "VERIFY"
    ok, reason = _apply_ast_symbol_replacement(state.workspace, candidate)
    if not ok:
        _revert_workspace(state.workspace)
        state.rejections.append(
            RejectionFeedback(attempt=attempt, category="ast_rejection", detail=reason)
        )
        return False

    diff_text = get_workspace_diff(state.workspace)
    if not diff_text.strip():
        _revert_workspace(state.workspace)
        state.rejections.append(
            RejectionFeedback(attempt=attempt, category="no_diff", detail="Candidate produced identical code.")
        )
        return False

    passed, rc, test_out, _ = verify_workspace_patch(state.workspace, state.report.command)
    if passed:
        state.outcome = "PASS"
        state.verified_patch = diff_text
        state.stage = "DONE"
        return True

    _revert_workspace(state.workspace)
    state.rejections.append(
        RejectionFeedback(
            attempt=attempt,
            category="test_failed",
            detail=f"Verification command exited with code {rc}.",
            test_output_excerpt=test_out[-1200:],
        )
    )
    return False


def run_repair_state_graph(
    *,
    workspace: Path,
    report: FailureReport,
    model: str = "qwen2.5-coder:1.5b",
    seed: int = 1,
    memory_hint: str = "",
    max_attempts: int = 3,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    llm_timeout_s: float = 120.0,
) -> RepairGraphState:
    """Execute the 3-stage state graph until PASS, provider error, or max_attempts exhaustion."""
    state = RepairGraphState(
        workspace=workspace,
        report=report,
        model=model,
        seed=seed,
        memory_hint=memory_hint,
        max_attempts=max_attempts,
    )
    localize_fault(state)
    if not state.localized_targets:
        state.outcome = "FAIL"
        state.stage = "UNLOCALIZED"
        return state

    for attempt in range(1, max_attempts + 1):
        candidate = generate_patch(state, llm_fn=llm_fn, llm_timeout_s=llm_timeout_s)
        if state.provider_error:
            state.outcome = "PROVIDER_ERROR"
            state.stage = "ERROR"
            return state
        if candidate is None:
            state.rejections.append(
                RejectionFeedback(attempt=attempt, category="empty_candidate", detail="No candidate returned.")
            )
            continue
        if verify_patch(state, candidate, attempt):
            return state

    state.outcome = "FAIL"
    state.stage = "EXHAUSTED"
    return state
