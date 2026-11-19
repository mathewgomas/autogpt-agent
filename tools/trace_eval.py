"""Run a function with concrete inputs and report a compact value trace."""
import json
import subprocess
import sys
from typing import Any, Dict

RUNNER = r"""
import importlib, json, os, sys

payload = json.loads(sys.stdin.read())
root = os.path.realpath(payload["cwd"])
sys.path.insert(0, root)
module_name = os.path.splitext(payload["module"])[0].replace(os.sep, ".").replace("/", ".")
fn_name = payload["fn"]
out = []
depth = 0
snap = {}
raised = {}
target_key = None
MAX_LINES = 40


def fmt(value):
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def is_local(path):
    real = os.path.realpath(path)
    return real.startswith(root + os.sep) and "site-packages" not in real


def emit(line):
    if len(out) < MAX_LINES:
        out.append("  " * depth + line)


def diff(frame, key):
    prev = snap.setdefault(key, {})
    for name, value in list(frame.f_locals.items()):
        text = fmt(value)
        if prev.get(name) != text:
            prev[name] = text
            emit(f"{name} = {text}")


def tracer(frame, event, arg):
    global depth, target_key
    code = frame.f_code
    if code.co_name == "<module>" or not is_local(code.co_filename):
        return None
    key = id(frame)
    if event == "call":
        shown = ", ".join(
            f"{n}={fmt(frame.f_locals[n])}"
            for n in code.co_varnames[: code.co_argcount]
            if n in frame.f_locals
        )
        emit(f"{code.co_name}({shown})")
        depth += 1
        if target_key is None and code.co_name == fn_name:
            target_key = key
            snap[key] = {n: fmt(v) for n, v in frame.f_locals.items()}
        return tracer
    if event == "line":
        raised.pop(key, None)
        if key == target_key:
            diff(frame, key)
    elif event == "exception":
        raised[key] = f"{arg[0].__name__}: {arg[1]}"
    elif event == "return":
        if key == target_key and key not in raised:
            diff(frame, key)
        depth -= 1
        if key in raised:
            emit(f"raised {raised.pop(key)}")
        else:
            emit(f"-> {fmt(arg)}")
    return tracer


try:
    func = getattr(importlib.import_module(module_name), fn_name)
    sys.settrace(tracer)
    try:
        func(**payload["args"])
    finally:
        sys.settrace(None)
except Exception as exc:
    if not out:
        out.append(f"raised {type(exc).__name__}: {exc}")
print("\n".join(out))
"""


def trace_call(
    cwd: str,
    module: str,
    fn: str,
    args: Dict[str, Any],
    timeout: float = 5.0,
    max_chars: int = 1200,
) -> str:
    """Return a value trace of `fn(**args)` from workspace module `module`, or "" on failure."""
    try:
        payload = json.dumps({"cwd": cwd, "module": module, "fn": fn, "args": args})
    except (TypeError, ValueError):
        return ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return proc.stdout.strip()[:max_chars]
