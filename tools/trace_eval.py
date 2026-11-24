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
frame_self = {}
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
        self_obj = frame_self.pop(key, None)
        if key in raised:
            emit(f"raised {raised.pop(key)}")
        elif self_obj is not None:
            emit(f"-> {fmt(arg)} [{fmt(self_obj, is_self=True)}]")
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


PYTEST_RUNNER = r"""
from collections import deque
import json, os, re, sys

payload = json.loads(sys.stdin.read())
root = os.path.realpath(payload["cwd"])
nodeid = payload["nodeid"]
max_lines = int(payload.get("max_lines", 40))
sys.path.insert(0, root)

TEST_RE = re.compile(r"(^|/)(tests?/|test_[^/]+\.py$|[^/]+_test\.py$)")
events = deque(maxlen=max_lines)
depth = 0
raised = {}
frame_self = {}


def fmt(value, is_self=False):
    if is_self and hasattr(value, "__dict__"):
        attrs = ", ".join(
            f"{k}={fmt(v)}"
            for k, v in list(value.__dict__.items())[:6]
            if not str(k).startswith("_")
        )
        return f"{type(value).__name__}({attrs})"
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def is_local_non_test(path):
    if not path or not os.path.isabs(path):
        return False
    real = os.path.realpath(path)
    if not os.path.isfile(real) or not real.startswith(root + os.sep) or "site-packages" in real:
        return False
    rel = os.path.relpath(real, root).replace(os.sep, "/")
    return not bool(TEST_RE.search(rel))


def emit(line):
    indent = "  " * min(depth, 6)
    events.append(f"{indent}{line}")


def tracer(frame, event, arg):
    global depth
    code = frame.f_code
    if code.co_name == "<module>" or not is_local_non_test(code.co_filename):
        return None
    key = id(frame)
    if event == "call":
        varnames = code.co_varnames[: code.co_argcount]
        parts = []
        for idx, n in enumerate(varnames):
            if n in frame.f_locals:
                parts.append(f"{n}={fmt(frame.f_locals[n], is_self=(idx == 0 and n == 'self'))}")
        qual = code.co_name
        if "self" in frame.f_locals:
            frame_self[key] = frame.f_locals["self"]
            qual = f"{type(frame.f_locals['self']).__name__}.{code.co_name}"
        emit(f"{qual}({', '.join(parts)})")
        depth += 1
        return tracer
    if event == "line":
        raised.pop(key, None)
    elif event == "exception":
        raised[key] = f"{arg[0].__name__}: {arg[1]}"
    elif event == "return":
        depth = max(0, depth - 1)
        self_obj = frame_self.pop(key, None)
        if key in raised:
            emit(f"raised {raised.pop(key)}")
        elif self_obj is not None:
            emit(f"-> {fmt(arg)} [{fmt(self_obj, is_self=True)}]")
        else:
            emit(f"-> {fmt(arg)}")
    return tracer


class _TracePlugin:
    def pytest_runtest_call(self, item):
        sys.settrace(tracer)
        try:
            item.runtest()
        finally:
            sys.settrace(None)
        return True


try:
    import pytest
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pytest.main(["-q", "--tb=no", "-s", nodeid], plugins=[_TracePlugin()])
except Exception as exc:
    if not events:
        events.append(f"raised {type(exc).__name__}: {exc}")

print("\n".join(events))
"""


def extract_failing_nodeid(failure: str) -> str:
    """Extract the first pytest node ID (e.g. 'test_mod.py::test_fn') from pytest failure output."""
    if not failure:
        return ""
    for line in failure.splitlines():
        s = line.strip()
        if s.startswith("FAILED "):
            rest = s[len("FAILED "):].strip()
            nodeid = rest.split(" - ", 1)[0].strip()
            if "::" in nodeid:
                return nodeid
    return ""


def trace_pytest_node(
    cwd: str,
    failure: str,
    target_module: str = "",
    timeout: float = 6.0,
    max_lines: int = 40,
    max_chars: int = 1200,
) -> str:
    """Trace a failing pytest node ID across non-test workspace code using a bounded window."""
    nodeid = extract_failing_nodeid(failure)
    if not (cwd and nodeid):
        return ""
    try:
        payload = json.dumps(
            {
                "cwd": cwd,
                "nodeid": nodeid,
                "target_module": target_module,
                "max_lines": max_lines,
            }
        )
    except (TypeError, ValueError):
        return ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", PYTEST_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return proc.stdout.strip()[:max_chars]


def summarize_trace(raw_trace: str, failure: str = "", max_lines: int = 12) -> str:
    """Compress raw settrace output: top-level calls, callees, assignments, object state, final result."""
    if not raw_trace or not raw_trace.strip():
        return ""
    import re

    call_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\((.*)\)$")
    ret_re = re.compile(r"^->\s*(.+?)(?:\s+\[([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\])?$")
    exc_re = re.compile(r"^raised\s+(.+)$")
    assign_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*) = (.+)$")
    self_re = re.compile(r"^self=[A-Za-z_][A-Za-z0-9_]*\(([^)]*)\)(?:,\s*)?")

    def parse_state(blob):
        kv = {}
        for part in blob.split(", "):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = v.strip()
        return kv

    stack, done, snapshots = [], [], []
    exception_line = ""
    for raw in raw_trace.splitlines():
        if not raw.strip():
            continue
        indent = (len(raw) - len(raw.lstrip(" "))) // 2
        line = raw.strip()

        m_call = call_re.match(line)
        if m_call:
            label, args = m_call.group(1), m_call.group(2)
            skip = label.endswith(".__init__")
            m_self = self_re.match(args)
            if m_self:
                state = parse_state(m_self.group(1))
                if state and not skip:
                    snapshots.append(state)
                args = args[m_self.end():]
            stack.append({
                "indent": indent,
                "sig": f"{label}({args.strip()})",
                "skip": skip,
                "assigns": [],
                "callees": [],
            })
            continue

        m_ret = ret_re.match(line)
        m_exc = None if m_ret else exc_re.match(line)
        if m_ret or m_exc:
            if m_exc:
                exception_line = m_exc.group(1).strip()
                value = "raised " + exception_line
            else:
                value = m_ret.group(1)
                if m_ret.group(3):
                    state = parse_state(m_ret.group(3))
                    if state:
                        snapshots.append(state)
            while stack and stack[-1]["indent"] > indent:
                stack.pop()
            if stack and stack[-1]["indent"] == indent:
                frame = stack.pop()
                if not frame["skip"]:
                    frame["ret"] = value
                    done.append(frame)
                    if stack:
                        stack[-1]["callees"].append((frame["sig"], value))
            continue

        m_as = assign_re.match(line)
        if m_as and stack and indent == stack[-1]["indent"] + 1:
            stack[-1]["assigns"].append(f"{m_as.group(1)} = {m_as.group(2)}")

    if not done and not exception_line:
        return ""

    lines = []
    final_value = "raised " + exception_line if exception_line else ""
    if done:
        base = min(f["indent"] for f in done)
        top = [f for f in done if f["indent"] == base]
        shown = top[-3:]
        for pos, f in enumerate(shown):
            back = len(shown) - 1 - pos
            label = "last call" if back == 0 else f"{back} before last"
            lines.append(f"- {label}: {f['sig']} -> {f['ret']}")
        last = top[-1]
        for sig, ret in last["callees"][-3:]:
            lines.append(f"  - inside: {sig} -> {ret}")
        for assign in last["assigns"][-4:]:
            lines.append(f"  - {assign}")
        final_value = last["ret"]

    if len(snapshots) >= 2:
        keys = list(dict.fromkeys(k for s in snapshots for k in s))
        unchanged, changed = [], []
        for k in keys:
            vals = [s[k] for s in snapshots if k in s]
            if len(set(vals)) == 1:
                unchanged.append(f"{k}={vals[0]}")
            else:
                changed.append(f"{k}={vals[-1]}")
        bits = []
        if changed:
            bits.append("updated: " + ", ".join(changed))
        if unchanged:
            bits.append("unchanged across calls: " + ", ".join(unchanged))
        if bits:
            lines.append("- State: " + "; ".join(bits))

    m_fail = re.search(r"^E\s+(assert\s+.+)$", failure or "", flags=re.M)
    if m_fail:
        final = f"- Final call returned {final_value}; failing check: {m_fail.group(1).strip()}."
    else:
        final = f"- Final call returned {final_value}, which failed the test assertion."
    return "\n".join(lines[: max(1, max_lines - 1)] + [final])
