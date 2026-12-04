from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from repair_skill.contracts import FailureReport


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def compute_config_sha256(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return sha256_text(canonical)


def detect_test_command(workspace: Path, override_cmd: str | None = None) -> tuple[str, list[str]]:
    """Detect pytest or vitest in the cloned workspace unless explicitly overridden."""
    if override_cmd:
        parts = override_cmd.strip().split()
        lower = override_cmd.lower()
        runner = "vitest" if "vitest" in lower else "pytest" if "pytest" in lower else "custom"
        return runner, parts

    pkg_json = workspace / "package.json"
    if pkg_json.exists():
        try:
            pkg = json.loads(pkg_json.read_text(encoding="utf-8"))
            scripts = pkg.get("scripts", {})
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if "vitest" in deps or "vitest" in str(scripts.get("test", "")):
                pm = "pnpm" if (workspace / "pnpm-lock.yaml").exists() else "npm"
                cmd = ["pnpm", "exec", "vitest", "run"] if pm == "pnpm" else ["npx", "vitest", "run"]
                return "vitest", cmd
        except Exception:
            pass

    return "pytest", [sys.executable, "-m", "pytest", "-q"]


def classify_failure(runner: str, command: list[str], exit_code: int, output: str) -> FailureReport:
    """Extract failing files, test nodes, and error types from pytest or vitest output."""
    failing_files: set[str] = set()
    failing_nodes: list[str] = []
    error_types: set[str] = set()

    if runner == "pytest":
        for line in output.splitlines():
            stripped = line.strip()
            m_fail = re.match(r"^FAILED\s+([^\s:]+)(?:::([^\s]+))?", stripped)
            if m_fail:
                failing_files.add(m_fail.group(1))
                node = f"{m_fail.group(1)}::{m_fail.group(2)}" if m_fail.group(2) else m_fail.group(1)
                if node not in failing_nodes:
                    failing_nodes.append(node)
            m_tb = re.match(r"^([^\s:]+\.py):(\d+):(?:\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\b)?", stripped)
            if m_tb:
                failing_files.add(m_tb.group(1))
                if m_tb.group(3):
                    error_types.add(m_tb.group(3))
            m_err = re.match(r"^E\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):", stripped)
            if m_err:
                error_types.add(m_err.group(1))
    elif runner == "vitest":
        for line in output.splitlines():
            stripped = line.strip()
            m_vfail = re.match(r"^(?:FAIL|❯)\s+([^\s>]+\.(?:test|spec)\.[jt]sx?)(?:\s*>\s*(.+))?$", stripped)
            if m_vfail:
                failing_files.add(m_vfail.group(1))
                node = f"{m_vfail.group(1)} > {m_vfail.group(2)}" if m_vfail.group(2) else m_vfail.group(1)
                if node not in failing_nodes:
                    failing_nodes.append(node)
            m_verr = re.search(r"\b(AssertionError|TypeError|ReferenceError|SyntaxError|Error)\b", line)
            if m_verr:
                error_types.add(m_verr.group(1))
    else:
        for line in output.splitlines():
            m_any = re.search(r"([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx)):\d+", line)
            if m_any:
                failing_files.add(m_any.group(1))

    sorted_files = sorted(failing_files)
    sorted_errors = sorted(error_types)
    sig_payload = json.dumps(
        {
            "runner": runner,
            "failing_files": sorted_files,
            "failing_nodes": failing_nodes[:20],
            "error_types": sorted_errors,
        },
        sort_keys=True,
    )
    excerpt = "\n".join(output.splitlines()[-40:])
    return FailureReport(
        runner=runner,
        command=command,
        exit_code=exit_code,
        failing_files=sorted_files,
        failing_nodes=failing_nodes,
        error_types=sorted_errors,
        failure_signature_hash=sha256_text(sig_payload)[:16],
        excerpt=excerpt,
    )
